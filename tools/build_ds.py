"""The training dataset from the layout selection (manifest.sqlite `selection` + `scan_pct`: nothing is detected again): render, shuffled
shards, one Kaggle dataset per SHARDS_PER_DS shards (~25 GB), each uploaded (in the background) as soon as its shards are written.

  python tools/build_ds.py manifest [--maps DIR]   # WORK/manifest.jsonl, plan.jsonl from the selection (sheet_window:
                                          landscape pages turned onto the portrait sheet, windows of the sheet's aspect);
                                          --maps: every page on a real 3D map (prep.realmaps output, maps taken in turn from a seeded shuffle)
  python tools/build_ds.py build [--limit N] [--public] [--no-upload]

WORK = <UVTM>/uv_ds_100k_3.2.0 (DS_WORK overrides). Samples are shuffled over the whole plan (seeded), shard k = SHARD samples of that order, dataset i
= SHARDS_PER_DS shards. A shard is one s<k>.npz (an uncompressed zip, read whole): ids int32 (n,) plan index | cut uint8 (n,) | w (concatenated PNGs of `warped`), woff
int64 (n + 1) | g (concatenated zlib of the byte-shuffled float32 grid2d + grid3d (5, 360, 256)), goff int64 (n + 1) | meta (jsonl, one render
metadata row per sample).
decode: `Shard(path)[j]` -> warped uint8 (1440, 1024), grid float32 (5, 360, 256). Resumes by shard; a sample that fails stops the run."""

import argparse
import json
import os
import sqlite3
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from dspages import cli, io  # noqa: E402
from dspages.conditions import plan, sample_preset  # noqa: E402
from dspages.layout.content import place_window  # noqa: E402
from dspages.config import UVTM, Paths, get_preset  # noqa: E402
from dspages.render.generate import make_sample  # noqa: E402

PRESET, SEED = "full", 0
SHARD, SHARDS_PER_DS = 1001, 17  # ~1.7 GB a shard (one file; 1001: 100010 pages in exactly 100 shards), ~29 GB and 17 files a dataset (Kaggle: at most 50 top-level files)
HOLDOUT = 2  # the last shards (val / test) also hold `flat`, which the evaluation reads
DS_NAME, WORKERS = "pavel9860/uv-ds-100k-3-2-0", 12
WORK = Path(os.environ.get("DS_WORK") or Path(UVTM) / "uv_ds_100k_3.2.0")
SQL = """select s.path, s.page, s.lang, s.type, p.fill, p.pic, p.wx, p.wy, p.ww, p.wh from selection s
         join scan_pct p on p.hash = s.h and p.page = s.page where p.fill is not null and p.wx is not null group by s.path, s.page order by s.pick"""


def _size(row):
    import pymupdf
    from PIL import Image

    path = Paths().layouts + "/" + row[0]
    if path.lower().endswith(".pdf"):
        with pymupdf.open(path) as d:
            r = d[row[1]].rect
        return round(r.width * 2), round(r.height * 2)  # RASTER_ZOOM
    with Image.open(path) as im:
        return im.size


def sheet_window(win, w, h, L, pdf):
    """(rotate90, window (x, y, w, h) px, page size (w, h)) of a page of w x h px with content box `win` (scan_pct's, px) on the
    sheet of layout L: a landscape page is turned a quarter clockwise (a landscape document is the portrait sheet turned
    sideways); the window is the regular manifest's (layout.content.place_window with its arguments), the content box as its ink."""
    x, y, ww, wh = win
    rot = 0
    if w > h:
        rot, (x, y, ww, wh), (w, h) = 90, (h - y - wh, x, wh, ww), (h, w)
    s = 512 / max(w, h)
    mask = np.zeros((round(h * s), round(w * s)), bool)
    mask[int(y * s) : int(np.ceil((y + wh) * s)), int(x * s) : int(np.ceil((x + ww) * s))] = True
    pw, ph = L.page_px
    win, *_ = place_window(np.random.default_rng(0), (x, y, ww, wh), pw / ph, L.margin_frac[1], pw / (L.max_zoom if pdf else 1.0),
                           mask, s, np.zeros_like(mask), L.min_fill, L.fill_grid, L.max_image)
    return rot, [round(v, 1) for v in win], (w, h)


def entry(r, w, h, L):
    """Manifest entry of a selection row (path, page, lang, type, fill, pic, wx, wy, ww, wh) of a page of w x h px."""
    rot, win, (w, h) = sheet_window((r[6] * w, r[7] * h, r[8] * w, r[9] * h), w, h, L, r[0].lower().endswith(".pdf"))
    return dict(source_path=Paths().layouts + "/" + r[0], page_index=r[1], language=r[2], category=r[3], kind="raster", rotate90=rot,
                deskew_deg=0.0, used_h=h, used_w=w, window=win, margin=0.0, fill=r[4], picture_share=r[5])


DAMAGE = (("light", 0.0), ("medium", 0.0), ("", 0.5), ("", 1.0))  # light / medium crumple (deep level), light / medium water (cockle scale)


VARIANTS = ((False, False), (True, False), (False, True), (True, True))  # (flip, half turn): as it is, mirrored, rot180, both


def real_maps(specs, maps, n, flat):
    """n pages of the plan (closed sheets, seeded) on the real maps of `maps` (prep.realmaps --plain output): every map in each of
    the VARIANTS once (spec variant, applied at render), then the rest on the `flat` sources of least crumple (sources.jsonl hf_mm)
    with DAMAGE added (spec damage: deep level, water scale), every damage on each source in turn, a random variant each."""
    rows = [json.loads(r) for r in (maps / "maps.jsonl").read_text().splitlines()]
    src = {r["source"]: r for r in rows}
    flat_ids = [src[s["source"]]["id"] for s in sorted((json.loads(r) for r in (maps / "sources.jsonl").read_text().splitlines()), key=lambda r: r["hf_mm"])[:flat]]
    rng = np.random.default_rng(SEED)
    todo = [(r["id"], v, None) for r in rows for v in VARIANTS]
    todo = [todo[k] for k in rng.permutation(len(todo))]
    for k in range(max(0, n - len(todo))):
        todo.append((flat_ids[k // len(DAMAGE) % len(flat_ids)], VARIANTS[int(rng.integers(4))], DAMAGE[k % len(DAMAGE)]))
    closed = [s for s in specs if s["combo"][0] != "open"]
    for s, (m, v, dmg) in zip([closed[j] for j in rng.permutation(len(closed))], todo[:n]):
        s["map"], s["variant"] = m, list(v)
        if dmg:
            s["damage"] = list(dmg)


def cmd_manifest(a):
    c = sqlite3.connect(f"file:{Paths().layouts}/info/manifest.sqlite?mode=ro", uri=True)
    n_sel = c.execute(f"select count(distinct path || page) from selection").fetchone()[0]
    rows = c.execute(SQL).fetchall()
    gone = [r for r in rows if not os.path.exists(Paths().layouts + "/" + r[0])]  # moved to archive/rejected_distorted since the selection
    rows = [r for r in rows if r not in gone]
    with ThreadPoolExecutor(16) as ex:
        sizes = list(ex.map(_size, rows))
    L = get_preset(PRESET).layout
    man = [entry(r, *z, L) for r, z in zip(rows, sizes)]
    WORK.mkdir(parents=True, exist_ok=True)
    cli._write_lines(WORK / "manifest.jsonl", man)
    specs = plan(get_preset(PRESET), len(man), SEED, man)
    (WORK / "maps.txt").unlink(missing_ok=True)
    if a.maps:
        real_maps(specs, Path(a.maps), a.real, a.flat)
        (WORK / "maps.txt").write_text(str(Path(a.maps).resolve()))
    cli._write_lines(WORK / "plan.jsonl", specs)
    print(f"selection {n_sel} pages, manifest {len(man)} ({sum(e['rotate90'] > 0 for e in man)} landscape turned; no scan_pct or duplicate: {n_sel - len(man) - len(gone)}, file gone: {len(gone)}), plan {len(specs)} -> {WORK}", flush=True)


def _init():
    m = WORK / "maps.txt"
    cli._init(PRESET, str(WORK), SEED, str(WORK / "manifest.jsonl"), maps=m.read_text() if m.exists() else None)


def encode(o):
    g = np.concatenate([o["grid2d"], o["grid3d"]]).astype(np.float32)
    png = lambda a: cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes()
    return png(o["warped"]), zlib.compress(np.ascontiguousarray(g.view(np.uint8).reshape(-1, 4).T).tobytes(), 1), png(o["flat"])


def job(args):
    """(i, png, grid blob, metadata row, flat png or None) or (i, error string)."""
    i, flat = args
    try:
        desc, _ = cli._layout(i, False)
        surf = cli._geometry(i, False)
        o = make_sample(cli._rng(i, "render"), desc, surf, sample_preset(cli._W["P"], cli._W["plan"][i]))
        w, g, f = encode(o)
        return i, w, g, dict(sample=f"{i:07d}", **o["meta"]), f if flat else None
    except Exception as e:
        return i, f"{type(e).__name__}: {e}"


def write_shard(path, got):
    cat = lambda bs: (np.frombuffer(b"".join(bs), np.uint8), np.r_[0, np.cumsum([len(b) for b in bs])].astype(np.int64))
    (w, woff), (g, goff) = cat([x[1] for x in got]), cat([x[2] for x in got])
    meta = [x[3] for x in got]
    extra = {}
    if got[0][4] is not None:
        extra["f"], extra["foff"] = cat([x[4] for x in got])
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:  # np.savez: an uncompressed zip, one file a shard
        np.savez(
            f, ids=np.array([x[0] for x in got], np.int32), cut=np.array([m["view"]["cut"] for m in meta], np.uint8), w=w, woff=woff, g=g,
            goff=goff, **extra, meta=np.frombuffer("".join(json.dumps(m, default=io._json) + "\n" for m in meta).encode(), np.uint8),
        )
    os.replace(tmp, path)


class Shard:
    """A shard file read whole (one sequential read): shard[j] -> warped uint8 (1440, 1024), grid float32 (5, 360, 256)."""

    def __init__(self, path):
        with np.load(path) as f:
            self.__dict__.update({k: f[k] for k in f.files})

    def __len__(self):
        return len(self.ids)

    def flat(self, j):
        """uint8 (1440, 1024), in the last HOLDOUT shards only."""
        return cv2.imdecode(self.f[self.foff[j] : self.foff[j + 1]], cv2.IMREAD_GRAYSCALE)

    def __getitem__(self, j):
        warped = cv2.imdecode(self.w[self.woff[j] : self.woff[j + 1]], cv2.IMREAD_GRAYSCALE)
        grid = np.frombuffer(zlib.decompress(self.g[self.goff[j] : self.goff[j + 1]]), np.uint8).reshape(4, -1).T
        return warped, np.ascontiguousarray(grid).view(np.float32).reshape(5, 360, 256)


def safe_send(*args):
    """form_pages.send again after a failed attempt (the client resumes what was sent); raises after the last."""
    from form_pages import send

    for attempt in range(4):
        try:
            return send(*args)
        except Exception as e:
            print(f"upload of dataset {args[1]} failed ({attempt + 1}/4): {e!r}"[:300], flush=True)
            if attempt == 3:
                raise
            time.sleep(120)


def cmd_build(a):
    from form_pages import wait_listed

    from dspages.kaggle_api import api

    n = sum(1 for _ in open(WORK / "plan.jsonl"))
    order = np.random.default_rng(SEED).permutation(n)[: a.limit or None]
    n_sh = -(-len(order) // SHARD)
    k = None if a.no_upload else api()
    send_pool, check_pool = ThreadPoolExecutor(1), ThreadPoolExecutor(2)  # datasets are sent one after another; their listing is checked apart
    t0, futs = time.time(), []

    def sent(ds, f):
        if f.exception() or f.result() is None:
            print(f"ds {ds}: {f.exception() or 'already listed'}", flush=True)
            futs.append(f)
            return
        print(f"ds {ds}: sent, {int(time.time() - t0)} s", flush=True)
        c = check_pool.submit(wait_listed, k, f.result(), a.public)
        c.add_done_callback(lambda c: print(f"ds {ds}: {c.exception() or c.result()}", flush=True))
        futs.append(c)

    with ProcessPoolExecutor(WORKERS, initializer=_init) as pool:
        for s in range(n_sh):
            ds = s // SHARDS_PER_DS
            d = WORK / f"ds_{ds:02d}"
            d.mkdir(exist_ok=True)
            path = d / f"s{s:03d}.npz"
            if not path.exists():
                path.with_name(path.name + ".tmp").unlink(missing_ok=True)  # a shard a stopped run left half written
                flat = s >= n_sh - HOLDOUT
                got = list(pool.map(job, [(i, flat) for i in order[s * SHARD : (s + 1) * SHARD].tolist()], chunksize=4))
                bad = [x for x in got if isinstance(x[1], str)]
                if bad:
                    sys.exit(f"shard {s}: sample {bad[0][0]} failed: {bad[0][1]} ({len(bad)} of {len(got)} failed; shards before it are kept)")
                write_shard(path, got)
                print(f"shard {s}: {len(got)} samples, {int(time.time() - t0)} s", flush=True)
            if (s + 1) % SHARDS_PER_DS == 0 or s == n_sh - 1:
                if k:
                    files = sorted(p for p in d.iterdir() if p.suffix == ".npz")
                    f = send_pool.submit(safe_send, k, ds, files, DS_NAME, WORK, a.public)
                    f.add_done_callback(lambda f, ds=ds: sent(ds, f))
    send_pool.shutdown()
    check_pool.shutdown()
    for f in futs:
        f.result()
    print("done", int(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--maps", help="prep.realmaps output dir: --real pages on its real 3D maps")
    m.add_argument("--real", type=int, default=30_000, help="pages on real maps (each map once, the rest damaged flat maps)")
    m.add_argument("--flat", type=int, default=2500, help="least crumpled sources that take the damaged pages")
    m.set_defaults(f=cmd_manifest)
    b = sub.add_parser("build")
    b.add_argument("--limit", type=int, default=0)
    b.add_argument("--private", dest="public", action="store_false")
    b.add_argument("--no-upload", action="store_true")
    b.set_defaults(f=cmd_build)
    a = ap.parse_args()
    a.f(a)
