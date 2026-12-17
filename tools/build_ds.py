"""The training dataset from the layout selection (manifest.sqlite `pages_selection`, with each page's scan_pct fill / pictures): render, shuffled
shards, one Kaggle dataset per SHARDS_PER_DS shards (~25 GB), each uploaded (in the background) as soon as its shards are written.

  python tools/build_ds.py manifest [--maps DIR]   # WORK/manifest.jsonl, plan.jsonl from the selection (record: each page's
                                          window on its own ink / picture masks, landscape pages turned onto the portrait sheet);
                                          --maps: every page on a real 3D map (prep.realmaps output, maps taken in turn from a seeded shuffle)
  python tools/build_ds.py retype                  # new equal shape types for the generated-map pages of the val / test shards
  python tools/build_ds.py build [--limit N] [--public] [--no-upload]

WORK = <UVTM>/uv_ds_<N>k_<VERSION> (DS_WORK overrides). Samples are shuffled over the whole plan (seeded), shard k = SHARD samples of that order, dataset i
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
from dspages.config import DS_VERSION as VERSION  # noqa: E402
from dspages.config import UVTM, Paths, get_preset  # noqa: E402
from dspages.render.generate import make_sample  # noqa: E402

PRESET, SEED = "full", 0
SHARD, SHARDS_PER_DS = 1001, 20  # ~1.7 GB a shard (one file; 1001: 100 shards for 100K pages), 5 datasets of 20 shards, ~34 GB each (Kaggle: at most 50 top-level files)
VAL_TEST = 0.02  # val and test: each this share of the shards (rounded, at least 1), the last ones; they also hold `flat`
holdout = lambda n_sh: 2 * max(1, round(VAL_TEST * n_sh))  # val + test shards
N, WORKERS = 150_000, 6  # samples of the dataset (the selection: N pages, the manifest keeps every one)
DS_NAME = f"pavel9860/uv-ds-{N // 1000}k-{VERSION.replace('.', '-')}"
WORK = Path(os.environ.get("DS_WORK") or Path(UVTM) / f"uv_ds_{N // 1000}k_{VERSION}")
TABLE = "pages_selection"  # manifest.sqlite table of the layout selection (dspages.ingest.select pick --table)
SQL = f"select path, page, lang, type, fill, pic from {TABLE} order by pick"  # fill / pictures: scan_pct's, as the selection read them


def record(r):
    """Manifest entry of a selection row (path, page, lang, type, fill, pic, ...): the page rasterized at the check size (prep.manifest;
    a landscape page turned onto the portrait sheet there), its sheet window
    placed on its own ink mask (prep.manifest._page_record; fill and pictures are the selection's, not checked again); never
    rejected here (the page size is checked at selection). scan_pct's window is not used: fillpic measures every page stretched to a 3:4 canvas, so on a page of another
    aspect (a landscape page, a long web page) its window and fill are not the page's."""
    import pymupdf
    from dspages.prep.manifest import RASTER_ZOOM, _page_record, is_scan, read_image, render

    path = Paths().layouts + "/" + r[0]
    try:
        if path.lower().endswith(".pdf"):
            with pymupdf.open(path) as d:
                page = d[r[1]]
                img, scan, size = render(page, gray=True)[0], is_scan(page), (page.rect.width * RASTER_ZOOM, page.rect.height * RASTER_ZOOM)
        else:
            got = read_image(path)
            if got is None:
                return dict(kind="rejected", source_path=path, reason="unreadable")
            (img, size), scan = got, True
        return _page_record(img, path, r[1], r[2], r[3], scan, size, fillpic=(r[4], r[5]))  # fill / pictures checked at selection
    except Exception as e:  # a page that fails here (gone, broken) is left out, as a failed sample is at build
        return dict(kind="rejected", source_path=path, reason=f"{type(e).__name__}: {e}")


DAMAGE = (("light", 0.0), ("medium", 0.0), ("", 0.5), ("", 1.0))  # light / medium crumple (deep level), light / medium water (cockle scale)
VARIANTS = tuple((f, h, u) for u in (False, True) for h in (False, True) for f in (False, True))  # (flip, half turn, upside down: Z max - Z)


def real_maps(specs, maps, damaged, flat):
    """Pages of the plan (closed sheets, seeded) on the real maps of `maps` (prep.realmaps --plain output): every map in each of
    the 8 VARIANTS (spec variant, applied at render), then `damaged` pages on the `flat` sources of least crumple (sources.jsonl
    hf_mm): each in each variant with each DAMAGE on top (spec damage: deep level, water scale), a seeded `damaged` of them.
    A map's pages go only to rows of its own split (maps.jsonl split: train / val / test rows by the shards, holdout): no map is
    in two splits; a split takes them at most at the dataset's share of its rows; the pages that do not fit are left out, named."""
    rows = [json.loads(r) for r in (maps / "maps.jsonl").read_text().splitlines()]
    src = {r["source"]: r for r in rows}
    flat_ids = [src[s["source"]]["id"] for s in sorted((json.loads(r) for r in (maps / "sources.jsonl").read_text().splitlines()), key=lambda r: r["hf_mm"])[:flat]]
    rng = np.random.default_rng(SEED)
    plain = [(r["id"], v, None) for r in rows for v in VARIANTS]
    dmg = [(m, v, d) for m in flat_ids for v in VARIANTS for d in DAMAGE]
    todo = plain + [dmg[k] for k in np.sort(rng.permutation(len(dmg))[:damaged])]
    order = np.random.default_rng(SEED).permutation(len(specs))  # the build's shuffled order: shards of SHARD rows, val / test at the end
    n_sh = -(-len(order) // SHARD)
    k = holdout(n_sh) // 2
    row_split = {int(i): "train" if p < (n_sh - 2 * k) * SHARD else "val" if p < (n_sh - k) * SHARD else "test" for p, i in enumerate(order)}
    map_split = {r["id"]: r["split"] for r in rows}
    closed = [j for j, s in enumerate(specs) if s["combo"][0] != "open"]
    share = len(todo) / len(specs)  # each split takes real-map pages at most at the dataset's share of its rows
    for sp in ("train", "val", "test"):
        free = [closed[j] for j in rng.permutation(len(closed)) if row_split[closed[j]] == sp]
        free = free[: round(share * sum(v == sp for v in row_split.values()))]
        pages = [t for t in todo if map_split[t[0]] == sp]
        if len(pages) > len(free):  # the pages that fit are placed, the rest named
            print(f"real maps {sp}: {len(pages)} pages, {len(free)} closed sheets: {len(pages) - len(free)} left out", flush=True)
        for j, (m, v, dmg) in zip(free, pages):
            specs[j]["map"], specs[j]["variant"] = m, list(v)
            if dmg:
                specs[j]["damage"] = list(dmg)


def cmd_manifest(a):
    c = sqlite3.connect(f"file:{Paths().layouts}/info/manifest.sqlite?mode=ro", uri=True)
    n_sel = c.execute(f"select count(*) from {TABLE}").fetchone()[0]
    rows = c.execute(SQL).fetchall()
    with ProcessPoolExecutor(WORKERS) as ex:
        recs = list(ex.map(record, rows, chunksize=16))
    for m in recs:  # every check is made at selection: a page failing here is left out and named, the run goes on
        if m["kind"] == "rejected":
            print(f"manifest: left out {m['source_path']}: {m['reason']}", flush=True)
    man = [m for m in recs if m["kind"] != "rejected"]
    WORK.mkdir(parents=True, exist_ok=True)
    cli._write_lines(WORK / "manifest.jsonl", man)
    specs = plan(get_preset(PRESET), len(man), SEED, man)
    (WORK / "maps.txt").unlink(missing_ok=True)
    if a.maps:
        real_maps(specs, Path(a.maps), a.damaged, a.flat)
        (WORK / "maps.txt").write_text(str(Path(a.maps).resolve()))
    cli._write_lines(WORK / "plan.jsonl", specs)
    print(f"selection {n_sel} pages, manifest {len(man)} ({sum(e['rotate90'] > 0 for e in man)} landscape turned), plan {len(specs)} -> {WORK}", flush=True)


def cmd_retype(a):
    """plan.jsonl: the generated-map pages of the val / test shards (holdout) get new equal shape types (conditions.retype)."""
    from dspages.conditions import retype

    specs = [json.loads(l) for l in open(WORK / "plan.jsonl")]
    order = np.random.default_rng(SEED).permutation(len(specs))
    n_sh = -(-len(order) // SHARD)
    rows = order[(n_sh - holdout(n_sh)) * SHARD :].tolist()
    done = retype(get_preset(PRESET), specs, rows, SEED)
    cli._write_lines(WORK / "plan.jsonl", specs)
    print(f"{len(done)} of {len(rows)} val / test pages: new shape types (the rest are on real maps)", flush=True)


def _init():
    m = WORK / "maps.txt"
    cli._init(PRESET, str(WORK), SEED, str(WORK / "manifest.jsonl"), maps=m.read_text() if m.exists() else None)


PNG = [cv2.IMWRITE_PNG_COMPRESSION, 1, cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_RLE]  # the noisy photos: faster and 12% smaller than level 3


def encode(o, flat=True):
    """-> warped png, grid blob, flat png (None unless flat: only the val / test shards keep it)."""
    g = np.concatenate([o["grid2d"], o["grid3d"]]).astype(np.float32)
    png = lambda a: cv2.imencode(".png", a, PNG)[1].tobytes()
    return png(o["warped"]), zlib.compress(np.ascontiguousarray(g.view(np.uint8).reshape(-1, 4).T).tobytes(), 1), png(o["flat"]) if flat else None


def job(args):
    """(i, png, grid blob, metadata row, flat png or None) or (i, error string)."""
    i, flat = args
    try:
        desc, _ = cli._layout(i, False)
        surf = cli._geometry(i, False)
        o = make_sample(cli._rng(i, "render"), desc, surf, sample_preset(cli._W["P"], cli._W["plan"][i]))
        w, g, f = encode(o, flat)
        return i, w, g, dict(sample=f"{i:07d}", **o["meta"]), f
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
        """uint8 (1440, 1024), in the val / test shards only."""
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
            print(f"ds {ds}: {'UPLOAD FAILED: ' + repr(f.exception()) if f.exception() else 'already listed'}", flush=True)
            futs.append(f)
            return
        print(f"ds {ds}: sent, {int(time.time() - t0)} s", flush=True)
        c = check_pool.submit(wait_listed, k, f.result(), a.public)
        c.add_done_callback(lambda c: print(f"ds {ds}: {'UPLOAD FAILED (listing): ' + repr(c.exception()) if c.exception() else c.result()}", flush=True))
        futs.append(c)

    path = lambda s: WORK / f"ds_{s // SHARDS_PER_DS:02d}" / f"s{s:03d}.npz"
    rows = lambda s: order[s * SHARD : (s + 1) * SHARD].tolist()
    todo = [s for s in range(n_sh) if not path(s).exists()]
    with ProcessPoolExecutor(WORKERS, initializer=_init) as pool:
        # every missing shard's samples in one stream: the workers go on into the next shard while one is written
        res = pool.map(job, [(i, s >= n_sh - holdout(n_sh)) for s in todo for i in rows(s)], chunksize=4)
        for s in range(n_sh):
            ds = s // SHARDS_PER_DS
            d = path(s).parent
            d.mkdir(exist_ok=True)
            if s in todo:
                path(s).with_name(path(s).name + ".tmp").unlink(missing_ok=True)  # a shard a stopped run left half written
                got = [next(res) for _ in rows(s)]
                bad = [x for x in got if isinstance(x[1], str)]
                for x in bad:  # a sample that fails is left out of its shard (the shard keeps the others)
                    print(f"shard {s}: sample {x[0]} failed, left out: {x[1]}", flush=True)
                write_shard(path(s), [x for x in got if not isinstance(x[1], str)])
                print(f"shard {s}: {len(got) - len(bad)} samples, {int(time.time() - t0)} s", flush=True)
                del got, bad  # ~1.4 GB: freed before the next shard's samples are collected, not after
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
    m.add_argument("--damaged", type=int, default=30_000, help="pages on damaged real maps (besides every map in every variant)")
    m.add_argument("--flat", type=int, default=1000, help="least crumpled sources that take the damaged pages")
    m.set_defaults(f=cmd_manifest)
    sub.add_parser("retype").set_defaults(f=cmd_retype)
    b = sub.add_parser("build")
    b.add_argument("--limit", type=int, default=0)
    b.add_argument("--private", dest="public", action="store_false")
    b.add_argument("--no-upload", action="store_true")
    b.set_defaults(f=cmd_build)
    a = ap.parse_args()
    a.f(a)
