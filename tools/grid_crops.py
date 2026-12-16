"""Training crops of printed grid pages: 1024 x 1024 luminance crops of full photos (the `grid` preset: folds, bends,
crumples, creases, water cockle, shading, a gray table, camera effects) with the exact crossings in each crop.

    python tools/grid_crops.py OUT [--n 50000] [--per-photo 12] [--seed 0] [--workers 10] [--jpeg 85]

OUT/<split>/images/<stem>.npz  data: (1024, 1024) uint8 (with --jpeg Q: <stem>.jpg, quality Q)
OUT/<split>/gt/<stem>.csv      x,y: the crossings in the crop (visible, inside it), pixel coordinates
OUT/meta/<photo>.json          per photo: the spec, the crops and their counts; its presence marks the photo done
The split is by photo (val and test 2% each), so crops of one photo never cross splits. A failed photo stops the run
naming it; run the command again to continue.
"""

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from data import dihedral  # nn_cross_detection/src/train/data.py, next to this file on Kaggle
from dspages import cli
from dspages.conditions import _bend_cdf, _canonical, _exact, _water_pages, factors, geometry_cond, sample_preset
from dspages.config import get_preset
from dspages.geometry.surface import make_surface, surface
from dspages.prep import realmaps
from dspages.render.generate import make_sample

PATCH = 1024
STRIDES = (768, 640, 512, 448, 384, 320, 256)  # crop strides tried, coarse to fine
BORDER_MIN = 0.5  # --border-frac crops hold at least this share of page: the page edge and the table beyond it are in the crop
AUG = (1, 2, 4, 6)  # data.dihedral: quarter turn, half turn, horizontal flip, vertical flip
HARD_NN, HARD_MIN = 16.0, 0.05  # a point is squeezed when its nearest neighbour is closer than this; a hard crop has at least this share of them
MIN_PAGE = 0.95  # a crop has at least this share of page pixels: almost a full frame of the page, no background
DUMMY = dict(source_path="", page_index=0, kind="grid", language="en", category="grid")
_S = {}


def make_plan(P, n, seed):
    """Specs of n grid photos with exact factor marginals (conditions.plan without the layout sources)."""
    rng = np.random.default_rng(seed)
    cols = {k: _exact(rng, v, n) for k, v in factors(P).items()}
    t, F = _bend_cdf(P.geometry)
    closed = [j for j in range(n) if cols["combo"][j][0] != "open"]
    specs = []
    for i in range(n):
        s = _canonical({k: cols[k][i] for k in cols})
        if s["combo"][0] == "open":  # an open book squeezes the page onto half a sheet: the lattice is 2:1 anisotropic over the whole crop (10 px rows, 22 px
            s = _canonical({k: cols[k][int(rng.choice(closed))] for k in cols})  # columns), 10% of the crops, never seen on the real photos: a closed page
        book, opened = s["combo"][0] == "book", s["combo"][0] == "open"
        b = np.interp(s.pop("bend_bin"), t, F)
        s["bend_dir"] = float(np.interp(rng.uniform(*((0.0, 1.0) if book else b)), F, t))
        if book or opened:
            s["along_long"] = False
        if opened:
            s["bend_dir"] = 0.0
            s["gsm"] = float(rng.uniform(*P.paper.open_gsm))
        s["entry"] = 0
        specs.append(s)
    _water_pages(P.geometry.water, specs, seed)
    return specs


def split_of(i):
    return "val" if i % 50 == 1 else "test" if i % 50 == 2 else "train"


def map_of(i):
    """(maps dir, its maps.jsonl row) of photo i of this seed: the seeds 1..of take every `of`-th map from the seed-th, so
    they use different maps; the photo's split is the map's (groups of one shape never cross splits)."""
    d, rows = cli._W["maps"]
    return d, rows[cli._W["seed"] - 1 + cli._W["of"] * i]


def init(seed, n_photos, jpeg=0, maps=None, of=1, border=0.0, hard=0.0):
    cv2.setNumThreads(1)
    import numba
    from threadpoolctl import threadpool_limits

    numba.set_num_threads(1)
    threadpool_limits(1)
    P = get_preset("grid")
    cli._W.update(P=P, plan=make_plan(P, n_photos, seed), manifest=[DUMMY], fonts=None, seed=seed, jpeg=jpeg, maps=maps, of=of, border=border, hard=hard)
    if maps:  # real 3D maps (prep.realmaps output) as the page geometry
        cli._W["maps"] = (Path(maps), [json.loads(r) for r in (Path(maps) / "maps.jsonl").read_text().splitlines()])


def render(i):
    """-> (photo image, crossings (n, 3) x, y, visible, page mask, sample meta, spec) of photo i of the plan."""
    P = cli._W["P"]
    spec = cli._W["plan"][i]
    ps = sample_preset(P, spec)
    desc, _ = cli._layout(i, False)
    if cli._W["maps"]:
        surf = surface(map_of(i)[0] / "maps" / f"{map_of(i)[1]['id']}.npz", ps.geometry.sheet_mm)
    else:
        s = make_surface(cli._rng(i, "geometry"), ps.geometry, ps.paper, geometry_cond(spec), ps.render.camera)
        surf = {a: s[a].astype(np.float32) for a in ("X", "Y", "Z")} | {a: s[a] for a in ("u", "v", "W", "Wu", "Wv")}
    o = make_sample(cli._rng(i, "render"), desc, surf, ps)
    return o["warped"], o["cross"], o["mask"], o["meta"], spec


def tiles(mask, stride, lo=None):
    """(y0, x0) of the crops with at least `lo` (MIN_PAGE) page, on a grid of `stride` from the page's corner."""
    lo = MIN_PAGE if lo is None else lo
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    ii = cv2.integral(mask.astype(np.uint8))
    return [
        (y0, x0)
        for y0 in range(int(ys.min()), h - PATCH + 1, stride)
        for x0 in range(int(xs.min()), w - PATCH + 1, stride)
        if ii[y0 + PATCH, x0 + PATCH] - ii[y0, x0 + PATCH] - ii[y0 + PATCH, x0] + ii[y0, x0] >= lo * PATCH * PATCH
    ]


def photo(job):
    """-> (photo index, crops written). The crops are cut as from a real photo (a stride grid over the page, with overlap, at
    least MIN_PAGE page each: the finest stride with at most k crops); what is short of k is made by symmetries of them
    (data.dihedral: quarter turn, half turn, flips). Raises with the photo's index."""
    i, k, out = job
    try:
        img, cross, mask, meta_, spec = render(i)
        rng = np.random.default_rng([cli._W["seed"], i, 77])
        vis = cross[cross[:, 2] > 0, :2]
        full = [(y0, x0) for y0, x0 in tiles(mask, 256, BORDER_MIN)]  # border crops: the 50-95% page tiles of the finest stride
        inner = set(tiles(mask, 256))
        edge = [t for t in full if t not in inner]
        n_edge = min(round(k * cli._W["border"]), len(edge))
        edge = [edge[j] for j in rng.permutation(len(edge))[:n_edge]]
        k -= n_edge
        # hard crops: where the lattice is locally squeezed (neighbour < HARD_NN px: folds, creases), the real misses; the tiles ranked by that share
        near = cKDTree(vis).query(vis, k=2)[0][:, 1] < HARD_NN
        score = lambda t: float(near[(vis[:, 0] >= t[1]) & (vis[:, 0] < t[1] + PATCH) & (vis[:, 1] >= t[0]) & (vis[:, 1] < t[0] + PATCH)].mean() if len(vis) else 0.0)
        hard = sorted(((score(t), t) for t in tiles(mask, 256)), key=lambda z: -z[0])
        hard = [t for sc, t in hard if sc >= HARD_MIN][: round(k * cli._W["hard"])]
        k -= len(hard)
        cuts = [tiles(mask, s) for s in STRIDES]
        fit = [c for c in cuts if 0 < len(c) <= k]
        base = fit[-1] if fit else next((c for c in cuts if c), [])[:k]
        if not base:
            raise RuntimeError(f"no crop has {MIN_PAGE:.0%} page")
        sp = map_of(i)[1]["split"] if cli._W["maps"] else split_of(i)
        todo = [(y0, x0, 0) for y0, x0 in base] + [
            (*base[int(rng.integers(len(base)))], int(rng.choice(AUG))) for _ in range(k - len(base))
        ] + [(y0, x0, 0) for y0, x0 in edge] + [(y0, x0, 0) for y0, x0 in hard]
        rows = []
        for y0, x0, sym in todo:
            q = vis - [x0, y0]
            q = q[(q[:, 0] >= 0) & (q[:, 0] <= PATCH - 1) & (q[:, 1] >= 0) & (q[:, 1] <= PATCH - 1)]  # pixel centres inside the crop
            crop, q = dihedral(img[y0 : y0 + PATCH, x0 : x0 + PATCH], q, sym)
            stem = f"g{i:06d}_{y0}_{x0}" + (f"_a{sym}" if sym else "")
            if cli._W["jpeg"]:
                cv2.imwrite(str(out / sp / "images" / f"{stem}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, cli._W["jpeg"]])
            else:
                np.savez_compressed(out / sp / "images" / f"{stem}.npz", data=crop)
            pd.DataFrame(q, columns=["x", "y"]).to_csv(out / sp / "gt" / f"{stem}.csv", index=False, float_format="%.3f")
            rows.append(dict(stem=stem, x0=x0, y0=y0, aug=sym, n=len(q), page=round(float(mask[y0 : y0 + PATCH, x0 : x0 + PATCH].mean()), 3)))
        meta = dict(photo=i, split=sp, spec=spec, crops=rows, page_frac=float(mask.mean()), effects=meta_["effects"])
        tmp = out / "meta" / f"{i:06d}.json.tmp"
        tmp.write_text(json.dumps(meta, default=str))
        tmp.replace(out / "meta" / f"{i:06d}.json")
        return i, len(rows)
    except Exception as e:
        raise RuntimeError(f"photo {i}: {type(e).__name__}: {e}") from e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--per-photo", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--jpeg", type=int, default=0, help="save crops as JPEG of this quality, not npz")
    ap.add_argument("--maps", help="prep.realmaps --plain output dir: its maps are the page geometry (one photo per map)")
    ap.add_argument("--of", type=int, default=1, help="runs (seeds 1..of) sharing the maps: seed s takes every of-th map from the s-th")
    ap.add_argument("--border-frac", type=float, default=0.0, help="share of each photo's crops that hold the page edge (50-95%% page: the table beyond it is a negative area)")
    ap.add_argument("--hard-frac", type=float, default=0.0, help="share of each photo's crops taken where the lattice is squeezed (neighbour < 16 px), as many as the page has")
    a = ap.parse_args()
    out = Path(a.out)
    n_photos = -(-a.n // a.per_photo)
    if a.maps:  # one photo per map of this seed; the crops per photo reach n over them
        n_photos = len(range(a.seed - 1, len((Path(a.maps) / "maps.jsonl").read_text().splitlines()), a.of))
        a.per_photo = -(-a.n // n_photos)
    for sp in ("train", "val", "test"):
        for d in ("images", "gt"):
            (out / sp / d).mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(exist_ok=True)
    run = dict(n=a.n, per_photo=a.per_photo, seed=a.seed, photos=n_photos, jpeg=a.jpeg, maps=a.maps, of=a.of, border=a.border_frac, hard=a.hard_frac)
    if (out / "run.json").exists() and json.loads((out / "run.json").read_text()) != run:
        sys.exit(f"{out}/run.json was made with other settings than {run}")
    (out / "run.json").write_text(json.dumps(run))
    todo = [(i, a.per_photo, out) for i in range(n_photos) if not (out / "meta" / f"{i:06d}.json").exists()]
    print(f"{n_photos - len(todo)} photos done, {len(todo)} to do", flush=True)
    t, done = time.time(), 0
    with Pool(a.workers, initializer=init, initargs=(a.seed, n_photos, a.jpeg, a.maps, a.of, a.border_frac, a.hard_frac)) as pool:
        for i, k in pool.imap_unordered(photo, todo):
            done += 1
            if done % 200 == 0:
                print(f"{done}/{len(todo)} photos, {(time.time() - t) / done:.1f} s each", flush=True)
    print(f"done: {len(todo)} photos in {(time.time() - t) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
