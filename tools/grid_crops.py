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

from dspages import cli
from dspages.conditions import _bend_cdf, _canonical, _exact, _water, factors, geometry_cond, sample_preset
from dspages.config import get_preset
from dspages.geometry.surface import make_surface
from dspages.render.generate import make_sample

PATCH = 1024
MIN_PAGE = 0.1  # a crop has at least this share of page pixels
TRIES = 50  # crop positions tried per wanted crop
DUMMY = dict(source_path="", page_index=0, kind="grid", language="en", category="grid")
_S = {}


def make_plan(P, n, seed):
    """Specs of n grid photos with exact factor marginals (conditions.plan without the layout sources)."""
    rng = np.random.default_rng(seed)
    cols = {k: _exact(rng, v, n) for k, v in factors(P).items()}
    t, F = _bend_cdf(P.geometry)
    specs = []
    for i in range(n):
        s = _canonical({k: cols[k][i] for k in cols})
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
    _water(P.geometry.water, specs, seed)
    return specs


def split_of(i):
    return "val" if i % 50 == 1 else "test" if i % 50 == 2 else "train"


def init(seed, n_photos, jpeg=0):
    cv2.setNumThreads(1)
    import numba
    from threadpoolctl import threadpool_limits

    numba.set_num_threads(1)
    threadpool_limits(1)
    P = get_preset("grid")
    cli._W.update(P=P, plan=make_plan(P, n_photos, seed), manifest=[DUMMY], fonts=None, seed=seed, jpeg=jpeg)


def render(i):
    """-> (photo image, crossings (n, 3) x, y, visible, page mask, sample meta, spec) of photo i of the plan."""
    P = cli._W["P"]
    spec = cli._W["plan"][i]
    Ps = sample_preset(P, spec)
    desc, _ = cli._layout(i, False)
    s = make_surface(cli._rng(i, "geometry"), Ps.geometry, Ps.paper, geometry_cond(spec), Ps.render.camera)
    surf = {a: s[a].astype(np.float32) for a in ("X", "Y", "Z")} | {a: s[a] for a in ("u", "v", "W", "Wu", "Wv")}
    o = make_sample(cli._rng(i, "render"), desc, surf, Ps)
    return o["warped"], o["cross"], o["mask"], o["meta"], spec


def photo(job):
    """-> (photo index, crops written). Raises with the photo's index."""
    i, k, out = job
    try:
        img, cross, mask, meta_, spec = render(i)
        h, w = img.shape
        rng = np.random.default_rng([cli._W["seed"], i, 77])
        vis = cross[cross[:, 2] > 0, :2]
        crops = []
        for _ in range(k * TRIES):
            if len(crops) == k:
                break
            x0, y0 = int(rng.integers(0, w - PATCH + 1)), int(rng.integers(0, h - PATCH + 1))
            if mask[y0 : y0 + PATCH, x0 : x0 + PATCH].mean() < MIN_PAGE:
                continue
            crops.append((x0, y0))
        if len(crops) < k:
            raise RuntimeError(f"only {len(crops)} of {k} crops have {MIN_PAGE:.0%} page")
        sp = split_of(i)
        rows = []
        for j, (x0, y0) in enumerate(crops):
            q = vis - [x0, y0]
            q = q[(q[:, 0] >= 0) & (q[:, 0] <= PATCH - 1) & (q[:, 1] >= 0) & (q[:, 1] <= PATCH - 1)]  # pixel centres inside the crop
            stem = f"g{i:06d}_{j}"
            crop = img[y0 : y0 + PATCH, x0 : x0 + PATCH]
            if cli._W["jpeg"]:
                cv2.imwrite(str(out / sp / "images" / f"{stem}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, cli._W["jpeg"]])
            else:
                np.savez_compressed(out / sp / "images" / f"{stem}.npz", data=crop)
            pd.DataFrame(q, columns=["x", "y"]).to_csv(out / sp / "gt" / f"{stem}.csv", index=False, float_format="%.3f")
            rows.append(dict(stem=stem, x0=x0, y0=y0, n=len(q)))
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
    a = ap.parse_args()
    out = Path(a.out)
    n_photos = -(-a.n // a.per_photo)
    for sp in ("train", "val", "test"):
        for d in ("images", "gt"):
            (out / sp / d).mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(exist_ok=True)
    run = dict(n=a.n, per_photo=a.per_photo, seed=a.seed, photos=n_photos, jpeg=a.jpeg)
    if (out / "run.json").exists() and json.loads((out / "run.json").read_text()) != run:
        sys.exit(f"{out}/run.json was made with other settings than {run}")
    (out / "run.json").write_text(json.dumps(run))
    todo = [(i, a.per_photo, out) for i in range(n_photos) if not (out / "meta" / f"{i:06d}.json").exists()]
    print(f"{n_photos - len(todo)} photos done, {len(todo)} to do", flush=True)
    t, done = time.time(), 0
    with Pool(a.workers, initializer=init, initargs=(a.seed, n_photos, a.jpeg)) as pool:
        for i, k in pool.imap_unordered(photo, todo):
            done += 1
            if done % 200 == 0:
                print(f"{done}/{len(todo)} photos, {(time.time() - t) / done:.1f} s each", flush=True)
    print(f"done: {len(todo)} photos in {(time.time() - t) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
