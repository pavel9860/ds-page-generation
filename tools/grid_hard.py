"""A small crop set with squeezed lattices: crossings whose nearest neighbour is closer than 14 px (22 px is normal; folds and steep
views compress the grid; in the photos of the v2.0 pages it is 0.1% of the points, in the generated crops 1.5%).

    python tools/grid_hard.py OUT [--train 2000] [--test 500] [--hard 0.3] [--seed 5] [--workers 10] [--jpeg 85]

Photos come from the `grid` preset with steeper books, folds and views (hard_preset). Each photo gives hard crops (windows with
at least --min-share of the points closer than 14 px, found on a 64 px grid of positions) and ordinary ones (random windows
without any such point), so --hard of the crops are hard. Split by photo: OUT/train, OUT/test as in grid_crops.py:
OUT/<split>/images/<stem>.jpg, OUT/<split>/gt/<stem>.csv (x, y in the crop, pixel centres at integers) and OUT/index.csv
(stem, split, hard, share of points under 14 px).
"""

import argparse
import csv
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import cv2
import grid_crops as gc
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

CLOSE_PX = 14.0
STEP = 64


def hard_preset(P):
    """The grid preset with steeper books (spine angle), folds and views than the page-generation defaults."""
    sc = replace(P.geometry.scene, book_deg=(30.0, 80.0), open_deg=(30.0, 90.0), clamp_deg=(15.0, 60.0), fold_angle_deg=(10.0, 80.0), fold_total_deg=110.0)
    g = replace(P.geometry, scene=sc)
    cam = replace(P.render.camera, incidence_deg=80.0)
    return replace(P, geometry=g, render=replace(P.render, camera=cam))


def init(seed, n_photos):
    gc.init(seed, n_photos, 85)
    gc.cli._W["P"] = hard_preset(gc.cli._W["P"])


def windows(vis, mask, shape):
    """-> [(x0, y0, share of its points under CLOSE_PX, points)] over the STEP grid of positions with enough page."""
    h, w = shape
    close = cKDTree(vis).query(vis, k=5)[0][:, 1:].min(1) < CLOSE_PX
    out = []
    ys, xs = np.arange(0, h - gc.PATCH + 1, STEP), np.arange(0, w - gc.PATCH + 1, STEP)
    ex = (np.arange(0, h + 1, STEP), np.arange(0, w + 1, STEP))
    A = np.histogram2d(vis[:, 1], vis[:, 0], ex)[0]
    Q = np.histogram2d(vis[close, 1], vis[close, 0], ex)[0]
    c = gc.PATCH // STEP
    for y in ys:
        for x in xs:
            if mask[y : y + gc.PATCH, x : x + gc.PATCH].mean() < gc.MIN_PAGE:
                continue
            a, q = A[y // STEP : y // STEP + c, x // STEP : x // STEP + c].sum(), Q[y // STEP : y // STEP + c, x // STEP : x // STEP + c].sum()
            out.append((int(x), int(y), q / max(a, 1), int(a)))
    return out


def photo(job):
    """-> list of (stem, split, hard, share) written for photo i: up to k hard crops (non-overlapping) and k_plain ordinary ones."""
    i, k_hard, k_plain, min_share, out = job
    try:
        img, cross, mask, _, _ = gc.render(i)
        vis = cross[cross[:, 2] > 0, :2]
        ws = windows(vis, mask, img.shape)
        rng = np.random.default_rng([gc.cli._W["seed"], i, 99])
        sp = "test" if i % 5 == 4 else "train"
        picked, rows = [], []

        def take(cands, n, hard):
            for x0, y0, share, _ in cands:
                if any(abs(p[0] - x0) < gc.PATCH // 2 and abs(p[1] - y0) < gc.PATCH // 2 for p in picked):
                    continue
                picked.append((x0, y0))
                stem = f"h{i:06d}_{len(picked)}"
                crop = img[y0 : y0 + gc.PATCH, x0 : x0 + gc.PATCH]
                q = vis - [x0, y0]
                q = q[(q[:, 0] >= 0) & (q[:, 0] <= gc.PATCH - 1) & (q[:, 1] >= 0) & (q[:, 1] <= gc.PATCH - 1)]
                cv2.imwrite(str(out / sp / "images" / f"{stem}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
                pd.DataFrame(q, columns=["x", "y"]).to_csv(out / sp / "gt" / f"{stem}.csv", index=False, float_format="%.3f")
                rows.append((stem, sp, int(hard), round(float(share), 4)))
                if sum(1 for r in rows if r[2] == int(hard)) >= n:
                    return

        take(sorted([w for w in ws if w[2] >= min_share and w[3] > 500], key=lambda w: -w[2]), k_hard, True)
        plain = [w for w in ws if w[2] == 0 and w[3] > 500]
        rng.shuffle(plain)
        take(plain, k_plain, False)
        return rows
    except Exception as e:
        raise RuntimeError(f"photo {i}: {type(e).__name__}: {e}") from e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--test", type=int, default=500)
    ap.add_argument("--hard", type=float, default=0.3)
    ap.add_argument("--min-share", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-photos", type=int, default=6000)
    a = ap.parse_args()
    out = Path(a.out)
    for sp in ("train", "test"):
        for d in ("images", "gt"):
            (out / sp / d).mkdir(parents=True, exist_ok=True)
    want = {sp: {1: round(n * a.hard), 0: n - round(n * a.hard)} for sp, n in (("train", a.train), ("test", a.test))}
    have = {sp: {1: 0, 0: 0} for sp in want}
    rows, t0, done = [], time.time(), 0
    jobs = ((i, 3, 3, a.min_share, out) for i in range(a.max_photos))
    with Pool(a.workers, initializer=init, initargs=(a.seed, a.max_photos)) as pool:
        for r in pool.imap(photo, jobs):
            done += 1
            for stem, sp, hard, share in r:
                if have[sp][hard] < want[sp][hard]:
                    have[sp][hard] += 1
                    rows.append((stem, sp, hard, share))
                else:
                    (out / sp / "images" / f"{stem}.jpg").unlink()
                    (out / sp / "gt" / f"{stem}.csv").unlink()
            if done % 20 == 0:
                print(f"{done} photos {(time.time() - t0) / 60:.1f} min: {have}", flush=True)
            if all(have[sp][h] >= want[sp][h] for sp in want for h in (0, 1)):
                pool.terminate()
                break
    with open(out / "index.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([("stem", "split", "hard", "share")] + rows)
    print(f"done: {have} from {done} photos in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
