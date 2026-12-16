"""Real 3D page maps (GridPages/3d_maps: a printed grid page, its nodes found in a photo and lifted to 3D) as page geometry
for the generator: X, Y, Z [mm] on the (256, 360) page grid, the whole sheet, in the frame of dspages.geometry (rows down
the sheet, X across, Y up, Z toward the viewer, table at Z = 0, sheet 210 x 297 mm).

Source (prepare): every detected node of the CSV lattice is kept; missing nodes are put between them (linear, straight on
past the border, and on past the lattice (extend). Only the shape is taken from it: `net` lays the (256, 360) mesh on it with
every row and column step exactly the sheet's (a Chebyshev net from the middle out; a stretched patch of the 3D solve is not
passed on), in the page frame. Sources whose shapes match (shots of one page) form a group; the split into
train / val / test is made by group.
Variants (sample): flip, half turn, crop with a turn of 5-15 deg or a slide of 5-15 %, a 1.5x zoom for the water-damaged
pages; the crop gets its own mesh (`net`; the cropped page is the whole sheet: the surface is scaled up with it).

python -m dspages.prep.realmaps [--src DIR] [--sets SET ...] [--out DIR] [--total 10000] [--workers 6] [--plain] [--preview]

OUT/maps/m<source>_<variant>.npz  grid3d (3, 360, 256) float32: X, Y, Z [mm]; eye (3): the photo's camera in that frame   (source numbers are shuffled: no category or shot time)
OUT/maps.jsonl                    id, source, group, split, aug (flip, half, mode, theta, scale, centre)
OUT/sources.jsonl                 source, group, split, variants, hf_mm (crumple), category, stem, qc
OUT/qc.json                       checks of the written maps (files, leakage between splits, step uniformity)
"""

import argparse
import csv
import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

from ..config import UVTM
from ..geometry.surface import _arc, _walk, even, frame, surface  # noqa: F401  (the 256 x 360 map as a surface: geometry, shared with generation)
from .config import DUP_MM, MESH, SHEET, SPLIT  # noqa: F401

LATTICE = (144, 100)  # crossings of the printed page on the photos; any other shape is a window cut from it (build_maps.py rect: scale 0.98 is 141 x 98)
TANGENT = 8  # steps the margin's direction is taken over (extend)
PITCH, PAD = 2.00699, 12  # printed pitch along the long side [mm] (the maps' unit); nodes added past the lattice on each side (the mesh reaches past it)
STEP = (SHEET[0] / (MESH[0] - 1), SHEET[1] / (MESH[1] - 1))  # mesh steps [mm]: across, down

SRC = Path(f"{UVTM}/GridPages/3d_maps")
OUT = Path(f"{UVTM}/GridPages/maps3d_256x360")
ROT_DEG, SLIDE, ZOOM = (5.0, 15.0), (0.05, 0.15), (1.4, 1.6)
RARE = ("Book_v1.1.0", "Book_water1.1.0")  # few sources: they get the most variants
ZOOMED = ("Book_water1.1.0",)


def load(path):
    """(R, C, 3) nodes [grid units, camera frame] and the valid mask of one CSV."""
    with open(path) as f:
        rd = csv.reader(f)
        head = next(rd)
        d = np.array([[float(x) if x else np.nan for x in row] for row in rd]).reshape(-1, len(head))
    d = {k: d[:, i] for i, k in enumerate(head)}
    g = np.isfinite(d["row"]) & np.isfinite(d["col"])  # nodes without a grid index: left as holes
    d = {k: v[g] for k, v in d.items()}
    r, c = d["row"].astype(int), d["col"].astype(int)
    P = np.full((r.max() + 1, c.max() + 1, 3), np.nan)
    P[r, c] = np.stack([d["X"], d["Y"], d["Z"]], -1)
    ok = np.zeros(P.shape[:2], bool)
    ok[r, c] = ((d["kept"] > 0) | (d["filled"] > 0)) & np.isfinite(d["Z"]) & (d["Z"] > 1.0)  # a filled cell has a Z when build_maps.py solved it with the dots
    return P, ok


def crumple(G, sigma_mm=10.0):
    """High-frequency relief of a base grid G (360, 256, 3) [mm]: rms of Z minus Z smoothed at sigma_mm (crumples and creases;
    bends, folds and bands are smoother and stay out)."""
    step = SHEET[1] / (G.shape[0] - 1)
    return float((G[..., 2] - ndimage.gaussian_filter(G[..., 2], sigma_mm / step)).std())


def fill(P, ok):
    """P with its missing nodes on a linear interpolation of the detected ones; outside their hull, the nearest detected
    node plus the index offset times the mean row and column steps."""
    V = P.copy()
    if ok.all():
        return V
    rc, miss = np.stack(np.nonzero(ok), 1), np.stack(np.nonzero(~ok), 1)
    lin = LinearNDInterpolator(rc, P[ok])(miss)
    out = np.isnan(lin[:, 0])
    pair = [ok[1:] & ok[:-1], ok[:, 1:] & ok[:, :-1]]
    step = [np.diff(P, axis=a)[pair[a]].mean(0) for a in (0, 1)]
    near = cKDTree(rc).query(miss[out])[1]
    off = miss[out] - rc[near]
    lin[out] = P[ok][near] + off[:, :1] * step[0] + off[:, 1:] * step[1]
    V[~ok] = lin
    return V


def extend(B, axis, n_lo, n):
    """B (R, C, 3), in place, with the nodes before / after the filled stretch (n nodes starting at n_lo along `axis`) put
    straight on: the stretch's mean step over its end TANGENT steps (over fewer, the detection noise at the lattice's edge
    turns the margin and stretches it)."""
    B = B if axis == 1 else B.transpose(1, 0, 2)
    a, b = n_lo, n_lo + n
    lo, hi = (B[:, a + TANGENT] - B[:, a]) / TANGENT, (B[:, b - 1] - B[:, b - 1 - TANGENT]) / TANGENT
    for k in range(1, n_lo + 1):
        B[:, a - k] = B[:, a] - k * lo
    for k in range(B.shape[1] - b):
        B[:, b + k] = B[:, b - 1] + (k + 1) * hi
    return B if axis == 1 else B.transpose(1, 0, 2)


def _line(C, q0, e, u):
    """Parameter points of surface C (spline coefficients (3, R, C), index units) along the parameter line q0 + t e at signed
    distances u [surface units] from q0, both ways: each a straight step of its own length from the one before it (dense
    polyline, 32 samples per index step, then the chords corrected)."""
    T = float(np.abs(u).max()) / max(float(np.linalg.norm(_at(C, (q0 + e)[None])[0] - _at(C, q0[None])[0])), 1e-9) + 4.0
    t = np.linspace(-T, T, int(32 * T) + 1)
    S = _at(C, q0 + t[:, None] * e)
    a = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))]
    a -= np.interp(0.0, t, a)
    v = np.asarray(u, float).copy()
    for _ in range(6):  # arc lengths moved until each chord from the node nearer q0 (q0 itself first) is exactly its step
        for side in (v > 0, v < 0):
            o = np.argsort(np.abs(u[side]))
            ui, vi = u[side][o], v[side][o]
            Pi = _at(C, q0 + np.interp(vi, a, t)[:, None] * e)
            chord = np.linalg.norm(np.diff(np.vstack([_at(C, q0[None]), Pi]), axis=0), axis=1)
            want = np.abs(np.diff(np.r_[0.0, ui]))
            vi = vi + np.sign(ui) * np.cumsum(want - chord)
            v[np.flatnonzero(side)[o]] = vi
    return q0 + np.interp(v, a, t)[:, None] * e


def _at(C, q, d=None):
    """Surface points (n, 3) of spline coefficients C (3, R, C) at parameter points q (n, 2) [row, col index]; d: + d (n, 2)."""
    q = q if d is None else q + d
    return np.stack([ndimage.map_coordinates(c, q.T, order=3, mode="nearest", prefilter=False) for c in C], 1)


def net(S, q0, e, h, shape=MESH[::-1], its=8):
    """Mesh of `shape` (rows, cols) nodes on surface S (R, C, 3) with every row step h[0] and every column step h[1] exactly (a
    Chebyshev net: the sheet laid on the shape without stretch). S only gives the shape (cubic spline over its node indices); the
    mesh is centred at parameter point q0 (row, col), its rows along parameter direction e (unit, (row, col)), its columns
    across. The middle column and row are walked out along their parameter lines, the rest filled from them outward: each node
    at h[0] from its neighbour in its row and h[1] from its neighbour in its column (Newton, all nodes of a diagonal at once).
    -> (rows, cols, 3)."""
    C = np.stack([ndimage.spline_filter(S[..., k], order=3, mode="nearest") for k in range(3)])
    R, W = shape
    e = np.asarray(e, float) / np.linalg.norm(e)
    f = np.array([e[1], -e[0]]) if e[1] >= 0 else np.array([-e[1], e[0]])  # across e, pointing down the rows
    f = f if f[0] >= 0 else -f
    i0, j0 = R // 2, W // 2
    mid = _line(C, np.asarray(q0, float), f, np.array([(i0 - (R - 1) / 2) * h[1]]))[0]  # row i0 on the virtual middle column
    Q = np.full((R, W, 2), np.nan)
    Q[i0] = _line(C, _line(C, mid, e, np.array([(j0 - (W - 1) / 2) * h[0]]))[0], e, (np.arange(W) - j0) * h[0])
    Q[:, j0] = _line(C, Q[i0, j0], f, (np.arange(R) - i0) * h[1])
    I, J = np.meshgrid(np.arange(R), np.arange(W), indexing="ij")
    di, dj = np.sign(I - i0), np.sign(J - j0)
    D = np.abs(I - i0) + np.abs(J - j0)
    D[(di == 0) | (dj == 0)] = 0
    h2 = np.array(h, float) ** 2
    o = np.argsort(D, axis=None, kind="stable")
    cuts = np.searchsorted(D.ravel()[o], np.arange(2, int(D.max()) + 2))
    for d0, d1 in zip(cuts[:-1], cuts[1:]):  # the nodes of one diagonal (distance from the middle row and column) at once
        i, j = np.unravel_index(o[d0:d1], D.shape)
        a, b = Q[i, j - dj[i, j]], Q[i - di[i, j], j]  # row neighbour, column neighbour (done: nearer the middle)
        q = a + b - Q[i - di[i, j], j - dj[i, j]]
        A, B = _at(C, a), _at(C, b)
        res = lambda P: np.stack([((P - A) ** 2).sum(1) - h2[0], ((P - B) ** 2).sum(1) - h2[1]], 1)
        P = _at(C, q)
        g = res(P)
        for _ in range(its):
            if np.abs(g).max() < 1e-10:
                break
            n = len(q)
            Dq = _at(C, np.concatenate([q + [1e-4, 0.0], q + [0.0, 1e-4]]))  # both derivatives from one evaluation
            Su, Sv = (Dq[:n] - P) / 1e-4, (Dq[n:] - P) / 1e-4
            ra, rb = P - A, P - B
            M = 2 * np.stack([np.stack([(ra * Su).sum(1), (ra * Sv).sum(1)], 1), np.stack([(rb * Su).sum(1), (rb * Sv).sum(1)], 1)], 1)
            det = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
            ok = np.abs(det) > 1e-12
            step = np.zeros_like(q)
            step[ok] = np.stack([M[ok, 1, 1] * g[ok, 0] - M[ok, 0, 1] * g[ok, 1], M[ok, 0, 0] * g[ok, 1] - M[ok, 1, 0] * g[ok, 0]], 1) / det[ok, None]
            step = np.clip(step, -0.5, 0.5)
            lam = np.ones(len(q))
            for _ in range(6):  # a step that does not lower the residual is halved
                qn = q - lam[:, None] * step
                Pn = _at(C, qn)
                gn = res(Pn)
                worse = np.abs(gn).sum(1) > np.abs(g).sum(1)
                if not worse.any():
                    break
                lam[worse] *= 0.5
            better = ~worse
            q[better], P[better], g[better] = qn[better], Pn[better], gn[better]
        Q[i, j] = q
    return _at(C, Q.reshape(-1, 2)).reshape(R, W, 3)


def step_error(G):
    """Largest and 99th percentile |step / nominal step - 1| of the (360, 256) grid G, rows and columns."""
    e = np.concatenate(
        [
            (np.linalg.norm(np.diff(G, axis=1), axis=-1) / (SHEET[0] / (MESH[0] - 1)) - 1).ravel(),
            (np.linalg.norm(np.diff(G, axis=0), axis=-1) / (SHEET[1] / (MESH[1] - 1)) - 1).ravel(),
        ]
    )
    return float(np.abs(e).max()), float(np.percentile(np.abs(e), 99))


def prepare(args):
    """(sources row, base page grid (360, 256, 3) [mm]) of one CSV (src, category, stem)."""
    src, cat, stem, pitch_c = args  # pitch_c: mm between the columns (grid_102x144_fit.pdf: 1.98021, square: 2.00699)
    P, ok = load(Path(src) / cat / "csv" / f"{stem}.csv")
    if P.shape[0] < P.shape[1]:
        P, ok = np.rot90(P), np.rot90(ok)
    H, W = ok.shape
    V = fill(np.where(ok[..., None], P, 0.0) * PITCH, ok)  # mm: the map's unit is the printed pitch
    V, eye = frame(V, np.zeros(3), eye=np.zeros(3))  # the camera of the photo, in the page frame
    B = np.zeros((H + 2 * PAD, W + 2 * PAD, 3))  # the lattice, straight on past it (the sheet reaches past the printed grid)
    B[PAD : PAD + H, PAD : PAD + W] = V
    extend(B[PAD : PAD + H], 1, PAD, W)
    extend(B, 0, PAD, H)
    # a window cut at a missing corner or edge (build_maps.py): the part of the page the photo holds is the whole sheet, zoomed
    k = 1.0 if (H, W) == LATTICE else 1.02 * max(SHEET[0] / ((W - 1) * pitch_c), SHEET[1] / ((H - 1) * PITCH))  # the sheet 2 % inside it
    G = net(B * k, (PAD + (H - 1) / 2, PAD + (W - 1) / 2), (0.0, 1.0), STEP)  # only the shape is taken: a mesh of equal steps on it
    G, eye = frame(G, eye=eye * k)
    return dict(
        category=cat, stem=stem, missing=float(1 - ok.mean()), step_err=step_error(G), relief_mm=float(G[..., 2].max()), eye=eye.tolist()
    ), G.astype(np.float32)


def sample(G, aug, eye):
    """(3, 360, 256) float32 page grid of base grid G (360, 256, 3) [mm] under `aug`: flip, half (turn), theta [deg], scale
    (side of the crop / side of the page), centre (offsets as a share of the page, within the slack). The crop is the whole
    sheet again: the surface is scaled up with it and given equal steps. `eye`: the photo's camera in the base grid's frame,
    -> the grid and the camera in the frame of the variant."""
    if not (aug["flip"] or aug["half"] or aug["theta"] or aug["scale"] < 1.0):  # the page itself: the base grid (prepare: uniform, framed)
        return np.moveaxis(G, -1, 0).astype(np.float32), np.asarray(eye, np.float32)
    G = G.astype(np.float64)
    eye = np.asarray(eye, float)
    if aug["flip"]:
        G, eye = (G * np.array([-1.0, 1.0, 1.0]))[:, ::-1], eye * np.array([-1.0, 1.0, 1.0])
    if aug["half"]:
        G = G[::-1, ::-1]
    G, eye = frame(G, eye=eye)
    R, C = G.shape[:2]
    t, s = np.radians(aug["theta"]), aug["scale"]
    if s < 1.0 or t:  # the crop, scaled up to the sheet, gets its own mesh of equal steps on the shape
        q0 = ((R - 1) / 2 + aug["centre"][1] * (R - 1), (C - 1) / 2 + aug["centre"][0] * (C - 1))
        G, eye = frame(net(G / s, q0, (np.sin(t), np.cos(t)), STEP), eye=eye / s)
    return np.moveaxis(G, -1, 0).astype(np.float32), eye


def max_scale(R, C, t):
    """Largest crop side (share of the page) at a turn t [rad] that stays inside the grid."""
    t = abs(t)
    return min(
        (C - 1) / ((C - 1) * np.cos(t) + (R - 1) * np.sin(t)), (R - 1) / ((C - 1) * np.sin(t) + (R - 1) * np.cos(t))
    )


def draw_aug(rng, mode, R, C):
    flip, half = bool(rng.integers(2)), bool(rng.integers(2))
    a = dict(flip=flip, half=half, mode=mode, theta=0.0, scale=1.0, centre=[0.0, 0.0])
    if mode == "rot":
        a["theta"] = float(rng.choice([-1, 1]) * rng.uniform(*ROT_DEG))
        a["scale"] = float(max_scale(R, C, np.radians(a["theta"])))
    elif mode in ("slide", "zoom"):
        a["scale"] = float(1 - rng.uniform(*SLIDE)) if mode == "slide" else float(1 / rng.uniform(*ZOOM))
        if mode == "zoom" and rng.random() < 0.5:
            a["theta"] = float(rng.choice([-1, 1]) * rng.uniform(*ROT_DEG))
            a["scale"] = min(a["scale"], float(max_scale(R, C, np.radians(a["theta"]))))
        slack = (1 - a["scale"]) / 2 if a["theta"] == 0 else 0.0
        if a["theta"]:
            t = abs(np.radians(a["theta"]))
            w, h = a["scale"] * (C - 1), a["scale"] * (R - 1)
            slack_xy = [
                ((C - 1) - (w * np.cos(t) + h * np.sin(t))) / 2 / (C - 1),
                ((R - 1) - (w * np.sin(t) + h * np.cos(t))) / 2 / (R - 1),
            ]
        else:
            slack_xy = [slack, slack]
        a["centre"] = [float(rng.uniform(-v, v)) for v in slack_xy]
    return a


def variants(rng, cat, n, R, C):
    """n distinct (flip, half, mode) variants of a source; the first is the page itself."""
    modes = ["full", "rot", "slide"] + (["zoom"] if cat in ZOOMED else [])
    combos = [(f, h, m) for m in modes for f in (False, True) for h in (False, True)]
    out = []
    for f, h, m in [combos[0]] + [combos[k + 1] for k in rng.permutation(len(combos) - 1)[: n - 1]]:
        out.append({**draw_aug(rng, m, R, C), "flip": f, "half": h})
    return out


def groups(grids, mm=DUP_MM):
    """Group number per source: shapes that match under the flips and half turn within `mm` (rms height) are one group."""

    def desc(P):
        z = ndimage.zoom(P[..., 2], (24 / P.shape[0], 17 / P.shape[1]), order=1)
        return z - z.mean()

    D = [desc(P) for P in grids]
    V = np.stack([np.stack([d, d[:, ::-1], d[::-1], d[::-1, ::-1]]).ravel() for d in D]).reshape(len(D), 4, -1)
    base = np.stack(D).reshape(len(D), -1)
    parent = list(range(len(D)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(len(D)):
        dist = np.sqrt(((V[a + 1 :] - base[a]) ** 2).mean(-1)).min(1)
        for b in np.where(dist < mm)[0] + a + 1:
            parent[find(b)] = find(a)
    roots = {}
    return [roots.setdefault(find(a), len(roots)) for a in range(len(D))]


def write(args):
    out, sid, k, aug, G, eye = args
    grid, eye = sample(G, aug, eye)
    np.savez(out / "maps" / f"m{sid:04d}_{k:02d}.npz", grid3d=grid, eye=eye)


def split_groups(grp, rng):
    """Split name per source: val and test take whole groups (random order) until each has its share of the sources."""
    size, order, split, k = np.bincount(grp), rng.permutation(max(grp) + 1), {}, 0
    for name, share in SPLIT:
        got = 0
        while got < share * len(grp):
            split[order[k]] = name
            got += size[order[k]]
            k += 1
    return [split.get(g, "train") for g in grp]


def allocate(cats, total, rare_cap, rng):
    """Variants per source: rare categories rare_cap each, the rest share what is left of `total` evenly."""
    rare = np.array([c in RARE for c in cats])
    per = np.where(rare, rare_cap, 0)
    rest, idx = total - per.sum(), np.flatnonzero(~rare)
    per[idx] = rest // len(idx)
    per[rng.permutation(idx)[: rest % len(idx)]] += 1
    return per


def check(out, maps, srcs):
    """Checks of the written maps -> OUT/qc.json: every file there, finite, (3, 360, 256); a source and a group in one split
    only; names carry no category or stem; step uniformity over the maps."""
    bad, errs = [], []
    for m in maps:
        G = np.moveaxis(np.load(out / "maps" / f"{m['id']}.npz")["grid3d"], 0, -1)
        if G.shape != (MESH[1], MESH[0], 3) or not np.isfinite(G).all():
            bad.append(m["id"])
        errs.append(step_error(G))
    errs = np.array(errs)
    leak = {
        k: sum(len({s["split"] for s in srcs if s[k] == v}) > 1 for v in {s[k] for s in srcs})
        for k in ("source", "group")
    }
    cats = {s["category"] for s in srcs} | {s["stem"] for s in srcs}
    qc = dict(
        maps=len(maps),
        sources=len(srcs),
        groups=len({s["group"] for s in srcs}),
        bad_files=bad,
        split_maps={n: sum(m["split"] == n for m in maps) for n in ("train", "val", "test")},
        split_sources={n: sum(s["split"] == n for s in srcs) for n in ("train", "val", "test")},
        leaks_across_splits=leak,
        names_with_category_or_stem=sum(any(c in m["id"] for c in cats) for m in maps),
        maps_with_every_step_within_1pct=float((errs[:, 0] < 0.01).mean()),
        maps_p99_step_within_1pct=float((errs[:, 1] < 0.01).mean()),
        maps_with_every_step_within_3pct=float((errs[:, 0] < 0.03).mean()),
        maps_with_filled_nodes=float(np.mean([s["missing"] > 0 for s in srcs])),
        sources_over_5pct_missing=sum(s["missing"] > 0.05 for s in srcs),
    )
    (out / "qc.json").write_text(json.dumps(qc, indent=1))
    return qc


def preview(out, rows, n=48):
    import cv2

    tiles = []
    for r in rows[:n]:
        Z = np.load(out / "maps" / f"{r['id']}.npz")["grid3d"][2]
        img = cv2.applyColorMap(np.clip(Z / max(Z.max(), 1) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        tiles.append(
            cv2.putText(
                cv2.resize(img, (128, 180)), f"{Z.max():.0f}mm {r['aug']['mode']}", (2, 12), 0, 0.4, (255, 255, 255), 1
            )
        )
    cols = 12
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    cv2.imwrite(
        str(out / "preview.jpg"), np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    )


def collect(sets, src):
    """SRC/manifest.csv over the 3D maps of the GridPages sets (<set>/maps3d: csv, report.json rows, pitch.json): stem, set,
    status (ok: usable, else unusable), pitch_col_mm and the solve's metrics; SRC/csv/<stem>.csv hard links of the usable maps.
    A report row without `usable` was solved before the slip check, from a slip-free index: usable."""
    out = src / "csv"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for root in sets:
        rep = json.loads((root / "maps3d" / "report.json").read_text())
        pitch = json.loads((root / "maps3d" / "pitch.json").read_text())["pitch_short_mm"]
        for r in rep["rows"]:
            f = root / "maps3d" / "csv" / f"{r['stem']}.csv"
            if f.exists():
                ok = r.get("usable", 1) == 1
                rows.append(dict(stem=r["stem"], set=root.name, status="ok" if ok else "unusable", pitch_col_mm=pitch,
                                 worst_step=r.get("worst_step", ""), off_px=r.get("off_px", ""), stress=r.get("stress", ""), path=str(f)))
    stems = [r["stem"] for r in rows]
    assert len(set(stems)) == len(stems), "a stem in two sets"
    keep = {r["stem"] for r in rows if r["status"] == "ok"}
    for f in out.glob("*.csv"):
        f.unlink()
    for r in rows:
        if r["stem"] in keep:
            os.link(r.pop("path"), out / f"{r['stem']}.csv")
        else:
            r.pop("path")
    with open(src / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["stem"]))
    print(f"{len(rows)} maps of {[s.name for s in sets]}: {len(keep)} usable -> {src}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--total", type=int, default=10000)
    ap.add_argument("--rare-cap", type=int, default=12, help="variants per source of the rare categories")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plain", action="store_true", help="one unaugmented map per source")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--sets", nargs="+", help="GridPages set roots: their maps3d maps -> SRC (collect) first")
    a = ap.parse_args()
    out, rng = Path(a.out), np.random.default_rng(a.seed)
    (out / "maps").mkdir(parents=True, exist_ok=True)
    idx = Path(a.src) / "index_stats.csv"
    if idx.exists():
        items = sorted((a.src, r["category"], r["stem"], PITCH) for r in csv.DictReader(open(idx)))
    else:  # one folder of maps (SRC/csv/<stem>.csv), the stems of the manifest.csv rows with status ok (--sets: written first)
        if a.sets:
            collect([Path(d) for d in a.sets], Path(a.src))
        items = sorted((a.src, ".", r["stem"], float(r.get("pitch_col_mm") or PITCH)) for r in csv.DictReader(open(Path(a.src) / "manifest.csv")) if r["status"] == "ok")
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(prepare, items, chunksize=8))
    res = [res[k] for k in rng.permutation(len(res))]  # source numbers carry no category or time
    grp = groups([G for _, G in res])
    split = split_groups(grp, rng)
    per = np.ones(len(res), int) if a.plain else allocate([r["category"] for r, _ in res], a.total, a.rare_cap, rng)
    jobs, maps, srcs = [], [], []
    for sid, ((r, G), g, sp, n) in enumerate(zip(res, grp, split, per)):
        srcs.append(dict(source=sid, group=int(g), split=sp, variants=int(n), hf_mm=crumple(G), **r))
        augs = (
            [dict(flip=False, half=False, mode="full", theta=0.0, scale=1.0, centre=[0.0, 0.0])]
            if a.plain
            else variants(rng, r["category"], int(n), *G.shape[:2])
        )
        for k, aug in enumerate(augs):
            jobs.append((out, sid, k, aug, G, r["eye"]))
            maps.append(dict(id=f"m{sid:04d}_{k:02d}", source=sid, group=int(g), split=sp, aug=aug))
    with ProcessPoolExecutor(a.workers) as ex:
        list(ex.map(write, jobs, chunksize=16))
    for name, rows in (("maps", maps), ("sources", srcs)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps(check(out, maps, srcs), indent=1))
    if a.preview:
        preview(out, [maps[i] for i in rng.permutation(len(maps))])


if __name__ == "__main__":
    main()
