"""3D page grid from a scene.

The profile is solved along direction bend_dir (to the page's u axis, or its v axis with along_long) on the
page's rotated bounding box: p along the profile, g along its generators. Two-profile pages blend strips solved
at n_slices positions across g. Sag (shell under gravity) acts outside the support strip. Shallow creases and a
deep crease network are height maps in page coordinates. The surface is worked out on a page-aligned grid (the
mesh, work_scale times finer): each node takes the profile at its own p, and `fit` gives the sheet its lengths back
(rows, columns and diagonals at once); the mesh is every work_scale-th node.
"""

from dataclasses import replace
from functools import lru_cache

import cv2
import numpy as np
from numba import njit
from scipy import sparse
from scipy.sparse.linalg import splu

from ..config import GeometryCfg, paper_props
from ..creases import cockle, deep, shallow
from ..render.camera import vertex_normals, views
from .config import FIT_ANCHOR, FIT_COARSE, FIT_COARSE_ITS, FIT_ITS
from .sag import sag_field, solve_sag
from .scenes import curve_profile, lerp_scene, sample_ends, scene_label
from .strip import solve_strip


@njit(cache=True)
def _lerp2_k(a0, da, na, b0, db, nb, V, P, out):
    for p in range(P.shape[0]):
        q = (P[p, 0] - a0) / da
        i = min(max(np.int64(np.floor(q)), 0), na - 2)
        s = q - i
        r = (P[p, 1] - b0) / db
        j = min(max(np.int64(np.floor(r)), 0), nb - 2)
        t = r - j
        for c in range(V.shape[2]):
            out[p, c] = (1 - s) * ((1 - t) * V[i, j, c] + t * V[i, j + 1, c]) + s * (
                (1 - t) * V[i + 1, j, c] + t * V[i + 1, j + 1, c]
            )


def _lerp2(axes, values, pts):
    """RegularGridInterpolator's linear interpolation (extrapolating) on evenly spaced axes (one compiled pass, no
    fastmath: numpy's operations in numpy's order)."""
    (a, b), V = axes, np.asarray(values, np.float64)
    V3 = V if V.ndim > 2 else V[..., None]
    P = np.ascontiguousarray(pts, np.float64).reshape(-1, 2)
    out = np.empty((len(P), V3.shape[2]))
    _lerp2_k(float(a[0]), float(a[1] - a[0]), len(a), float(b[0]), float(b[1] - b[0]), len(b), np.ascontiguousarray(V3), P, out)
    return out.reshape(pts.shape[:-1] + V.shape[2:])


@lru_cache(maxsize=2)
def _springs(R, C):
    """The factored matrix of fit's global step on an (R, C) mesh (the same for every sheet of it): the springs (every row,
    column and diagonal step) and each node's anchor."""
    k = np.arange(R * C).reshape(R, C)
    pairs = ((k[:, :-1], k[:, 1:]), (k[:-1], k[1:]), (k[:-1, :-1], k[1:, 1:]), (k[:-1, 1:], k[1:, :-1]))
    I, J = (np.concatenate([p[n].ravel() for p in pairs]) for n in (0, 1))
    m = len(I)
    D = sparse.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[I, J])), shape=(m, R * C))
    return splu((D.T @ D + FIT_ANCHOR * sparse.eye(R * C)).tocsc(), permc_spec="MMD_AT_PLUS_A")


@njit(cache=True)
def _local(S, q, x, h0, h1, anchor):
    """fit's local step, one pass over the nodes x (R, C, 3): the right-hand side of the global solve, each node's springs to its
    8 neighbours at their lengths (rows h0, columns h1, diagonals) plus `anchor` x its point on grid S (bilinear, straight on past
    its border), whose parameter q (R, C, 2) [row, col index] first follows the node (two Gauss-Newton steps)."""
    R, C = x.shape[0], x.shape[1]
    hd = np.sqrt(h0 * h0 + h1 * h1)
    out = np.empty((R * C, 3))
    for r in range(R):
        for c in range(C):
            x0, x1, x2 = x[r, c, 0], x[r, c, 1], x[r, c, 2]
            for it in range(3):
                i = min(max(int(np.floor(q[r, c, 0])), 0), S.shape[0] - 2)
                j = min(max(int(np.floor(q[r, c, 1])), 0), S.shape[1] - 2)
                a, b = q[r, c, 0] - i, q[r, c, 1] - j
                s00, s01, s10, s11 = S[i, j], S[i, j + 1], S[i + 1, j], S[i + 1, j + 1]
                p0 = (1 - a) * ((1 - b) * s00[0] + b * s01[0]) + a * ((1 - b) * s10[0] + b * s11[0])
                p1 = (1 - a) * ((1 - b) * s00[1] + b * s01[1]) + a * ((1 - b) * s10[1] + b * s11[1])
                p2 = (1 - a) * ((1 - b) * s00[2] + b * s01[2]) + a * ((1 - b) * s10[2] + b * s11[2])
                if it == 2:
                    break
                u0, u1, u2 = (1 - b) * (s10[0] - s00[0]) + b * (s11[0] - s01[0]), (1 - b) * (s10[1] - s00[1]) + b * (s11[1] - s01[1]), (1 - b) * (s10[2] - s00[2]) + b * (s11[2] - s01[2])
                v0, v1, v2 = (1 - a) * (s01[0] - s00[0]) + a * (s11[0] - s10[0]), (1 - a) * (s01[1] - s00[1]) + a * (s11[1] - s10[1]), (1 - a) * (s01[2] - s00[2]) + a * (s11[2] - s10[2])
                g00, g01, g11 = u0 * u0 + u1 * u1 + u2 * u2, u0 * v0 + u1 * v1 + u2 * v2, v0 * v0 + v1 * v1 + v2 * v2
                r0 = u0 * (x0 - p0) + u1 * (x1 - p1) + u2 * (x2 - p2)
                r1 = v0 * (x0 - p0) + v1 * (x1 - p1) + v2 * (x2 - p2)
                det = g00 * g11 - g01 * g01
                if det > 1e-300:
                    q[r, c, 0] += (g11 * r0 - g01 * r1) / det
                    q[r, c, 1] += (g00 * r1 - g01 * r0) / det
            o0, o1, o2 = anchor * p0, anchor * p1, anchor * p2
            for k in range(8):
                rr, cc = r + (0, 0, 1, -1, 1, -1, 1, -1)[k], c + (1, -1, 0, 0, 1, -1, -1, 1)[k]
                if rr < 0 or rr >= R or cc < 0 or cc >= C:
                    continue
                e0, e1, e2 = x0 - x[rr, cc, 0], x1 - x[rr, cc, 1], x2 - x[rr, cc, 2]
                f = (h0 if k < 2 else h1 if k < 4 else hd) / max(np.sqrt(e0 * e0 + e1 * e1 + e2 * e2), 1e-300)
                o0 += f * e0
                o1 += f * e1
                o2 += f * e2
            out[r * C + c, 0], out[r * C + c, 1], out[r * C + c, 2] = o0, o1, o2
    return out


def _at_q(S, q):
    """Points (n, k) of grid S (R, C, k) at parameter points q (n, 2), bilinear, straight on past its border."""
    R, C = S.shape[:2]
    i = np.clip(np.floor(q[:, 0]).astype(int), 0, R - 2)
    j = np.clip(np.floor(q[:, 1]).astype(int), 0, C - 2)
    a, b = (q[:, 0] - i)[:, None], (q[:, 1] - j)[:, None]
    return (1 - a) * ((1 - b) * S[i, j] + b * S[i, j + 1]) + a * ((1 - b) * S[i + 1, j] + b * S[i + 1, j + 1])


def step_errors(G, h):
    """Largest and 99th percentile |step / its length on the sheet - 1| of grid G (rows, cols, 3) of sheet steps h (across,
    down): rows, columns and diagonals."""
    L = lambda a: np.linalg.norm(a, axis=-1)
    d = np.hypot(*h)
    e = np.concatenate([(L(np.diff(G, axis=1)) / h[0] - 1).ravel(), (L(np.diff(G, axis=0)) / h[1] - 1).ravel(),
                        (L(G[1:, 1:] - G[:-1, :-1]) / d - 1).ravel(), (L(G[1:, :-1] - G[:-1, 1:]) / d - 1).ravel()])
    return float(np.abs(e).max()), float(np.percentile(np.abs(e), 99))


def fit(S, h, its=FIT_ITS, coarse_its=FIT_COARSE_ITS):
    """S (R, C, 3) laid out again as a sheet of steps h (across, down): every row, column and diagonal step pulled to its length
    on the flat sheet at once (least squares: where the shape cannot be laid without stretch, the stretch and shear are spread
    over all the steps, none taken exactly at the others' cost), each node held to the shape of S (bilinear over its nodes) at
    the point that follows it (it slides along the shape, as far as it needs, not off it). Local / global iterations (Liu et al.
    2013): the springs at their lengths and the nodes' points on S, then one sparse solve with the matrix factored once per mesh
    (_springs)."""
    S = np.ascontiguousarray(S, np.float64)
    R, C, _ = S.shape
    q = np.stack(np.meshgrid(np.arange(R, dtype=np.float64), np.arange(C, dtype=np.float64), indexing="ij"), -1)
    if min(R, C) >= 4 * FIT_COARSE:  # the long slides first, on every 4th node: there they take few iterations
        _, dq = _fit(np.ascontiguousarray(S[::4, ::4]), (4 * h[0], 4 * h[1]), coarse_its, q[::4, ::4] / 4)
        q = q + 4 * _at_q(np.ascontiguousarray(dq), (q / 4).reshape(-1, 2)).reshape(R, C, 2)
    return _fit(S, h, its, q)[0]


def _fit(S, h, its, q):
    """fit's iterations on S from parameter points q (R, C, 2) [S's index] -> (mesh (R, C, 3), q's moves (R, C, 2))."""
    R, C, _ = S.shape
    lu = _springs(R, C)
    qk = np.ascontiguousarray(q, np.float64).copy()
    x = _at_q(S, qk.reshape(-1, 2)).reshape(R, C, 3)
    for _ in range(its):
        x = lu.solve(np.asfortranarray(_local(S, qk, x, float(h[0]), float(h[1]), FIT_ANCHOR))).reshape(R, C, 3)
    return x, qk - q


def _swap(a, b, along_long):
    """Sheet (a along the width, b along the height) <-> L-frame (l along the profile base axis, m across)."""
    return (b, a) if along_long else (a, b)


def _crease_heights(rng, g: GeometryCfg, cond, fold_ls, lm_to_p):
    """Height map [m] on the sheet (rows b, columns a) of the shallow creases and the deep network at the working
    grid's pitch, its axes, and the crease lines [mm]. Shallow creases keep fold_clear_mm from the fold lines (p = const)."""
    w_mm, h_mm = g.sheet_mm
    mesh_step = min(w_mm / (g.mesh[0] - 1), h_mm / (g.mesh[1] - 1))
    step = mesh_step / g.work_scale
    lines, h, pitch = [], None, None
    if cond["shallow"]:
        c = g.shallow
        folds = np.array(fold_ls)
        cand = shallow.sample(
            rng,
            w_mm,
            h_mm,
            c.mean_groups,
            c.p_isolated,
            c.mean_extra,
            c.radius_mm,
            c.spread_deg,
            c.singles_per_group,
            c.k,
        )
        lines = [
            cr
            for cr in cand
            if not len(folds)
            or np.abs(
                lm_to_p(*_swap(cr["line"][:, 0] * 1e-3, cr["line"][:, 1] * 1e-3, cond["along_long"]))[:, None]
                - folds[None, :]
            ).min()
            > c.fold_clear_mm * 1e-3
        ]
        h, pitch = shallow.render(lines, w_mm, h_mm, step, c.w_max_mm), step
    if cond["deep"]:
        net = deep.sample(rng, w_mm, h_mm, cond["deep"], g.deep, mesh_step)
        hd = deep.render(net, w_mm, h_mm, cond["deep"], g.deep, step)
        h, pitch = (hd if h is None else h + hd), step
        lines = lines + net
    if h is None:
        return None, None, lines
    return 1e-3 * h, (np.arange(h.shape[0]) * pitch * 1e-3, np.arange(h.shape[1]) * pitch * 1e-3), lines


def _open_book(solve, length, pp, n, halves, y):
    """An open book's profile: each half solved from the spine in the middle out (clamped there), the first one mirrored.
    y: the halves' states (None: rest). -> s, x, z, states."""
    (sl, xl, zl, yl), (sr, xr, zr, yr) = (
        solve(0.5 * length, pp["q"], pp["bending"], (), (), hf["clamp"], n, y0, hf["base"])
        for hf, y0 in zip(halves, y or (None, None))
    )
    return (
        np.r_[0.5 * length - sl[::-1], 0.5 * length + sr[1:]],
        np.r_[xl[-1] - xl[::-1], xl[-1] + xr[1:]],
        np.r_[zl[::-1], zr[1:]],
        (yl, yr),
    )


def page_points(work, u, v):
    """X, Y, Z [mm] of the page points at sheet coordinates u (across), v (down the rows) [mm]: one bilinear lookup in
    the page-aligned working grid W (3, len(Wv), len(Wu)) [mm] of make_page."""
    return np.moveaxis(_lerp2((work["Wv"], work["Wu"]), np.moveaxis(work["W"], 0, -1), np.stack([v, u], -1)), -1, 0)


def _water(rng, S, g, scale):
    """Cockling of a real water-damaged page (creases.cockle) on the working grid S [m]: field and present band
    energy on a grid of the band tables' pitch over the sheet, the field resized to the working grid."""
    shape = tuple(int(round(L / d)) + 1 for L, d in zip(g.sheet_mm[::-1], cockle.pitch()[::-1]))  # (rows, cols)
    Zt = cv2.resize(1e3 * S[..., 2], shape[::-1], interpolation=cv2.INTER_LINEAR)
    w = g.water
    h = cockle.field(shape, rng, cockle.sample(rng), dict(rms=cockle.bands(Zt).std((1, 2))), scale)
    h = cockle.local(h, rng, rng.uniform(*w.cover), w.region * shape[0] / 360, w.dry)
    h = cv2.resize(h, S.shape[1::-1], interpolation=cv2.INTER_AREA if h.shape[0] > S.shape[0] else cv2.INTER_LINEAR)
    return cockle.along_normal(S, 1e-3 * h)


def _relief(rng, S, g, cond, hmap, axes, u, v):
    """The sheet S (rows, cols, 3) [m] at sheet coordinates u, v [m] with the crease heights hmap (on axes) along its normal, the
    water cockling of cond["water"], then given its lengths back (fit), on the table (z >= 0)."""
    if hmap is not None:
        S = cockle.along_normal(S, _lerp2(axes, hmap, np.stack(np.meshgrid(v, u, indexing="ij"), -1)))
    if cond.get("water", 0.0) > 0:
        S = _water(rng, S, g, cond["water"])
    if cond["combo"][3]:
        S[..., 2] -= S[..., 2].min()
    S[..., 2] = np.maximum(S[..., 2], 0.0)
    S = fit(S, (u[1] - u[0], v[1] - v[0]))
    S[..., 2] = np.maximum(S[..., 2], 0.0)
    return S


def damaged(rng, surf, g: GeometryCfg, deep="", water=0.0):
    """A real map's surface (realmaps.surface: X, Y, Z [mm] on the page grid, mesh nodes) with synthetic damage: crumple creases of
    deep level `deep` (light, medium, ...) and / or water cockling of scale `water`, as make_page puts them on its sheet."""
    cond = dict(combo=(None, 0, False, bool(deep)), shallow=False, deep=deep, along_long=False, water=water)
    u, v = (np.linspace(0.0, L * 1e-3, n) for L, n in zip(g.sheet_mm, g.mesh))
    hmap, axes, _ = _crease_heights(rng, g, cond, [], lambda l_, m_: l_)

    if hmap is not None:
        hmap = hmap - hmap.mean()  # no offset of the whole sheet along its normal
    S = _relief(rng, 1e-3 * np.stack([surf["X"], surf["Y"], surf["Z"]], -1).astype(np.float64), g, cond, hmap, axes, u, v)
    X, Y, Z = (1e3 * S[..., k] for k in range(3))
    return dict(surf, X=X, Y=Y, Z=Z, W=np.stack([X, Y, Z]))


def make_surface(rng, g: GeometryCfg, paper, cond, camera=None):
    """make_page drawn again (up to view_tries) until a camera view of it is possible (camera: CameraCfg; None: once) and its
    strain is physical (box_strain <= max_strain; cockling can stretch the sheet). No physical cockled draw: the page dry."""
    for c in (cond, dict(cond, water=0.0)) if cond.get("water", 0.0) > 0 else (cond,):
        for _ in range(g.view_tries):
            state = rng.bit_generator.state
            s = make_page(rng, g, paper, c)
            s["rng_state"] = state
            if s["box_strain"] <= g.max_strain and (camera is None or seen(s, camera)):
                return s
        if s["box_strain"] <= g.max_strain:  # no view found, but physical: not drawn dry
            return s
    return s


def seen(s, camera):
    """Whether a camera view of a page grid (make_page output) is possible within camera.side_offset."""
    k = camera.view_step
    X, Y, Z = s["X"][::k, ::k], s["Y"][::k, ::k], s["Z"][::k, ::k]
    _, _, _, _, lo, hi = views(
        np.stack([X, Y, Z], -1), vertex_normals(X, Y, Z), replace(camera, view_step=1), camera.side_offset, True
    )
    return bool((lo <= hi).any())


def make_page(rng, g: GeometryCfg, paper, cond, strips=None, sag=None):
    """-> dict with the page grid X, Y, Z [mm] (rows down the sheet, columns across; face up, right-handed: Y points
    up the sheet; levelled by prep.realmaps.frame: Z along the page's mean normal, the lowest point at Z = 0) and what made it: scenes at both ends, paper, conditions, crease lines, max membrane strain of the
    laid-out box, the solved strips (s, x, z) in solve order and the sag at the shell nodes (None: no sag). strips, sag:
    those of a page of the same rng state, not solved again."""
    solved = [] if strips is None else list(strips)
    replay = strips is not None

    def solve(*a):
        if replay:
            return (*solved.pop(0), None)
        r = solve_strip(*a)
        solved.append(r[:3])
        return r

    pp = paper_props(paper, cond["gsm"])
    sw, sh = (s * 1e-3 for s in g.sheet_mm)
    length, width = _swap(sw, sh, cond["along_long"])
    beta = np.radians(cond["bend_dir"])
    cb, sn = np.cos(beta), np.sin(beta)
    lp, wg = length * cb + width * abs(sn), length * abs(sn) + width * cb
    p0, g0 = (0.0, length * sn) if beta >= 0 else (-width * sn, 0.0)

    def lm_to_p(l_, m_):
        return l_ * cb + m_ * sn + p0

    nu, nv = g.mesh
    pitch = min(sw / (nu - 1), sh / (nv - 1))
    up = np.linspace(0.0, lp, int(np.ceil(lp / pitch)) + 1)
    vg = np.linspace(0.0, wg, int(np.ceil(wg / pitch)) + 1)

    sa, sb = sample_ends(rng, g.scene, lp, wg, cond["two"], cond["combo"])
    t = np.linspace(0.0, 1.0, g.n_slices if cond["two"] else 1)
    raw, y = [], None
    for tk in t:
        sc = lerp_scene(sa, sb, tk)
        if sc.get("curve") is not None:
            s, x, z = curve_profile(sc["curve"], lp, g.strip_segments)
        elif sc["halves"]:
            s, x, z, y = _open_book(solve, lp, pp, g.strip_segments // 2, sc["halves"], y)
        else:
            s, x, z, y = solve(
                lp, pp["q"], pp["bending"], sc["folds"], sc["supports"], sc["clamp"], g.strip_segments, y, sc["base"]
            )
        raw.append((s, x, z))
    ws = g.work_scale
    u = np.linspace(0.0, sw, (nu - 1) * ws + 1)
    v = np.linspace(0.0, sh, (nv - 1) * ws + 1)
    l_, m_ = _swap(*np.meshgrid(u, v), cond["along_long"])
    pn, qn = lm_to_p(l_, m_), -l_ * sn + m_ * cb + g0  # page nodes on the profile and its generators

    def blend(q, f):
        """Slice values f(k) blended across the generators at q."""
        k = np.clip(np.searchsorted(t, q / wg, side="right") - 1, 0, max(len(t) - 2, 0))
        k1 = np.minimum(k + 1, len(t) - 1)
        wt = (q / wg - t[k]) / (t[min(1, len(t) - 1)] - t[0] or 1.0)
        return (1 - wt) * f(k) + wt * f(k1)

    xp = [np.interp(pn, s_, x_) for s_, x_, _ in raw]
    zp = [np.interp(pn, s_, z_) for s_, _, z_ in raw]
    x = blend(qn, lambda k: np.choose(k, xp))
    z = blend(qn, lambda k: np.choose(k, zp))
    span = (0.0, wg)
    if sa["supports"]:
        f = rng.uniform(*g.support_frac)
        a0 = rng.uniform(max(0.0, 0.5 - f), min(0.5, 1 - f)) * wg
        span = (a0, a0 + f * wg)
    if span[1] - span[0] < wg:
        if not replay:
            zs = np.array([np.interp(up, s_, z_) for s_, _, z_ in raw])
            zb = blend(vg[:, None], lambda k: zs[k.ravel()])
            sag = solve_sag(up, vg, zb, span, pp, g.shell_nodes)
        z = z + sag_field(up, vg, g.shell_nodes, sag, pn, qn)

    hmap, axes, lines = _crease_heights(rng, g, cond, [f[0] for f in sa["folds"]], lm_to_p)
    z = np.maximum(z, 0.0)
    X, Y = _swap((x - p0) * cb - (qn - g0) * sn, (x - p0) * sn + (qn - g0) * cb, cond["along_long"])
    S = _relief(rng, np.stack([X, sh - Y, z], -1), g, cond, hmap, axes, u, v)

    W = 1e3 * np.moveaxis(frame(S), -1, 0)  # levelled as the real maps: Z along the page's mean normal, lowest point on the table
    work = dict(W=W, Wu=1e3 * u, Wv=1e3 * v)
    X, Y, Z = W[:, ::ws, ::ws]
    u, v = u[::ws], v[::ws]
    return dict(
        X=X,
        Y=Y,
        Z=Z,
        u=1e3 * u,
        v=1e3 * v,
        **work,
        scene_a=sa,
        scene_b=sb,
        label=scene_label(sa),
        paper=pp,
        cond=cond,
        creases=lines,
        strips=[] if replay else solved,
        sag=sag,
        box_strain=float(np.mean([np.abs(np.linalg.norm(np.diff(W, axis=k), axis=0) / np.diff(t)[sl] - 1).mean() for k, t, sl in ((2, work["Wu"], np.s_[None, :]), (1, work["Wv"], np.s_[:, None]))])),  # mean |strain|, rows and columns
    )


# ---- real 3D maps (prep.realmaps output, 256 x 360): read as a surface, levelled, curves re-spaced ----------------------
def surface(path, sheet_mm, flip=False, half=False, upside=False):
    """A written map (OUT/maps/<id>.npz) as the generator's surface (geometry.surface.make_surface's keys): X, Y, Z on
    the page grid, u, v [mm] the sheet's coordinates of its nodes, eye the photo's camera. flip: mirrored, half: turned half a
    circle (as sample's aug; the grid keeps its steps), upside: relief upside down (Z -> Z max - Z; the photo's camera
    is then under the table: none, the renderer draws one). Exact index and sign operations: the map is in the page frame
    already, a mirror or a half turn keeps it there."""
    m = np.load(path)
    G, eye = m["grid3d"], m["eye"].astype(np.float64)
    top = G.reshape(3, -1).max(1)  # the frame's far corner: X, Y, Z >= 0, so a mirror is top - value
    if flip:  # mirrored across: columns reversed, X mirrored
        G, eye = G[:, :, ::-1], eye * [-1, 1, 1] + [top[0], 0, 0]
        G = np.stack([top[0] - G[0], G[1], G[2]])
    if half:  # turned half a circle in the page plane: rows and columns reversed, X and Y mirrored
        G, eye = G[:, ::-1, ::-1], eye * [-1, -1, 1] + [top[0], top[1], 0]
        G = np.stack([top[0] - G[0], top[1] - G[1], G[2]])
    if upside:  # relief upside down; the photo's camera would be under the table
        G, eye = np.stack([G[0], G[1], top[2] - G[2]]), None
    X, Y, Z = (np.ascontiguousarray(G[k], np.float32) for k in range(3))
    u, v = np.linspace(0, sheet_mm[0], X.shape[1]), np.linspace(0, sheet_mm[1], X.shape[0])
    return dict(X=X, Y=Y, Z=Z, u=u, v=v, W=np.stack([X, Y, Z]), Wu=u, Wv=v, eye=eye)


def frame(P, camera=None, eye=None):
    """P (R, C, 3) in the page frame: Z along the page normal (mean cross of the row and column directions), X along the
    columns, Y up, rows going down; shifted to X, Y, Z >= 0. With `camera` (a point), the columns are reversed first when the
    page is seen from behind. `eye` (a point of the same space) is carried along: returned as the second value."""

    def axes(P):  # the summed cross of the row and column steps (inner nodes, central) from one 3 x 3 product: cross is bilinear
        du, dv = (P[1:-1, 2:] - P[1:-1, :-2]).reshape(-1, 3), (P[2:, 1:-1] - P[:-2, 1:-1]).reshape(-1, 3)
        M = dv.T @ du
        n = np.array([M[1, 2] - M[2, 1], M[2, 0] - M[0, 2], M[0, 1] - M[1, 0]])
        return n / np.linalg.norm(n), du.mean(0)

    n, du = axes(P)
    if camera is not None and n @ (camera - P.mean((0, 1))) < 0:
        P = P[:, ::-1]
        n, du = axes(P)
    ex = du - (du @ n) * n
    ex /= np.linalg.norm(ex)
    B = np.stack([ex, np.cross(n, ex), n])  # rows: the new X, Y, Z axes
    Qt = B @ P.reshape(-1, 3).T  # (3, nodes): turned; the shift to X, Y, Z >= 0 takes the translation
    o = Qt.min(1)
    Qt -= o[:, None]
    Q = np.moveaxis(Qt.reshape(3, *P.shape[:2]), 0, -1)
    if eye is not None:
        return Q, B @ eye - o
    return Q


