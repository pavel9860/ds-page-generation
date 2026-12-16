"""Part 3: a photo of a layout page on a 3D page surface, with its flat image, UV map and 3D map.

The frame (the plan's) holds the whole page, cuts it on some sides or all four, the content in view. The flat is the page
part in view: on a cut side it ends at the smallest page margin beyond the content left in view there, then brought to
the sheet's aspect by trimming margins (never the content). The layout is drawn once, at the scale that makes that part
page_px (the flat is a slice of it); the photo samples the same drawing. All at the sheet's aspect, turned portrait
when it is landscape (an open book): photo and flat page_px, the UV and 3D maps the page grid's size (mesh): node
(i, j) is the point at evenly spaced coordinates of the flat, so neither map has holes.
flat   (h, w) uint8: the layout sheet's part in view (luminance)
warped (h, w) uint8: the photo (luminance)
grid2d (2, mesh h, mesh w) float32: x, y of each page node in the photo, in [-1, 1] with align_corners=True (pixel
       centres at -1 and 1): the grid_sample grid that flattens the photo
grid3d (3, mesh h, mesh w) float32: X, Y, Z [mm] of each page node on the curved surface, table z = 0
mask   (h, w) bool: photo pixels on the flat's part of the page
"""

import cv2
import numpy as np
from numba import njit

from ..config import Preset
from ..geometry.surface import page_points
from ..layout.generate import draw_layout
from ..layout.grid import crossings
from . import photo
from .camera import bounds, make_camera, project, vertex_normals
from .config import BG_STEP, CROSS_DEPTH_MM, FLAT_ROUNDS, SHADOW_STEP, SS  # noqa: F401
from .raster import grid_faces, rasterize


def _nodes(n, step):
    return np.unique(np.r_[0:n:step, n - 1])


@njit(cache=True, fastmath=True)
def _footprint(mx, my, inner):
    """Per photo pixel the long axis (ex, ey) of its footprint on the page, one pixel's length (0 off the inner mask), from
    the Jacobian of mx, my (np.gradient's differences: central, one-sided at the edges); and the largest long half-axis^2."""
    h, w = mx.shape
    ex, ey = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    top = 1.0
    for y in range(h):
        y0, y1 = max(y - 1, 0), min(y + 1, h - 1)
        for x in range(w):
            if not inner[y, x]:
                continue
            x0, x1 = max(x - 1, 0), min(x + 1, w - 1)
            a, c = (mx[y, x1] - mx[y, x0]) / (x1 - x0), (my[y, x1] - my[y, x0]) / (x1 - x0)  # d/dx
            b, d = (mx[y1, x] - mx[y0, x]) / (y1 - y0), (my[y1, x] - my[y0, x]) / (y1 - y0)  # d/dy
            m11, m12, m22 = a * a + b * b, a * c + b * d, c * c + d * d  # J J^T: the footprint ellipse on the page
            lam = 0.5 * (m11 + m22 + np.sqrt((m11 - m22) ** 2 + 4 * m12 * m12))  # its long half-axis^2
            top = max(top, lam)
            u, v = (lam - m22, m12) if m11 >= m22 else (m12, lam - m11)
            k = np.sqrt(lam / max(u * u + v * v, 1e-12))
            ex[y, x], ey[y, x] = u * k, v * k
    return ex, ey, top


def _page_in_photo(lin, mx, my, mask):
    """The page at photo pixels (mx, my in page px): each pixel the mean of bilinear taps (one per page px, at most SS) spread over its footprint
    on the page along the footprint's long axis (the major axis of the local Jacobian of mx, my; across it the
    footprint is at most ~1 page px, which the bilinear tap covers): no aliasing on steep views, no blur along the page.
    Edge pixels of the mask: one tap."""
    out = np.zeros(mx.shape, np.float32)  # only the mask's box is sampled (0 elsewhere, the table's)
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not len(rows):
        return out
    box = np.s_[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)[box]
    mx, my = mx[box], my[box]
    ex, ey, top = _footprint(mx, my, inner)  # the box's edge pixels are not inner unless on the photo's edge: as on the whole photo
    n = int(np.clip(np.ceil(np.sqrt(top)), 1, SS))  # taps: one per page px of the longest footprint
    if n == 1:
        out[box] = cv2.remap(lin, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return out
    acc = np.zeros(mx.shape, np.float32)
    for t in [(i + 0.5) / n - 0.5 for i in range(n)]:
        acc += cv2.remap(lin, mx + t * ex, my + t * ey, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out[box] = acc / n
    return out


def _in_view(inside, span, content):
    """-> the page part (u0, v0, u1, v1) the flat may keep given the in-frame nodes inside (nv, nu): per side the page
    edge when the frame shows it along the rows and columns of span, else the nearest-to-content extent of the in-frame
    nodes over them (never inside the content); and their farthest extent (where the flat may grow)."""
    nv, nu = inside.shape
    n = np.array([nu - 1, nv - 1, nu - 1, nv - 1])
    i0, j0 = np.floor(span[:2] * n[:2]).astype(int)
    i1, j1 = np.ceil(span[2:] * n[2:]).astype(int)
    c0, c1 = np.floor(content[:2] * n[:2]).astype(int), np.ceil(content[2:] * n[2:]).astype(int)
    rows, cols = inside[j0 : j1 + 1], inside[:, i0 : i1 + 1]
    idx_u, idx_v = np.arange(nu), np.arange(nv)[:, None]
    first_u, last_u = np.where(rows, idx_u, nu).min(1), np.where(rows, idx_u, -1).max(1)
    first_v, last_v = np.where(cols, idx_v, nv).min(0), np.where(cols, idx_v, -1).max(0)
    tight = np.r_[np.minimum([first_u.max(), first_v.max()], c0), np.maximum([last_u.min(), last_v.min()], c1)]
    loose = np.r_[np.minimum([first_u.min(), first_v.min()], c0), np.maximum([last_u.max(), last_v.max()], c1)]
    return np.clip(tight / n, 0, 1), np.clip(loose / n, 0, 1)


def _flat_part(pix, nv, nu, px, content):
    """The page part the flat keeps: _in_view over the rows and columns of the part itself (from the content's on, until
    it stays the same), brought to the sheet's aspect (_fit_aspect)."""
    inside = ((pix >= 0) & (pix <= np.array(px))).all(1).reshape(nv, nu)
    part = content
    for _ in range(FLAT_ROUNDS):
        new = _fit_aspect(*_in_view(inside, part, content), content)
        if np.allclose(new, part):
            break
        part = new
    return new


def _resize_span(a0, a1, c0, c1, lo, hi, length):
    """Span [a0, a1] brought to `length`: shrunk on its cut sides first (a0 > 0, a1 < 1), then on the others, never
    inside the content [c0, c1]; grown up to [lo, hi] (the page in view), then to the sheet [0, 1]."""
    d = (a1 - a0) - length
    if d > 0:
        for cut in (True, False):
            room = np.array([(a0 > 0) == cut and max(c0 - a0, 0), (a1 < 1) == cut and max(a1 - c1, 0)], float)
            take = room * min(1.0, d / room.sum()) if room.sum() > 0 else room
            a0, a1, d = a0 + take[0], a1 - take[1], d - take.sum()
    for b0, b1 in ((lo, hi), (0.0, 1.0)):
        if d < 0:
            room = np.array([max(a0 - b0, 0), max(b1 - a1, 0)])
            give = room * min(1.0, -d / room.sum()) if room.sum() > 0 else room
            a0, a1, d = a0 - give[0], a1 + give[1], d + give.sum()
    return a0, a1


def _fit_aspect(tight, loose, content):
    """The page part tight (u0, v0, u1, v1) brought to the sheet's aspect (equal shares of both sides): the longer
    span shrunk to the shorter (_resize_span), the shorter grown to what the content leaves of the longer."""
    a = tight.copy()
    k = int(a[2] - a[0] < a[3] - a[1])  # the longer axis: 0 u, 1 v
    o = 1 - k
    a[k], a[k + 2] = _resize_span(a[k], a[k + 2], content[k], content[k + 2], loose[k], loose[k + 2], a[o + 2] - a[o])
    a[o], a[o + 2] = _resize_span(a[o], a[o + 2], content[o], content[o + 2], loose[o], loose[o + 2], a[k + 2] - a[k])
    return np.clip(a, 0.0, 1.0)


def make_sample(rng, layout, surf, P: Preset):
    """layout: layout.generate.make_layout's desc, drawn here once at the flat's scale; surf: geometry.make_surface
    output. -> dict of arrays and meta."""
    c = P.render
    ns = rng.uniform(*P.layout.noise_scale)  # factor of this photo's noise feature sizes
    px = tuple(P.layout.page_px)  # photo and flat (w, h)
    content = np.array(layout["ink"])
    X, Y, Z = surf["X"], surf["Y"], surf["Z"]
    nv, nu = X.shape
    Pts = np.stack([X, Y, Z], -1).reshape(-1, 3)
    N = vertex_normals(X, Y, Z).reshape(-1, 3)
    faces = grid_faces(nv, nu)
    cam, view = make_camera(rng, Pts.reshape(nv, nu, 3), N.reshape(nv, nu, 3), px, c.camera, content, surf.get("eye"))
    pix, depth = project(Pts, cam)
    uu, vv = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
    shading = c.effects["shading"].prob > 0 and rng.random() < c.effects["shading"].prob
    centre = 0.5 * sum(bounds(Pts))
    light = photo.sample_light(rng, c.light, centre) if shading else None
    if shading:
        sv, su = _nodes(nv, SHADOW_STEP), _nodes(nu, SHADOW_STEP)
        coarse = np.stack([X, Y, Z], -1)[sv][:, su].reshape(-1, 3)
        maps = photo.shadow_maps(light, coarse, grid_faces(len(sv), len(su)), centre)
    lit, glare = photo.shade(Pts, N, cam["eye"], light, maps, glare=True) if shading else (np.ones(len(Pts)), np.zeros(len(Pts)))
    if shading:  # light and glare in one pass
        uv, a, zmap = rasterize(pix, depth, np.stack([uu.ravel(), vv.ravel(), lit, glare], -1), faces, px)
        lf, gl = a[..., 0], a[..., 1]
    else:
        uv, lf, zmap = rasterize(pix, depth, np.stack([uu.ravel(), vv.ravel(), lit], -1), faces, px)
        gl = 0.0
    mask = np.isfinite(uv[..., 0])
    crop = _flat_part(pix, nv, nu, px, content)
    scale = 1.0 / max(crop[2] - crop[0], crop[3] - crop[1])
    page, _, paper_fx = draw_layout(layout, scale, P)
    ph, pw = page.shape
    x0 = int(np.clip(round(crop[0] * pw), 0, pw - px[0]))
    y0 = int(np.clip(round(crop[1] * ph), 0, ph - px[1]))
    flat = page[y0 : y0 + px[1], x0 : x0 + px[0]]
    crop = np.array([x0 / (pw - 1), y0 / (ph - 1), (x0 + px[0] - 1) / (pw - 1), (y0 + px[1] - 1) / (ph - 1)])
    lin = cv2.LUT(page, photo.SRGB_TO_LINEAR)
    mx = np.where(mask, uv[..., 0] * np.float32(pw - 1), np.float32(0))
    my = np.where(mask, uv[..., 1] * np.float32(ph - 1), np.float32(0))
    pg = _page_in_photo(lin, mx, my, mask)
    img = (pg + gl * (1.0 - pg)) * lf  # ink (dark) glares toward the paper level where the light mirrors into the camera
    if c.background in ("texture", "gray") and rng.random() >= c.black_prob:
        ys, xs = np.nonzero(~mask)
        bg = np.zeros(mask.shape, np.float32)
        bg[ys, xs] = (
            photo.table_texture(
                rng,
                photo.table_points(cam, px, xs=xs + 0.5, ys=ys + 0.5),
                photo.table_pixel(cam, px),
                ns,
                c.gray_level if c.background == "gray" else None,
            )
            ** 2.2
        )
        if shading:
            q = photo.table_points(cam, px, BG_STEP)
            k = BG_STEP  # only the points the resize below takes table pixels from: cells with table, and their neighbours
            hk, wk = q.shape[:2]
            off = np.pad(~mask, ((0, hk * k - mask.shape[0]), (0, wk * k - mask.shape[1])))
            near = cv2.dilate(off.reshape(hk, k, wk, k).any((1, 3)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            ok = np.isfinite(q[..., 0]) & near
            t = np.ones(q.shape[:2], np.float32)
            t[ok] = photo.shade(q[ok], np.tile([0.0, 0.0, 1.0], (int(ok.sum()), 1)), cam["eye"], light, maps)
            bg = bg * cv2.resize(t, px, interpolation=cv2.INTER_LINEAR)
        img = np.where(mask, img, bg)
    else:
        img[~mask] = 0.0
    warped, effects = photo.camera_effects(rng, img.astype(np.float32), zmap, mask, c)
    meta = dict(
        view=view,
        light=None if light is None else dict(sharp=light["sharp"], ambient=light["ambient"]),
        effects=effects,
        paper_effects=paper_fx,
        page_frac=float(mask.mean()),
        border_on_page=float(np.r_[mask[0], mask[-1], mask[:, 0], mask[:, -1]].mean()),
        flat_part=crop.tolist(),
        flat_scale=scale,
    )
    grid3d, cpix = _flat_nodes(surf, crop, cam)
    grid2d = (cpix / np.array(px) * 2 - 1).T.reshape(2, nv, nu).astype(np.float32)  # align_corners=False: -1, 1 the frame's outer edges
    meta["camera"] = dict(  # OpenCV (pixel centres at integers), in grid3d's frame [mm]: pixel = K (R X + t)
        K=[cam["f"], cam["f"], cam["cx"] - 0.5, cam["cy"] - 0.5], R=np.asarray(cam["R"], float).tolist(), t=(-np.asarray(cam["R"]) @ cam["eye"]).tolist()
    )
    with np.errstate(invalid="ignore"):  # NaN (off the page): False
        u, v = uv[..., 0], uv[..., 1]
        mask = (u >= crop[0]) & (u <= crop[2]) & (v >= crop[1]) & (v <= crop[3])
    o = dict(flat=flat, warped=warped, grid2d=grid2d, grid3d=grid3d, mask=mask, meta=meta)
    if layout["kind"] == "grid":
        o["cross"] = _crossings(layout, surf, cam, zmap, P)
        if px[0] > px[1]:
            o["cross"][:, :2] = np.stack([o["cross"][:, 1], px[0] - 1 - o["cross"][:, 0]], -1)
    return _portrait(o) if px[0] > px[1] else o


def _crossings(layout, surf, cam, zmap, P):
    """(n, 3) float32 x, y, visible: the printed grid's crossings in the photo (pixel centres at integers, as OpenCV), visible when inside the
    frame and not hidden by another part of the page (depth within CROSS_DEPTH_MM of the z-buffer)."""
    sheet = np.array(P.layout.sheet_mm)
    q = crossings(layout["origin"], P.layout.sheet_mm, P.layout.grid)
    if layout["rotate180"]:
        q = sheet - q
    xyz = np.stack(page_points(surf, q[:, 0], q[:, 1]), -1).astype(np.float64)
    pix, depth = project(xyz, cam)
    h, w = zmap.shape
    ix, iy = np.round(pix[:, 0]).astype(int), np.round(pix[:, 1]).astype(int)
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    z = zmap[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)]
    return np.c_[pix - 0.5, inside & (depth <= z + CROSS_DEPTH_MM)].astype(np.float32)


def _flat_nodes(surf, crop, cam):
    """The surface at the page grid's nodes spread over the flat's page part crop (looked up once in the working grid)
    and those nodes in the photo."""
    nv, nu = surf["X"].shape
    gu, gv = np.meshgrid(
        np.linspace(crop[0], crop[2], nu) * surf["u"][-1], np.linspace(crop[1], crop[3], nv) * surf["v"][-1]
    )
    grid3d = np.stack(page_points(surf, gu, gv))
    cpix, _ = project(grid3d.reshape(3, -1).T.astype(np.float64), cam)
    return grid3d.astype(np.float32), cpix


def _portrait(o):
    """A landscape sample (an open book) turned a quarter counterclockwise: images, mask and maps, grid2d's photo
    coordinates (x' = y, y' = -x), grid3d's X, Y (X' = -Y, Y' = X, from 0) and the camera turned with them."""

    def r(a, axes=(0, 1)):
        return np.ascontiguousarray(np.rot90(a, 1, axes))

    g, (X, Y, Z) = r(o["grid2d"], (1, 2)), r(o["grid3d"], (1, 2))
    c = o["meta"]["camera"]
    w = o["warped"].shape[1]
    turn = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # photo x' = y, y' = w - 1 - x
    A, b = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), np.array([Y.max(), -X.min(), 0.0])  # grid3d's turn
    R = turn @ np.array(c["R"]) @ A.T
    camera = dict(K=[c["K"][1], c["K"][0], c["K"][3], w - 1 - c["K"][2]], R=R.tolist(), t=(turn @ np.array(c["t"]) - R @ b).tolist())
    return dict(
        o,
        meta=dict(o["meta"], camera=camera),
        flat=r(o["flat"]),
        warped=r(o["warped"]),
        mask=r(o["mask"]),
        grid2d=np.stack([g[1], -g[0]]),
        grid3d=np.stack([Y.max() - Y, X - X.min(), Z]),
    )
