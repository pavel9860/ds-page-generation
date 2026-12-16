"""Triangle rasterizer for a page grid seen by a pinhole camera: per pixel page coordinates, depth and one
scalar attribute, perspective-correct, nearest surface wins (z-buffer)."""

import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def _raster(px, py, iz, attr, faces, w, h, out_uv, out_a, zbuf):
    na = out_a.shape[2]
    for f in range(faces.shape[0]):
        i0, i1, i2 = faces[f, 0], faces[f, 1], faces[f, 2]
        if iz[i0] <= 0 or iz[i1] <= 0 or iz[i2] <= 0:
            continue
        x0, y0, x1, y1, x2, y2 = px[i0], py[i0], px[i1], py[i1], px[i2], py[i2]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if area == 0.0:
            continue
        xmin = max(int(np.floor(min(x0, min(x1, x2)))), 0)
        xmax = min(int(np.ceil(max(x0, max(x1, x2)))), w - 1)
        ymin = max(int(np.floor(min(y0, min(y1, y2)))), 0)
        ymax = min(int(np.ceil(max(y0, max(y1, y2)))), h - 1)
        if xmin > xmax or ymin > ymax:
            continue
        r = 1.0 / area  # barycentrics linear in the pixel centre (cx, cy): b = c + ax cx + ay cy
        a0x, a0y, c0 = (y1 - y2) * r, (x2 - x1) * r, (x1 * y2 - x2 * y1) * r
        a1x, a1y, c1 = (y2 - y0) * r, (x0 - x2) * r, (x2 * y0 - x0 * y2) * r
        z0, z1, z2 = iz[i0], iz[i1], iz[i2]
        for y in range(ymin, ymax + 1):
            cy = y + 0.5
            cx = xmin + 0.5
            b0 = c0 + a0x * cx + a0y * cy
            b1 = c1 + a1x * cx + a1y * cy
            for x in range(xmin, xmax + 1):
                b2 = 1.0 - b0 - b1
                if b0 >= -1e-7 and b1 >= -1e-7 and b2 >= -1e-7:
                    q = b0 * z0 + b1 * z1 + b2 * z2
                    if q > zbuf[y, x]:
                        zbuf[y, x] = q
                        w0, w1, w2 = b0 * z0 / q, b1 * z1 / q, b2 * z2 / q
                        out_uv[y, x, 0] = w0 * attr[i0, 0] + w1 * attr[i1, 0] + w2 * attr[i2, 0]
                        out_uv[y, x, 1] = w0 * attr[i0, 1] + w1 * attr[i1, 1] + w2 * attr[i2, 1]
                        for k in range(na):
                            out_a[y, x, k] = w0 * attr[i0, 2 + k] + w1 * attr[i1, 2 + k] + w2 * attr[i2, 2 + k]
                b0 += a0x
                b1 += a1x


def grid_faces(nv, nu):
    i = np.arange(nv - 1)[:, None] * nu + np.arange(nu - 1)[None, :]
    i = i.ravel()
    return np.concatenate([np.stack([i, i + 1, i + nu], 1), np.stack([i + 1, i + nu + 1, i + nu], 1)]).astype(np.int64)


def rasterize(pix, depth, attrs, faces, size):
    """pix (N, 2) pixel coords, depth (N,) along the optical axis, attrs (N, 2 + k): the first two are the page
    coordinates, the rest k scalars (one pass for all). -> uv (h, w, 2) NaN off the page, attr (h, w) (k = 1) or (h, w, k),
    depth (h, w) inf off."""
    w, h = size
    uv = np.full((h, w, 2), np.nan, np.float32)
    a = np.zeros((h, w, attrs.shape[1] - 2), np.float32)
    zbuf = np.zeros((h, w), np.float64)
    _raster(
        pix[:, 0].astype(np.float64),
        pix[:, 1].astype(np.float64),
        1.0 / depth.astype(np.float64),
        attrs.astype(np.float64),
        faces,
        w,
        h,
        uv,
        a,
        zbuf,
    )
    with np.errstate(divide="ignore"):
        return uv, a[..., 0] if a.shape[2] == 1 else a, np.where(zbuf > 0, 1.0 / zbuf, np.inf).astype(np.float32)
