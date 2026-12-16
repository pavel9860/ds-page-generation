"""Paper, print and ageing effects on a flat page.

The page is carried as ink coverage a (0 paper .. 1 ink) until it is composited into luminance reflectance:
    lum = paper * texture * (1 - a (1 - ink / paper))
Each effect runs with its config probability and draws its parameters uniformly from the config ranges.
"""

import cv2
import numpy as np

from ..config import LayoutCfg, ShallowCreaseCfg
from ..creases import shallow
from ..noise import fbm, fbm_rotated, fleck_mask, gauss, smooth_noise, warp
from .config import BLUR_LEVELS, CLOUD_STEP, STAIN_LUMA, YELLOW_LUMA  # noqa: F401


INK = (1 - np.arange(256, dtype=np.float32) / 255).astype(np.float32)  # ink coverage of a gray level


def _u(rng, r):
    return float(rng.uniform(*r)) if isinstance(r, tuple) else r


def _grow(box, pad, shape):
    """Box (y0, y1, x0, x1) grown by pad px on every side, within shape."""
    y0, y1, x0, x1 = box
    return max(y0 - pad, 0), min(y1 + pad, shape[0]), max(x0 - pad, 0), min(x1 + pad, shape[1])


def _soft(img, sigma):
    """GaussianBlur of img; a wide one (sigma >= 8 px) on img f times smaller (still >= 4 px there), resized back: the
    same smooth field (within ~1% of its range) at a fraction of the cost."""
    f = max(1, int(sigma // 4))
    if f == 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (max(1, img.shape[1] // f), max(1, img.shape[0] // f)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / f), img.shape[::-1], interpolation=cv2.INTER_LINEAR)


def _blur(m, box, sigma):
    """GaussianBlur of m (zero outside box) computed around box only. -> blurred m, its box."""
    out = np.zeros_like(m)
    big = _grow(box, int(np.ceil(4 * sigma)) + 2, m.shape)
    sl = np.s_[big[0] : big[1], big[2] : big[3]]
    out[sl] = _soft(m[sl], sigma)
    return out, big


def _blob_mask(rng, shape, center, radius, harmonics=3):
    """Soft round blob with a wobbly outline, and the box (y0, y1, x0, x1) outside which it is zero."""
    th = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    r = np.ones_like(th)
    for k in range(1, harmonics + 1):
        r += rng.uniform(0.03, 0.12) / k * np.cos(k * th + rng.uniform(0, 2 * np.pi))
    pts = np.stack([center[0] + radius * r * np.cos(th), center[1] + radius * r * np.sin(th)], -1)
    m = np.zeros(shape, np.float32)
    p = np.round(pts).astype(np.int32)
    cv2.fillPoly(m, [p], 1.0)
    return _blur(
        m,
        _grow((p[:, 1].min(), p[:, 1].max() + 1, p[:, 0].min(), p[:, 0].max() + 1), 1, shape),
        max(1.0, 0.15 * radius),
    )


def variable_blur(img, sigma_map, levels=BLUR_LEVELS):
    """Per-pixel Gaussian blur of sigma_map (px), linear between pre-blurred levels (only the levels sigma_map reaches)."""
    pos = np.interp(sigma_map, levels, np.arange(len(levels))).astype(np.float32)
    if img.ndim == 3:
        pos = pos[..., None]
    out = np.zeros_like(img)
    for k in range(int(np.floor(pos.min())), min(int(np.ceil(pos.max())), len(levels) - 1) + 1):
        wk = np.maximum(1 - np.abs(pos - k), 0)
        out += wk * (img if levels[k] == 0 else cv2.GaussianBlur(img, (0, 0), levels[k]))
    return out


def old_crease_map(rng, w_mm, h_mm, sc: ShallowCreaseCfg):
    """Height map [mm] of old creases on the crease generator's grid (pitch sc.pitch_mm), from the shallow crease generator."""
    lines = shallow.sample(
        rng,
        w_mm,
        h_mm,
        sc.mean_groups,
        sc.p_isolated,
        sc.mean_extra,
        sc.radius_mm,
        sc.spread_deg,
        sc.singles_per_group,
        sc.k,
    )
    return shallow.render(lines, w_mm, h_mm, sc.pitch_mm, sc.w_max_mm), lines


def _logu(rng, r):
    return float(np.exp(rng.uniform(*np.log(r))))


def paper_texture(rng, h, w, px_per_mm, p, k, kp=1.0):
    """Zero-mean paper structure (h, w): fibres (fractal noise stretched along a random direction), formation
    clouds (fractal noise of random scale, octaves and roughness, sometimes domain-warped), sometimes recycled
    flecks (cellular noise), and grain (white noise smoothed to grain_px of the sheet at page_px, kp of its pixels per pixel: the fine structure
    of real paper in a 1.5 MP photo); every scale and
    amplitude drawn per page, the feature sizes times k."""
    sd = int(rng.integers(1 << 30))
    th, stretch = rng.uniform(0, np.pi), _logu(rng, p["fiber_stretch"])
    t = _u(rng, p["fiber_amp"]) * fbm_rotated(
        sd, h, w, 1.0 / px_per_mm, th, stretch, k * _u(rng, p["fiber_mm"]), int(rng.integers(2, 4))
    )
    q = CLOUD_STEP
    cy, cx = (
        v.astype(np.float32)
        for v in np.meshgrid(np.arange(0, h, q) / px_per_mm, np.arange(0, w, q) / px_per_mm, indexing="ij")
    )
    if rng.random() < 0.4:
        cx, cy = warp(sd + 7, cx, cy, k * _logu(rng, p["cloud_mm"]), rng.uniform(1, 10))
    cloud = fbm(sd + 20, cx, cy, k * _logu(rng, p["cloud_mm"]), int(rng.integers(2, 7)), rng.uniform(0.35, 0.7))
    t += _u(rng, p["cloud_amp"]) * cv2.resize(cloud, (w, h), interpolation=cv2.INTER_CUBIC)
    if rng.random() < p["fleck_prob"]:
        t -= _u(rng, p["fleck_amp"]) * fleck_mask(
            sd + 40, h, w, k * _logu(rng, (0.5, 4.0)) * px_per_mm, rng.uniform(0.04, 0.12), rng.uniform(0.1, 0.5)
        )
    grain = cv2.GaussianBlur(gauss(rng, (h, w)), (0, 0), kp * _u(rng, p["grain_px"]))
    t += np.float32(_u(rng, p["grain_amp"]) / max(float(cv2.meanStdDev(grain)[1][0, 0]), 1e-6)) * grain
    return t


def apply(rng, gray, px_per_mm, c: LayoutCfg, sc: ShallowCreaseCfg):
    """uint8 gray page (0 ink .. 255 paper) -> uint8 luminance page and the names of the effects applied. Sizes in px are
    of the sheet at page_px: at px_per_mm they scale with it (the same page at any resolution)."""
    kp = px_per_mm * c.sheet_mm[0] / c.page_px[0]
    ns = rng.uniform(*c.noise_scale)  # factor of this page's noise feature sizes
    fx = {k: e for k, e in c.effects.items() if rng.random() < e.prob}
    h, w = gray.shape
    a = cv2.LUT(gray, INK)

    if "print_spread" in fx:
        p = fx["print_spread"].params
        a = cv2.GaussianBlur(a, (0, 0), kp * _u(rng, p["sigma_px"]))
    if "ink_fade" in fx:
        p = fx["ink_fade"].params
        a *= 1 - _u(rng, p["strength"]) * np.clip(
            0.5 + 0.5 * smooth_noise(rng, (h, w), ns * _u(rng, p["scale_mm"]) * px_per_mm), 0, 1
        )
    if "toner_speckle" in fx:
        p = fx["toner_speckle"].params
        n = rng.poisson(_u(rng, p["density"]) * h * w / kp**2)
        ys, xs = rng.uniform(0, h, n), rng.uniform(0, w, n)
        for y, x, r in zip(ys, xs, rng.integers(p["size_px"][0], p["size_px"][1] + 1, n)):
            cv2.circle(a, (int(x), int(y)), round(kp * r) // 2, float(rng.uniform(0.3, 1.0)), -1)
    if "banding" in fx:
        p = fx["banding"].params
        period = _u(rng, p["period_mm"]) * px_per_mm
        yy = np.arange(h, dtype=np.float32)[:, None] if rng.random() < 0.5 else np.arange(w, dtype=np.float32)[None, :]
        a = np.clip(
            a * (1 - _u(rng, p["amp"]) * (0.5 + 0.5 * np.sin(2 * np.pi * yy / period + rng.uniform(0, 6.3)))), 0, 1
        )

    creases = None
    if "old_creases" in fx:
        p = fx["old_creases"].params
        hs, _ = old_crease_map(rng, w / px_per_mm, h / px_per_mm, sc)  # slope and ridge on the crease grid, then to the page
        gy, gx = np.gradient(hs / sc.pitch_mm)
        az = rng.uniform(0, 2 * np.pi)
        up = lambda f: cv2.resize(f.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        creases = (up(np.cos(az) * gx + np.sin(az) * gy), up(np.abs(hs) / (np.abs(hs).max() + 1e-6)), p)
        a *= 1 - np.float32(_u(rng, p["ink_loss"])) * np.square(np.square(creases[1]))

    paper, ink = _u(rng, c.paper_tone), _u(rng, c.ink_tone)
    tex = np.ones((h, w), np.float32)
    if "paper_texture" in fx:
        tex += paper_texture(rng, h, w, px_per_mm, fx["paper_texture"].params, ns, kp)
    if "show_through" in fx:
        p = fx["show_through"].params
        tex -= np.float32(_u(rng, p["strength"])) * _soft(cv2.flip(a, 1), kp * _u(rng, p["blur_px"]))
    t = a * np.float32(ink / paper - 1)
    t += 1  # ink transmittance
    lum = tex
    lum *= t
    lum *= np.float32(paper)
    if "print_spread" in fx:  # optical dot gain: light entering the paper beside ink spreads under it and is absorbed
        p = fx["print_spread"].params  # (Yule-Nielsen), so paper darkens over ~1 mm around ink, as in real page photos
        lw = _u(rng, p["light_w"])
        lum *= _soft(t, kp * _u(rng, p["light_px"])) * np.float32(lw) + np.float32(1 - lw)

    if "yellowing" in fx:
        p = fx["yellowing"].params
        e = _u(rng, p["edge_mm"]) * px_per_mm
        yy, xx = np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32)
        y = np.exp(np.minimum.outer(np.minimum(yy, h - 1 - yy), np.minimum(xx, w - 1 - xx)) * np.float32(-1 / e))
        k = YELLOW_LUMA * _u(rng, p["strength"])
        lum *= y * np.float32(-0.6 * k) + np.float32(1 - 0.4 * k)
    if "stains" in fx:
        p = fx["stains"].params
        for _ in range(rng.integers(p["n"][0], p["n"][1] + 1)):
            r = _u(rng, p["size_mm"]) * px_per_mm / 2
            m, box = _blob_mask(rng, (h, w), rng.uniform([0, 0], [w, h]), r)
            b = None
            if rng.random() < 0.5:
                b, box = _blur(m, box, 0.15 * r)
            sl = np.s_[box[0] : box[1], box[2] : box[3]]
            ms = m[sl] if b is None else np.clip(m[sl] - b[sl] * 0.8, 0, 1)
            lum[sl] *= 1 - np.float32(STAIN_LUMA * _u(rng, p["strength"])) * ms
    if creases is not None:
        shade, ridge, p = creases
        lum *= (1 + np.float32(_u(rng, p["shade"])) * np.clip(shade, -1, 1)) * (1 - np.float32(_u(rng, p["darken"])) * ridge)
    if "local_blur" in fx:
        p = fx["local_blur"].params
        smap, boxes = np.zeros((h, w), np.float32), []
        for _ in range(rng.integers(p["n"][0], p["n"][1] + 1)):
            sigma = kp * _u(rng, p["sigma_px"])
            m, box = _blob_mask(rng, (h, w), rng.uniform([0, 0], [w, h]), _u(rng, p["size_mm"]) * px_per_mm / 2)
            sl = np.s_[box[0] : box[1], box[2] : box[3]]
            smap[sl] = np.maximum(smap[sl], sigma * m[sl])
            boxes.append(box)
        y0, y1, x0, x1 = (f(b[k] for b in boxes) for k, f in enumerate((min, max, min, max)))
        big = _grow((y0, y1, x0, x1), int(np.ceil(4 * kp * BLUR_LEVELS[-1])) + 2, (h, w))
        part = variable_blur(
            lum[big[0] : big[1], big[2] : big[3]],
            smap[big[0] : big[1], big[2] : big[3]],
            tuple(kp * b for b in BLUR_LEVELS),
        )
        lum[y0:y1, x0:x1] = part[y0 - big[0] : y1 - big[0], x0 - big[2] : x1 - big[2]]
    return cv2.convertScaleAbs(lum, alpha=255), sorted(fx)  # lum >= 0: rounded, saturated at 255
