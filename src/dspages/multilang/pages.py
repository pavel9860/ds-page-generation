"""Page composition: hwsynth lines on real PDF pages (forms filled, text gaps) and on handwritten pages"""

import hashlib
from dataclasses import dataclass

import cv2
import numpy as np
import pymupdf

from dspages.pagegen.paper import blend, degrade, free_mask, page_segments  # noqa: F401  (degrade, free_mask, page_segments: this module's API)

from .config import Config


@dataclass
class Bg:
    img: np.ndarray
    prints: list
    fields: list
    labels: list
    occ: np.ndarray
    rules: list
    pmask: np.ndarray
    checks: list


def is_val(name):
    """Split by the content id of a PDF (file name up to the first `_`), so that its pages are in one split."""
    return int(hashlib.md5(name.split("_")[0].encode()).hexdigest(), 16) % 10 == 0


def mostly_picture(pg, cover):
    """True when one picture of the page covers more than `cover` of it: a scan (with or without a text layer of its own OCR), not a digital page."""
    area = abs(pg.rect)
    return any(abs(pymupdf.Rect(i["bbox"]) & pg.rect) > cover * area for i in pg.get_image_info())


def scaled_alpha(ink, k):
    """Ink alpha resized by k (<= 1: handwriting is never enlarged, so it is as sharp as the print around it)."""
    assert k <= 1.0 + 1e-9, k
    h, w = int(ink.shape[0] * k), int(ink.shape[1] * k)
    if h < 4 or w < 4:
        return None
    return cv2.resize(ink, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def paste(img, occ, it, scale, rng, tries, region, cfg: Config):
    """Item on free paper inside region (x0, y0, x1, y1) or the whole page; returns its boxes or None."""
    H, W = img.shape[:2]
    rx0, ry0, rx1, ry1 = map(int, region or (0, 0, W, H))
    if region:
        scale = min(scale, (rx1 - rx0) / it["ink"].shape[1], (ry1 - ry0) / it["ink"].shape[0])
    a = scaled_alpha(it["ink"], scale)
    if a is None or a.shape[0] >= H or a.shape[1] >= W:
        return None
    h, w = a.shape
    for _ in range(tries):
        y = rng.randint(max(ry0, 0), max(min(ry1, H) - h, ry0, 0))
        x = rng.randint(max(rx0, 0), max(min(rx1, W) - w, rx0, 0))
        if y + h <= H and x + w <= W and occ[y : y + h, x : x + w].mean() < cfg.free_cover:
            blend(img, a, it["rgb"], x, y, rng.uniform(*cfg.ink_density))
            occ[y : y + h, x : x + w] = 1
            return [(x + b0 * scale, y + b1 * scale, x + b2 * scale, y + b3 * scale) for b0, b1, b2, b3 in it["boxes"]]
    return None


def line_h(it):
    return it["ink"].shape[0] / len(it["boxes"])


def pick(rng, items, target, used):
    """An item not used yet whose line is at least `target` px tall"""
    free = [it for it in items if id(it) not in used] or items
    ok = [it for it in free if line_h(it) >= target]
    it = rng.choice(ok) if ok else max(free, key=line_h)
    used.add(id(it))
    return it


def fit(it, target):
    """Scale that brings the item's line to `target` px; never above 1 (no enlargement)."""
    return min(target / line_h(it), 1.0)


def yolo_rows(boxes_by_class, W, H, cfg: Config):
    rows = []
    for c, boxes in boxes_by_class:
        for x0, y0, x1, y1 in boxes:
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if x1 - x0 > cfg.min_box_px and y1 - y0 > cfg.min_box_px:
                rows.append(
                    f"{c} {(x0 + x1) / 2 / W:.5f} {(y0 + y1) / 2 / H:.5f} {(x1 - x0) / W:.5f} {(y1 - y0) / H:.5f}"
                )
    return rows


def draw(rng, items, k):
    """k distinct items (fewer if the pool is small)."""
    return rng.sample(items, min(k, len(items)))
