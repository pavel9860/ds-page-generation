"""Content detection on a gray page and the choice of a content-filled window of any aspect ratio."""

import cv2
import numpy as np

from .config import EDGE_STREAK, LINE_KSIZE, LINE_THRESH, PATCH_INK_EPS, SCAN_MAX_SIDE  # noqa: F401


def content_mask(gray, max_side=SCAN_MAX_SIDE):
    """Ink (dark or light strokes on a local background) on a copy downscaled to max_side, and that scale. Thin marks
    along the page border (a scan's edge shadow, the page's own border line) are not ink: they stretched the content box
    to the whole page."""
    s = min(1.0, max_side / max(gray.shape))
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (LINE_KSIZE, LINE_KSIZE))
    hat = cv2.max(cv2.morphologyEx(small, cv2.MORPH_BLACKHAT, k), cv2.morphologyEx(small, cv2.MORPH_TOPHAT, k))
    mask = hat > LINE_THRESH
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    x, y, w, h = st[1:, 0], st[1:, 1], st[1:, 2], st[1:, 3]
    H, W = mask.shape
    edge = (x == 0) | (y == 0) | (x + w == W) | (y + h == H)
    streak = edge & (st[1:, 4] / np.maximum(w, h) <= EDGE_STREAK * min(H, W))  # mean thickness: a scan's edge shadow, a border line
    mask[np.isin(lab, 1 + np.flatnonzero(streak))] = False
    return mask, s


def bbox(mask):
    """(y0, y1, x0, x1) inclusive of the true cells, or None."""
    rows, cols = mask.any(1), mask.any(0)
    if not rows.any():
        return None
    return (
        int(rows.argmax()),
        len(rows) - 1 - int(rows[::-1].argmax()),
        int(cols.argmax()),
        len(cols) - 1 - int(cols[::-1].argmax()),
    )


def window_stats(ink, pics, s, wins, grid):
    """Fill (share of the window's grid x grid patches holding ink) and picture share of windows (k, 4) of
    (x, y, w, h) in page px; ink and pics are integral images of masks at scale s. Parts past the page count as
    empty. -> (fill (k,), share (k,))."""
    wins = np.asarray(wins, float).reshape(-1, 4) * s
    x, y, w, h = wins.T
    H, W = ink.shape[0] - 1, ink.shape[1] - 1
    t = np.linspace(0, 1, grid + 1)
    ys = np.round(y[:, None] + h[:, None] * t).astype(int)
    xs = np.round(x[:, None] + w[:, None] * t).astype(int)
    area = np.maximum(np.diff(ys)[:, :, None] * np.diff(xs)[:, None, :], 1)
    yc, xc = np.clip(ys, 0, H), np.clip(xs, 0, W)
    c = ink[yc[:, :, None], xc[:, None, :]]
    cells = c[:, 1:, 1:] - c[:, :-1, 1:] - c[:, 1:, :-1] + c[:, :-1, :-1]
    fill = (cells > PATCH_INK_EPS * area).mean(axis=(1, 2))
    y0, y1, x0, x1 = yc[:, 0], yc[:, -1], xc[:, 0], xc[:, -1]
    p = pics[y1, x1] - pics[y0, x1] - pics[y1, x0] + pics[y0, x0]
    return fill, p / np.maximum(w * h, 1.0)


def place_window(rng, box, aspect, margin, min_w):
    """Window (x, y, w, h) in page px of aspect w/h around a content box (x0, y0, bw, bh) in page px: its four margins drawn
    in margin (min, max), share of the window; the width is the content's with the left and right ones (at least min_w),
    the height follows from the aspect. Content taller than the window leaves is cut at the bottom: the sheet is blank
    from `cut` (share of the window's height) down, so the bottom margin stays. -> window, cut."""
    x0, y0, bw, bh = box
    left, right, top, bottom = rng.uniform(*margin, 4)
    w = max(bw / (1 - left - right), min_w)
    h = w / aspect
    x, y = x0 - left * w - (w - bw / (1 - left - right)) / 2, y0 - top * h
    kept = min(bh, h * (1 - top - bottom))
    cut = (top * h + kept) / h if kept < bh else 1.0
    return (float(x), float(y), float(w), float(h)), float(cut)
