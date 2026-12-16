"""Projection-profile deskew (ported from smartcrop-pdf-web's deskew.ts),
for raster sources without a reliable text layer: standalone scans/images,
and PDF pages found to have no extractable text.

Coarse-to-fine angle search on a downscaled, Otsu-binarized copy: the angle
whose rotated row-sum profile has max variance (text lines aligning into
rows) is the deskew angle. Applied to the full-resolution image afterward.
"""

import cv2
import numpy as np
from numba import njit

from .config import (
    _COARSE_STEP,
    _DOWNSCALE_PX,
    _MAX_APPLIED_DEG,
    _MAX_DEG,
    _MAX_SPREAD_DEG,
    _MIN_GAIN,
    _MIN_STRIP_INK,
    _MIN_STRIPS,
    _N_STRIPS,
    _SKIP_ANGLE_DEG,
)  # noqa: F401

# Below this we treat the page as already flat -- skip the warpAffine call
# (and the noise it would otherwise add) entirely. Well above the coarse
# search's own step so a single stray strip can't pass it on noise alone.
# Above this the estimate is treated as a false detection (unrelated
# structure dominating the variance metric, not real page skew) and
# dropped rather than applied.


@njit(cache=True)
def _profiles(ys, xs, h, w, c, s):
    """Row-sum profiles (one per angle: cos c, sin s) of the ink pixels (ys, xs) turned about the centre, nearest row."""
    out = np.zeros((len(c), h))
    for k in range(len(c)):
        for i in range(len(ys)):
            dx, dy = xs[i] - w / 2, ys[i] - h / 2
            r = np.floor(c[k] * dy - s[k] * dx + h / 2 + 0.5)
            q = np.floor(c[k] * dx + s[k] * dy + w / 2 + 0.5)
            if 0 <= r < h and 0 <= q < w:
                out[k, int(r)] += 1.0
    return out


def _row_variances(bw: np.ndarray, angles) -> np.ndarray:
    """Variance of the row-sum profile of bw turned by each angle (degrees, counterclockwise about the centre, as
    cv2.getRotationMatrix2D): every ink pixel projected to its nearest row, no rotated images."""
    h, w = bw.shape
    ys, xs = np.nonzero(bw)
    a = np.radians(np.asarray(angles, float))
    return (_profiles(ys.astype(np.float64), xs.astype(np.float64), h, w, np.cos(a), np.sin(a)) * float(bw.max(initial=0))).var(1)


def _row_variance_at_angle(bw: np.ndarray, angle_deg: float) -> float:
    return float(_row_variances(bw, [angle_deg])[0])


def _best_angle(bw: np.ndarray, max_deg: float) -> float:
    """Coarse angles over +-max_deg, then a tenth of the step around the best: the first angle of the largest variance."""
    coarse = np.arange(-max_deg, max_deg + 1e-9, _COARSE_STEP)
    best = coarse[np.argmax(_row_variances(bw, coarse))]
    fine = np.r_[best, best - _COARSE_STEP + np.arange(21) * (_COARSE_STEP / 10)]
    return float(fine[np.argmax(_row_variances(bw, fine))])


def estimate_deskew_angle(
    gray: np.ndarray, downscale_px: int = _DOWNSCALE_PX, max_deg: float = _MAX_DEG, n_strips: int = _N_STRIPS
) -> float:
    """gray: uint8 2D. -> angle in degrees (rotate by +angle to deskew): the median of per-strip estimates over
    strips with >= _MIN_STRIP_INK ink, a strip's angle counting only when it sharpens the row profile by
    _MIN_GAIN over 0 deg (else 0); 0 unless >= _MIN_STRIPS strips agree within _MAX_SPREAD_DEG. Frame and rule
    lines without text lines give sharp but spurious peaks; they fail the ink, gain or agreement test."""
    scale = min(1.0, downscale_px / max(gray.shape))
    small = (
        cv2.resize(gray, (round(gray.shape[1] * scale), round(gray.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else gray
    )
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    h = bw.shape[0]
    strip_h = max(1, h // n_strips)
    angles = []
    for i in range(n_strips):
        strip = bw[i * strip_h : min(h, (i + 1) * strip_h)]
        if (strip > 0).mean() < _MIN_STRIP_INK:
            continue
        a = _best_angle(strip, max_deg)
        if _row_variance_at_angle(strip, a) >= _MIN_GAIN * _row_variance_at_angle(strip, 0.0):
            angles.append(a)
        else:
            angles.append(0.0)
    if len(angles) < _MIN_STRIPS or np.ptp(angles) > _MAX_SPREAD_DEG:
        return 0.0
    return float(np.median(angles))


def needs_deskew(angle_deg: float) -> bool:
    return _SKIP_ANGLE_DEG <= abs(angle_deg) <= _MAX_APPLIED_DEG


def detect_rotation(gray: np.ndarray) -> int:
    """Content-based 90-degree orientation: text lines produce sharp
    horizontal-band row variance only when the page is actually upright,
    so picking whichever of (as-is, +90, -90) maximizes it identifies the
    true orientation directly. Aspect ratio alone can't tell a genuinely
    landscape document from a portrait page rotated sideways -- that
    conflation was rotating correctly-oriented landscape pages into
    sideways ones. Run once at manifest-build time, before bbox/crop
    selection, since a 90-degree rotation moves content far enough that
    any bbox/crop computed before it would no longer apply; the decision
    is stored in the manifest and replayed as-is at page-building time.
    Returns one of 0, 90, -90 (degrees to rotate clockwise)."""
    scale = min(1.0, _DOWNSCALE_PX / max(gray.shape))
    small = (
        cv2.resize(gray, (round(gray.shape[1] * scale), round(gray.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else gray
    )
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    candidates = [
        (_row_variance_at_angle(bw, 0.0), 0),
        (_row_variance_at_angle(cv2.rotate(bw, cv2.ROTATE_90_CLOCKWISE), 0.0), 90),
        (_row_variance_at_angle(cv2.rotate(bw, cv2.ROTATE_90_COUNTERCLOCKWISE), 0.0), -90),
    ]
    return max(candidates)[1]


def rotate90(gray: np.ndarray, degrees: int) -> np.ndarray:
    if degrees == 90:
        return cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
    if degrees == -90:
        return cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return gray


def rotate_full_res(img: np.ndarray, angle_deg: float, fill_value: int) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    return cv2.warpAffine(
        img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill_value
    )
