"""Printed grid pages: one line width, anti-aliased by line coverage, centred on the sheet, and the exact positions of
the crossings."""

import numpy as np

from ..config import GridCfg


def dims(sheet_mm, c: GridCfg):
    """(cols, rows) on a sheet: the lattice turned with a landscape sheet (an open book)."""
    return (c.rows, c.cols) if sheet_mm[0] > sheet_mm[1] else (c.cols, c.rows)


def origin_mm(sheet_mm, c: GridCfg, slip=(0.0, 0.0)):
    """(x, y) of the top-left crossing on the sheet [mm]: the grid centred, shifted by slip [mm]."""
    return tuple((s - (n - 1) * c.pitch_mm) / 2 + d for s, n, d in zip(sheet_mm, dims(sheet_mm, c), slip))


def grid_page(w_px, h_px, sheet_mm, origin, c: GridCfg):
    """uint8 (h_px, w_px), 0 ink .. 255 paper: cols x rows lines on a sheet of sheet_mm, centred. The sheet's edges are the
    first and last pixel (the render maps the page's 0..1 to pixels 0..size-1), so px per mm is (size - 1) / sheet."""
    cols, rows = dims((w_px, h_px), c)

    def axis(n_px, size_mm, o, n, other_px, other_mm):
        k = (n_px - 1) / size_mm  # px per mm along this axis
        x = np.arange(n_px, dtype=np.float32) / k - o
        hw = 0.5 * (c.width_mm + c.dot_gain_mm) * (other_px - 1) / other_mm  # half line width, px, across this axis
        cov = np.clip(hw - np.abs(x - np.clip(np.round(x / c.pitch_mm), 0, n - 1) * c.pitch_mm) * k + 0.5, 0, 1)
        out = np.maximum(-x, x - (n - 1) * c.pitch_mm) * k  # px beyond the outermost line, along this axis
        return cov, np.clip(c.overshoot_mm * k - out + 0.5, 0, 1)

    cx, ex = axis(w_px, sheet_mm[0], origin[0], cols, w_px, sheet_mm[0])
    cy, ey = axis(h_px, sheet_mm[1], origin[1], rows, h_px, sheet_mm[1])
    cov = np.maximum(cx[None, :] * ey[:, None], cy[:, None] * ex[None, :])
    return np.round(255 * (1 - cov)).astype(np.uint8)


def crossings(origin, sheet_mm, c: GridCfg):
    """(cols * rows, 2) crossings [mm] on the sheet, the first at origin, row by row."""
    ox, oy = origin
    cols, rows = dims(sheet_mm, c)
    u, v = np.meshgrid(ox + np.arange(cols) * c.pitch_mm, oy + np.arange(rows) * c.pitch_mm)
    return np.stack([u.ravel(), v.ravel()], -1)
