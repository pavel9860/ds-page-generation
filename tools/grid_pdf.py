"""The printed grid page (A4 pdf) from GridCfg, the same numbers the generator draws: python tools/grid_pdf.py OUT.pdf [dx dy]
dx, dy [mm]: shift of the grid on the sheet (the printer's slip, within +-GridCfg.slip_mm).

python tools/grid_pdf.py OUT.pdf square|fit: 102 x 144 crossings with 5 mm to the outermost lines at the top and bottom, and
  square  equal cell height and width (pitch = 287 / 143 mm), the left and right margins equal (what is left of the width)
  fit     5 mm to the outermost lines on all four sides: cells 200 / 101 mm wide, 287 / 143 mm high"""

import sys

import numpy as np
import pymupdf

from dspages.config import GridCfg, LayoutCfg
from dspages.layout.grid import crossings, origin_mm

MM = 72 / 25.4


def draw(path, xs, ys, c, sheet_mm):
    """pdf of vertical lines at xs and horizontal lines at ys [mm], each running overshoot_mm past the outermost crossing"""
    doc = pymupdf.open()
    page = doc.new_page(width=sheet_mm[0] * MM, height=sheet_mm[1] * MM)
    shape = page.new_shape()
    for x in xs:
        shape.draw_line((x * MM, (ys[0] - c.overshoot_mm) * MM), (x * MM, (ys[-1] + c.overshoot_mm) * MM))
    for y in ys:
        shape.draw_line(((xs[0] - c.overshoot_mm) * MM, y * MM), ((xs[-1] + c.overshoot_mm) * MM, y * MM))
    shape.finish(width=c.width_mm * MM, color=(0, 0, 0), lineCap=0)
    shape.commit()
    doc.save(path)


def write(path, slip=(0.0, 0.0), c=GridCfg(), sheet_mm=LayoutCfg().sheet_mm):
    o = origin_mm(sheet_mm, c, slip)
    q = crossings(o, sheet_mm, c).reshape(c.rows, c.cols, 2)
    draw(path, q[0, :, 0], q[:, 0, 1], c, sheet_mm)


def write_fit(path, mode, margin=5.0, c=GridCfg(), sheet_mm=LayoutCfg().sheet_mm):
    """mode 'square': pitch from the top / bottom margins, the grid centred across; 'fit': the margins on all four sides"""
    py = (sheet_mm[1] - 2 * margin) / (c.rows - 1)
    px = py if mode == "square" else (sheet_mm[0] - 2 * margin) / (c.cols - 1)
    x0 = (sheet_mm[0] - px * (c.cols - 1)) / 2
    xs, ys = x0 + px * np.arange(c.cols), margin + py * np.arange(c.rows)
    draw(path, xs, ys, c, sheet_mm)
    print(f"{mode}: pitch {px:.4f} x {py:.4f} mm, margins left/right {x0:.2f}, top/bottom {margin:.2f} (to the outermost lines)")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] in ("square", "fit"):
        write_fit(sys.argv[1], sys.argv[2])
    else:
        write(sys.argv[1], tuple(float(v) for v in sys.argv[2:4]) if len(sys.argv) > 3 else (0.0, 0.0))
