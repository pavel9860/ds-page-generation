"""The printed grid page (A4 pdf) from GridCfg, the same numbers the generator draws: python tools/grid_pdf.py OUT.pdf [dx dy]
dx, dy [mm]: shift of the grid on the sheet (the printer's slip, within +-GridCfg.slip_mm)."""

import sys

import pymupdf

from dspages.config import GridCfg, LayoutCfg
from dspages.layout.grid import crossings, origin_mm

MM = 72 / 25.4


def write(path, slip=(0.0, 0.0), c=GridCfg(), sheet_mm=LayoutCfg().sheet_mm):
    o = origin_mm(sheet_mm, c, slip)
    q = crossings(o, sheet_mm, c).reshape(c.rows, c.cols, 2)
    x0, y0, x1, y1 = q[0, 0, 0], q[0, 0, 1], q[-1, -1, 0], q[-1, -1, 1]
    doc = pymupdf.open()
    page = doc.new_page(width=sheet_mm[0] * MM, height=sheet_mm[1] * MM)
    shape = page.new_shape()
    for x in q[0, :, 0]:
        shape.draw_line((x * MM, (y0 - c.overshoot_mm) * MM), (x * MM, (y1 + c.overshoot_mm) * MM))
    for y in q[:, 0, 1]:
        shape.draw_line(((x0 - c.overshoot_mm) * MM, y * MM), ((x1 + c.overshoot_mm) * MM, y * MM))
    shape.finish(width=c.width_mm * MM, color=(0, 0, 0), lineCap=0)
    shape.commit()
    doc.save(path)


if __name__ == "__main__":
    write(sys.argv[1], tuple(float(v) for v in sys.argv[2:4]) if len(sys.argv) > 3 else (0.0, 0.0))
