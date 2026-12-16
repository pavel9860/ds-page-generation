"""Part 1: flat page layouts from the manifest (restyled PDF pages and rasterized documents) with paper effects."""

import cv2
import numpy as np
import pymupdf

from ..config import Preset
from . import paper
from .config import INK_BORDER  # noqa: F401
from .content import bbox, content_mask
from .grid import crossings, dims, grid_page, origin_mm
from .sources import is_pdf, raster_page
from .template import draw_sheet, sheet_layout


def _paper(src):
    """int(np.percentile(src, 95)) of a uint8 page, from its histogram: numpy's linear method, the same value."""
    c = np.cumsum(np.bincount(src.ravel(), minlength=256))
    n, q = src.size, 0.95
    vi = (n - 1) * q  # numpy's virtual index for the linear method
    f = int(np.floor(vi))
    a, b = (float(np.searchsorted(c, min(k, n - 1), side="right")) for k in (f, f + 1))
    g = vi - f
    return int(b - (b - a) * (1 - g) if g >= 0.5 else a + (b - a) * g)


def _crop(src, x, y, w, h, pad):
    """src[y:y + h, x:x + w] with the parts outside src filled with pad."""
    H, W = src.shape
    out = np.full((h, w), pad, np.uint8)
    xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if xb > xa and yb > ya:
        out[ya - y : yb - y, xa - x : xb - x] = src[ya:yb, xa:xb]
    return out


def _raster_sheet(entry, pw, ph, c, image=None):
    """Sheet (pw, ph) px from a raster page: the manifest's window, PDF pages rendered at the zoom that makes it the
    sheet's size (within max_zoom), images resized; image: the page already read (a PDF page: rendered at that zoom, else
    rendered again)."""
    x, y, w, h = entry["window"]
    k = min(pw / w, c.max_zoom) if is_pdf(entry) else 1.0
    fits = image is not None and (not is_pdf(entry) or image.shape == (round(entry["used_h"] * k), round(entry["used_w"] * k)))
    src = image if fits else raster_page(entry, k)
    paper = _paper(src)
    exact = k == pw / w  # rendered at the sheet's size: cut to it
    crop = _crop(src, round(x * k), round(y * k), *((pw, ph) if exact else (round(w * k), round(h * k))), paper)
    if crop.shape != (ph, pw):
        crop = cv2.resize(crop, (pw, ph), interpolation=cv2.INTER_AREA if crop.shape[1] >= pw else cv2.INTER_CUBIC)
    crop[round(entry.get("cut", 1.0) * ph) :] = paper  # content cut at the bottom: the margin blank
    return crop, dict(window=(x, y, w, h), zoom=k, upscale=float(pw / round(w * k)))


def _raster_ink(entry, src, k):
    """Ink box of a raster page's window (src: the page at k x its manifest size), shares of the window (x0, y0, x1,
    y1); a band of INK_BORDER along the window's edges (scan borders, dark page edges) is left out."""
    x, y, w, h = entry["window"]
    paper = _paper(src)
    crop = _crop(src, *(round(v * k) for v in (x, y, w, h)), paper)
    crop[round(entry.get("cut", 1.0) * crop.shape[0]) :] = paper
    mask, _ = content_mask(crop)
    by, bx = (max(1, round(INK_BORDER * n)) for n in mask.shape)
    b = bbox(mask[by:-by, bx:-bx])
    if b is not None:
        b = (b[0] + by, b[1] + by, b[2] + bx, b[3] + bx)
    if b is None:
        return (0.0, 0.0, 1.0, 1.0)
    return (b[2] / mask.shape[1], b[0] / mask.shape[0], (b[3] + 1) / mask.shape[1], (b[1] + 1) / mask.shape[0])


def make_layout(rng, entry, P: Preset, fonts, spread=False, font_pt=None, partner=None):
    """-> dict(desc: what draw_layout draws at any scale, meta). Raster pages (window) and restyled PDF pages (body size,
    scale, margin and seed) as the manifest checked them, grid pages. spread: an open book, the restyled page and its
    neighbour in the PDF side by side in the same fonts, a raster page and partner (a raster entry) side by side; font_pt: a restyled page's body size. desc["ink"]: the ink box
    (x0, y0, x1, y1) as shares of the sheet."""
    c = P.layout
    pw, ph = c.page_px
    ppm = pw / c.sheet_mm[0]
    meta = dict(
        source=entry["source_path"],
        page_index=entry["page_index"],
        kind=entry["kind"],
        language=entry["language"],
        category=entry["category"],
    )
    desc = dict(size=(pw, ph), ppm=ppm, entry=entry)
    if rng.random() < c.grid_prob:
        o = origin_mm(c.sheet_mm, c.grid, rng.uniform(-c.grid.slip_mm, c.grid.slip_mm, 2))
        sw, sh = c.sheet_mm
        ext = [(n - 1) * c.grid.pitch_mm + c.grid.overshoot_mm for n in dims(c.sheet_mm, c.grid)]
        x0, y0 = (v - c.grid.overshoot_mm for v in o)
        desc.update(kind="grid", origin=o, ink=(x0 / sw, y0 / sh, (o[0] + ext[0]) / sw, (o[1] + ext[1]) / sh))
        meta.update(kind="grid", margin=float(x0 / sw), fill=1.0, crossings_mm=crossings(o, c.sheet_mm, c.grid))
    elif entry["kind"] == "raster":
        pages = [entry, partner] if spread and partner is not None else [entry]
        inks, images = [], []
        for i, e in enumerate(pages):  # PDF pages rendered once, at the zoom draw_layout draws them at (scale 1)
            k = min((round((i + 1) * pw / len(pages)) - round(i * pw / len(pages))) / e["window"][2], c.max_zoom) if is_pdf(e) else 1.0
            src = raster_page(e, k)
            inks.append(_raster_ink(e, src, k))
            images.append(src)
        n = len(pages)
        ink = [((a + i) / n, b, (c2 + i) / n, d) for i, (a, b, c2, d) in enumerate(inks)]
        desc.update(
            kind="raster",
            ink=(min(v[0] for v in ink), min(v[1] for v in ink), max(v[2] for v in ink), max(v[3] for v in ink)),
            image=images[0],
        )
        if n > 1:
            desc.update(entries=pages, images=images)
        x, y, w, h = entry["window"]
        meta.update(window=(x, y, w, h), fill=entry["fill"], image_share=entry["picture_share"], margin=entry["margin"])
        if n > 1:
            meta.update(partner=dict(source=partner["source_path"], page_index=partner["page_index"], window=partner["window"]))
    else:
        m = rng.uniform(*c.margin_frac)
        n, seed = entry["page_index"], int(rng.integers(1 << 31))
        pages = [n]
        if spread:
            with pymupdf.open(entry["source_path"]) as doc:
                pages = sorted((n, n + 1 if n + 1 < doc.page_count else max(n - 1, 0)))
        hw = pw // len(pages)
        parts = [
            sheet_layout(entry["source_path"], k, seed, fonts, m, (hw, ph), font_pt and font_pt * ppm * 25.4 / 72)
            for k in pages
        ]
        ink = np.array(
            [[d["ink"][0] + i * hw, d["ink"][1], d["ink"][2] + i * hw, d["ink"][3]] for i, (d, _) in enumerate(parts)]
        )
        desc.update(
            kind="refont",
            parts=[d for d, _ in parts],
            ink=(ink[:, 0].min() / pw, ink[:, 1].min() / ph, ink[:, 2].max() / pw, ink[:, 3].max() / ph),
        )
        meta.update(
            pages=pages, margin=float(m), fill=entry["fill"], body_pt=round(parts[0][1]["body_px"] / ppm * 72 / 25.4, 1)
        )
    desc["effects_seed"] = int(rng.integers(1 << 31))
    desc["rotate180"] = meta["rotate180"] = bool(rng.random() < c.rotate180_prob)
    if desc["rotate180"]:
        x0, y0, x1, y1 = desc["ink"]
        desc["ink"] = (1 - x1, 1 - y1, 1 - x0, 1 - y0)
        if "crossings_mm" in meta:
            meta["crossings_mm"] = np.array(c.sheet_mm) - meta["crossings_mm"]
        if "pages" in meta:
            meta["pages"] = meta["pages"][::-1]
    return dict(desc=desc, meta=meta)


def draw_layout(desc, s, P: Preset):
    """A make_layout description drawn s times the sheet's size (round(page_px * s)): -> (uint8 luminance page with the
    paper effects, uint8 clean sheet, names of the effects)."""
    c = P.layout
    pw, ph = (round(v * s) for v in desc["size"])
    ppm = desc["ppm"] * s
    if desc["kind"] == "grid":
        gray = grid_page(pw, ph, c.sheet_mm, desc["origin"], c.grid)
    elif desc["kind"] == "raster" and "entries" in desc:  # open book: the pages side by side, each on half the sheet
        n = len(desc["entries"])
        xs = [round(i * pw / n) for i in range(n + 1)]
        gray = np.hstack(
            [_raster_sheet(e, xs[i + 1] - xs[i], ph, c, im)[0] for i, (e, im) in enumerate(zip(desc["entries"], desc["images"]))]
        )
    elif desc["kind"] == "raster":
        gray, _ = _raster_sheet(desc["entry"], pw, ph, c, desc["image"])
    else:
        gray = np.full((ph, pw), 255, np.uint8)
        hw = desc["size"][0] // len(desc["parts"])
        for i, d in enumerate(desc["parts"]):
            part = draw_sheet(d, s)
            x0 = round(i * hw * s)
            gray[:, x0 : x0 + part.shape[1]] = part[:ph, : pw - x0]
    page, effects = paper.apply(np.random.default_rng(desc["effects_seed"]), gray, ppm, c, P.geometry.shallow)
    if desc["rotate180"]:
        page, gray = np.ascontiguousarray(page[::-1, ::-1]), np.ascontiguousarray(gray[::-1, ::-1])
    return page, gray, effects
