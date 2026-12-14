"""Pages of source files as grey canvas images."""

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from .config import CONFIG
from .detector import fit

pymupdf.TOOLS.mupdf_display_errors(False)


def page_image(page, cfg=CONFIG):
    """Grey image of an open MuPDF page at its own aspect, its longest side at the canvas height (the canvas's scale)."""
    z = cfg.geometry.canvas_h / max(page.rect.width, page.rect.height)
    pm = page.get_pixmap(matrix=pymupdf.Matrix(z, z), colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w).copy()


def render_page(page, cfg=CONFIG):
    """The page on the canvas (detector.fit)."""
    return fit(page_image(page, cfg), cfg)


def render(path, number, cfg=CONFIG):
    with pymupdf.open(str(path)) as doc:
        return render_page(doc[number], cfg)


def render_other(path, number, cfg=CONFIG):
    """pdftoppm (a pdf; in its own process: MuPDF aborts the worker on some files) or PIL (an image, page 0), on the canvas (detector.fit). None for page > 0 of an image;
    raises when the file cannot be read."""
    k = cfg.kaggle
    if str(path).lower().endswith(".pdf"):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [
                    "pdftoppm",
                    "-gray",
                    "-f",
                    str(number + 1),
                    "-l",
                    str(number + 1),
                    "-scale-to",
                    str(cfg.geometry.canvas_h),
                    str(path),
                    f"{tmp}/o",
                ],
                check=True,
                timeout=k.local_pdf_seconds,
                capture_output=True,
            )
            return fit(cv2.imread(str(sorted(Path(tmp).glob("o*"))[0]), cv2.IMREAD_GRAYSCALE), cfg)
    if number == 0:
        from PIL import Image

        return fit(np.asarray(Image.open(path).convert("L")), cfg)
    return None
