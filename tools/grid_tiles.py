"""Tiles of the real grid photos like the training crops: 1024 x 1024 luminance JPEGs (quality 85) at the photo's own scale (no
resizing), cut only inside the page mask of tools/grid_sam.py.

    python tools/grid_tiles.py [--min-page 0.95] [--size 1024]

OUT/<photo stem>_<row>_<col>.jpg and OUT/index.csv (tile, photo, x0, y0, page share). The page mask (made on the small copy of the
photo) is scaled up to the photo. Tiles step by their size from the mask's top-left; a tile is kept when at least --min-page of
it is page.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/run/media/p/D/ML_DS/UVTM/GridPages_v2.0")
PHOTOS, MASKS, OUT = ROOT / "grid_photos", ROOT / "processing" / "masks", ROOT / "processing" / "tiles"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-page", type=float, default=0.95)
    ap.add_argument("--size", type=int, default=1024)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rows = [("tile", "photo", "x0", "y0", "page")]
    photos = sorted(PHOTOS.glob("*.jpg"))
    for f in photos:
        mf = MASKS / f"{f.stem}.png"
        if not mf.exists():
            raise SystemExit(f"no mask for {f.name}")
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        mask = cv2.resize(cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_LINEAR) > 127
        ys, xs = np.nonzero(mask)
        x1, y1 = xs.min(), ys.min()
        for r, y0 in enumerate(range(y1, h - a.size + 1, a.size)):
            for c, x0 in enumerate(range(x1, w - a.size + 1, a.size)):
                share = float(mask[y0 : y0 + a.size, x0 : x0 + a.size].mean())
                if share < a.min_page:
                    continue
                name = f"{f.stem}_{r}_{c}.jpg"
                cv2.imwrite(str(OUT / name), img[y0 : y0 + a.size, x0 : x0 + a.size], [cv2.IMWRITE_JPEG_QUALITY, 85])
                rows.append((name, f.name, x0, y0, f"{share:.3f}"))
    with open(OUT / "index.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    print(f"{len(rows) - 1} tiles from {len(photos)} photos -> {OUT}")


if __name__ == "__main__":
    main()
