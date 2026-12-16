"""Source manifest: one JSON line per usable page of the layout corpora (PDF pages, images).

Every page is checked the same way (_page_check): its content (content_mask) fills at least min_fill of its grid
patches and pictures cover at most max_image of it, both measured on the content kept on the sheet.
Raster fields: source_path, page_index, language, category, kind, rotate90, deskew_deg, used_h, used_w (raster
size), window (x, y, w, h in page px), cut (the sheet blank from this share of its height down), margin (the widest),
fill, picture_share. Restyled pages (kind "refont": text set in the PDF, set again in other fonts, sizes and margins
drawn per sample at generation): source_path, page_index, language, category, fill, body_pt. Rejected pages (and the
check they failed) go to <out>.rejected.jsonl.

python -m dspages.prep.manifest --out <paths.manifest>
"""

import argparse
import json
import os
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import cv2
import numpy as np
import pymupdf as fitz

from ..conditions import script
from ..config import Paths, get_preset
from ..layout import refont
from ..layout.content import bbox, content_mask, place_window, window_stats
from ..layout.deskew import detect_rotation, estimate_deskew_angle, needs_deskew, rotate90
from ..layout.pictures import picture_area
from ..layout.sources import RASTER_ZOOM
from .config import FILE_DONE  # noqa: F401

LAYOUTS = Paths().layouts


def _init():
    cv2.setNumThreads(1)
    if not os.path.exists(Paths().jpeg_artifacts):  # optional list of PDF images with strong JPEG artifacts
        return
    with open(Paths().jpeg_artifacts, encoding="utf-8") as f:
        for r in map(json.loads, f):
            _JPEG.setdefault(r["path"], set()).add(r["xref"])


def _seed(path: str) -> int:
    return zlib.crc32(path.encode())


# ---------------------------------------------------------------------------
# per-page processing, shared by pdf and image sources
# ---------------------------------------------------------------------------

_LAYOUT = get_preset("full").layout
_JPEG = {}  # path -> xrefs of its images with strong JPEG artifacts (_init reads them)
WHOLE_FILE = ("unreadable", "crashed", "error")  # rejections of a whole file: not tried again


def render(page, gray=False):
    """RGB (gray: luminance, 1.3x faster) render of a PDF page at the check size (at most RASTER_ZOOM px per pt) -> (img, z px per pt)."""
    z = min(RASTER_ZOOM, _LAYOUT.check_px / max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=fitz.Matrix(z, z), colorspace=fitz.csGRAY if gray else fitz.csRGB, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n).squeeze(2) if gray else np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3), z


def read_image(path):
    """RGB image file decoded reduced (1/2, 1/4, 1/8: no larger than needed for check_px) -> (img, (W, H) of the file), or
    None if unreadable."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            size = im.size
    except Exception:
        return None
    k = next((k for k in (8, 4, 2) if max(size) / k >= _LAYOUT.check_px), 1)
    img = cv2.imread(path, {8: cv2.IMREAD_REDUCED_COLOR_8, 4: cv2.IMREAD_REDUCED_COLOR_4, 2: cv2.IMREAD_REDUCED_COLOR_2, 1: cv2.IMREAD_COLOR}[k])
    return None if img is None else (cv2.cvtColor(img, cv2.COLOR_BGR2RGB), size)


def _reject(path, pi, language, reason, **kw):
    return dict(kind="rejected", source_path=path, page_index=pi, language=language, reason=reason, **kw)


def _page_record(img, path, pi, language, category, scan, size, fillpic=None):
    """Manifest record of a rasterized page (RASTER_ZOOM for PDFs), or a rejected record naming the first failed
    check: rotation (a landscape page turned onto the portrait sheet), fill of a sheet window (cropped or padded with margins),
    pictures (the detector runs only on pages that passed the rest). An accepted scan's skew angle is then
    estimated and stored (raster_page replays rotation and deskew). img (RGB): a reduced render of the page, size (W, H):
    the page in page px (an image's own pixels, a PDF page at RASTER_ZOOM); sizes are stored in page px. fillpic: (fill, picture share) the page was selected by: no fill / picture check."""
    c = _LAYOUT
    pw, ph = c.page_px
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)  # img gray: only with fillpic (no picture check)
    rot = 0
    if gray.shape[1] > gray.shape[0]:  # a landscape page onto the portrait sheet: the way that sets a scan's text upright
        rot = (detect_rotation(gray) if scan else 0) or 90  # if it is sideways, else clockwise (the document sideways)
    W, H = size
    if rot:
        img, gray, W, H = rotate90(img, rot), rotate90(gray, rot), H, W
    f = W / gray.shape[1]  # page px per img px
    mask, s = content_mask(gray)
    b = bbox(mask)
    if b is None:  # no ink: the whole page
        b = (0, mask.shape[0] - 1, 0, mask.shape[1] - 1)  # (y0, y1, x0, x1)
    s /= f
    box = _box(b, s)
    cap = c.max_zoom if path.lower().endswith(".pdf") else 1.0
    if scan:  # the sheet is the page as scanned at its full width (at least the sheet's: never zoomed up), from the top; a page
        w = max(W, pw)  # longer than the sheet's aspect is cut at the bottom, a shorter one has paper below it
        win, cut = ((W - w) / 2, 0.0, w, w * ph / pw), 1.0
    else:  # digital-born: the content box with margins drawn around it, cut at the bottom if too tall
        win, cut = place_window(np.random.default_rng(_seed(f"{path}:{pi}")), box, pw / ph, c.margin_frac, pw / cap)
    kept = (*box[:3], min(box[3], win[1] + win[3] * cut - box[1]))  # the content on the sheet: what the checks measure
    fill, share, reason = (*fillpic, None) if fillpic else _page_check(img, mask, s, kept, category)
    if reason:
        return _reject(path, pi, language, reason, fill=round(fill, 3), picture_share=round(share, 3))
    angle = estimate_deskew_angle(gray) if scan else 0.0
    return dict(
        source_path=path,
        page_index=pi,
        language=language,
        category=category,
        kind="raster",
        rotate90=rot,
        deskew_deg=round(angle, 2) if needs_deskew(angle) else 0.0,
        used_h=round(H),
        used_w=round(W),
        window=[round(v, 1) for v in win],
        cut=round(cut, 4),
        margin=round(_margin(box, win), 4),
        fill=round(fill, 3),
        picture_share=round(share, 3),
    )


def is_scan(page):
    """A PDF page that is a scan: no text, or one image over (nearly) all of it (a scan with an OCR text layer)."""
    area = page.rect.width * page.rect.height
    return not page.get_text().strip() or any(
        fitz.Rect(i["bbox"]).get_area() >= 0.9 * area for i in page.get_image_info()
    )


def _margin(box, win):
    """Widest blank margin of the window around the content box, as a fraction of the window width."""
    (x0, y0, bw, bh), (x, y, w, h) = box, win
    return float(max(x0 - x, x + w - x0 - bw, y0 - y, y + h - y0 - bh, 0.0) / w)


def _box(b, s):
    """(x0, y0, w, h) in page px of a mask bbox (y0, y1, x0, x1) at scale s."""
    y0, y1, x0, x1 = (v / s for v in b)
    return x0, y0, x1 - x0 + 1 / s, y1 - y0 + 1 / s


def _page_check(img, mask, s, kept, category):
    """Fill and picture share of the content kept (x0, y0, w, h in page px; mask: content_mask of img at scale s page
    px), and the check it fails ("fill", "pictures") or None. Pictures are looked for only on content that fills."""
    c = _LAYOUT
    ink = cv2.integral(mask.astype(np.uint8)).astype(np.int64)
    fill = float(window_stats(ink, ink, s, kept, c.fill_grid)[0][0])
    if fill < c.min_fill:
        return fill, 0.0, "fill"
    pics = picture_area(img, mask.shape, c.pictures) if category != "sheet_music" else np.zeros_like(mask)  # staves
    share = float(window_stats(ink, cv2.integral(pics.astype(np.uint8)).astype(np.int64), s, kept, c.fill_grid)[1][0])
    return fill, share, "pictures" if share > c.max_image else None


def _body_pt(src, pi, box):
    """Body size of a restyled page on the sheet (its content box fitted, no margin)."""
    c = _LAYOUT
    pw, ph = c.page_px
    return (
        refont.body_size(refont.page_blocks(src, pi, True))
        * min(pw, ph * box.width / box.height)
        / box.width
        * c.sheet_mm[0]
        / 25.4
        * 72
        / pw
    )


def _job_pdf(args):
    """The pages of a PDF in random order (those of `skip` left out), until `cap` are accepted or the tries are used. A
    page of text set in the PDF is restyled at generation; any other (a scan, garbled text, many columns) is rasterized."""
    path, language, category, digital, cap, skip = args
    c = _LAYOUT
    try:
        doc = fitz.open(path)
    except fitz.FileDataError:
        return [_reject(path, 0, language, "unreadable")]
    latin = script(dict(language=language), c.scripts) in ("latin", "unknown")
    recs, n = [], 0
    with doc:
        src = refont.Source(doc)
        order = [pi for pi in np.random.default_rng(_seed(path)).permutation(doc.page_count).tolist() if pi not in skip]
        for pi in order[: c.tries_per_page * cap]:
            page = doc[pi]
            if _JPEG.get(path, set()) & {im[0] for im in page.get_images()}:
                recs.append(_reject(path, pi, language, "jpeg artifacts"))
                continue
            img, z = render(page)
            box = refont.content_box(page)
            body = (
                _body_pt(src, pi, box)
                if digital and category not in c.raster_only and refont.usable(src, pi, latin)
                else 0.0
            )
            reason = "raster"
            if body:  # a restyled page is checked on its content box (img px), as a raster page on the content it keeps
                mask, s = content_mask(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
                fill, _, reason = _page_check(img, mask, s, (box.x0 * z, box.y0 * z, box.width * z, box.height * z), category)
            if not reason:
                rec = dict(
                    source_path=path,
                    page_index=pi,
                    language=language,
                    category=category,
                    kind="refont",
                    fill=round(fill, 3),
                    body_pt=round(body, 1),
                )
            else:
                rec = _page_record(img, path, pi, language, category, is_scan(page), (page.rect.width * RASTER_ZOOM, page.rect.height * RASTER_ZOOM))
            recs.append(rec)
            n += rec["kind"] != "rejected"
            if n == cap:
                break
    return recs


def _job_image(args):
    path, language, category, *_ = args
    r = read_image(path)
    return [_reject(path, 0, language, "unreadable") if r is None else _page_record(r[0], path, 0, language, category, True, r[1])]


# ---------------------------------------------------------------------------
# target selection
# ---------------------------------------------------------------------------

BOOKS = "books"


def _water(total, sizes):
    """Equal shares of total between the keys of sizes, a key with less than its share giving the rest to the others."""
    out = {}
    for i, (k, size) in enumerate(sorted(sizes.items(), key=lambda kv: kv[1])):
        out[k] = min(size, total // (len(sizes) - i))
        total -= out[k]
    return out


def _pages(files):
    return sum(f["cap"] for f in files)


def _take(files, n):
    """Files popped from the list with the pages they give, n pages together."""
    taken = []
    while n > 0 and files:
        f = files.pop()
        taken.append(dict(f, cap=min(f["cap"], n)))
        n -= taken[-1]["cap"]
    return taken


def _allocate(tree, need):
    """The files of a round with their pages: each script group's need split equally between its languages, a language's
    between its topics, a topic's over its files."""
    batch = []
    for g, langs in tree.items():
        by_lang = {l: sum(_pages(fs) for fs in topics.values()) for l, topics in langs.items()}
        for l, n in _water(need[g], by_lang).items():
            for t, m in _water(n, {t: _pages(fs) for t, fs in langs[l].items()}).items():
                batch += _take(langs[l][t], m)
    return batch


def _rank(f):
    """Which files fill a target first: PDFs of text set in them (0), then the other PDFs (1), then images (2)."""
    return 0 if f["digital"] else 1 if f["path"].lower().endswith(".pdf") else 2


def _tree(files, c, quota, taken):
    """script group -> language -> topic -> files, the first to take last: by _rank, in random order within a rank. Each
    file has the pages it may give: pages_per_pdf, a book its doc_share of its group's quota (at most book_pages_max), an image one, less those
    earlier manifests took from it; and the pages earlier manifests tried (skip)."""
    tree = {g: defaultdict(lambda: defaultdict(list)) for g, _ in c.script_mix}
    for i in sorted(np.random.default_rng(0).permutation(len(files)), key=lambda i: -_rank(files[i])):
        f = files[i]
        g = script(f, c.scripts)
        tried, kept = taken.get(f["path"], (set(), 0))
        cap = (
            min(c.book_pages_max, max(c.pages_per_pdf, round(c.doc_share * quota[g])))
            if f["category"] == BOOKS
            else c.pages_per_pdf
        ) - kept
        cap = min(cap, f["pages"] - len(tried))
        if cap > 0:
            tree[g][f["language"]][f["topic"]].append(dict(f, cap=cap, skip=tried))
    return tree


def _run(row):
    """The records of a file; a file whose reading raises is one rejected record with the error."""
    fn = _job_pdf if row["path"].lower().endswith(".pdf") else _job_image
    try:
        return fn((row["path"], row["language"], row["category"], row["digital"], row["cap"], row["skip"]))
    except Exception as e:
        return [_reject(row["path"], 0, row["language"], "error", error=f"{type(e).__name__}: {e}")]


def _records(batch, workers, sink):
    """Records of the files of a batch, each file's handed to sink as soon as it is read. When a file kills its worker (a crash inside MuPDF), the files that were running
    (the pool hands them out in order, workers + 1 at a time: the first unfinished ones) are run one at a time (the one
    that crashes again is recorded as rejected, "crashed") and the rest go on in a new pool."""
    out, todo = {}, list(range(len(batch)))
    while todo:
        running = []
        with ProcessPoolExecutor(max_workers=workers, initializer=_init) as pool:
            futures = {k: pool.submit(_run, batch[k]) for k in todo}
            try:
                for k, f in futures.items():
                    out[k] = f.result()
                    sink(out[k])
            except BrokenProcessPool:
                running = [k for k in todo if k not in out][: workers + 1]
        for k in running:
            try:
                with ProcessPoolExecutor(max_workers=1, initializer=_init) as one:
                    out[k] = one.submit(_run, batch[k]).result()
            except BrokenProcessPool:
                out[k] = [_reject(batch[k]["path"], 0, batch[k]["language"], "crashed")]
            sink(out[k])
        todo = [k for k in todo if k not in out]
    return [r for k in range(len(batch)) for r in out[k]]


def main(out_path, workers, pages=None, exclude=(), files=None):
    """Pages by the targets: each script group gets its share of `pages`, split equally between its languages and each
    language between its topics (a language or topic short of files leaves its share to the others). The listing gives
    the files; a round after another takes pages_per_pdf of each until the quotas are met. A page is taken once,
    restyled or not, also across the manifests of `exclude` (their pages and rejected pages are not tried again).
    Every file's records go to <out>.partial.jsonl as soon as it is read; a run that finds that file goes on from it (the
    files and pages it tried are not tried again)."""
    c = _LAYOUT
    quota = {g: round((pages or c.manifest_pages) * w) for g, w in c.script_mix}
    taken = defaultdict(lambda: [set(), 0])

    def mark(r, kept):
        taken[r["source_path"]][0].add(r["page_index"])
        taken[r["source_path"]][1] += FILE_DONE if r.get("reason") in WHOLE_FILE else kept

    for m in exclude:
        for p, kept in ((Path(m), 1), (Path(m).with_suffix(".rejected.jsonl"), 0)):
            with open(p, encoding="utf-8") as f:
                for r in map(json.loads, f):
                    mark(r, kept)
    got, recs, rejected, t0 = Counter(), [], [], time.time()

    def add(r):
        (rejected if r["kind"] == "rejected" else recs).append(r)
        got[script(r, c.scripts)] += r["kind"] != "rejected"

    partial = Path(out_path).with_suffix(".partial.jsonl")
    if partial.exists():
        with open(partial, encoding="utf-8") as f:
            for r in map(json.loads, f):
                add(r)
                mark(r, r["kind"] != "rejected")
        print(f"resumed: {len(recs)} entries, {len(rejected)} rejected from {partial}", flush=True)
    with open(files or Paths().files, encoding="utf-8") as f:
        tree = _tree([json.loads(line) for line in f], c, quota, taken)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(partial, "a", encoding="utf-8") as part:

        def sink(rs):
            part.writelines(json.dumps(r) + "\n" for r in rs)
            part.flush()
            for r in rs:
                add(r)

        while batch := _allocate(tree, {g: max(q - got[g], 0) for g, q in quota.items()}):
            _records(batch, workers, sink)
            print(f"entries={len(recs)} elapsed={time.time() - t0:.0f}s", flush=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    with open(Path(out_path).with_suffix(".rejected.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rejected)
    print(f"TOTAL {len(recs)} entries, {len(rejected)} rejected, wall={time.time() - t0:.0f}s", flush=True)
    print("per script group:", dict(got), "quota:", quota, flush=True)
    partial.unlink()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--pages", type=int, default=None, help="pages to collect (default: the config's manifest_pages)")
    ap.add_argument("--exclude", nargs="*", default=(), help="earlier manifests whose pages are not taken again")
    args = ap.parse_args()
    main(args.out, args.workers, args.pages, args.exclude)
