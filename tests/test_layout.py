import cv2
import numpy as np

from dspages.layout.content import bbox, content_mask, place_window, window_stats
from dspages.layout.generate import draw_layout, make_layout


def test_window_stats_counts_padding_as_empty():
    mask = np.zeros((100, 100), bool)
    mask[:, :50] = True
    pics = np.zeros_like(mask)
    pics[:50, :50] = True
    ii = cv2.integral(mask.astype(np.uint8)).astype(np.int64)
    pi = cv2.integral(pics.astype(np.uint8)).astype(np.int64)
    fill, share = window_stats(ii, pi, 1.0, [(0, 0, 100, 100), (-100, 0, 200, 100)], 10)
    assert list(fill) == [0.5, 0.3] and np.allclose(share, [0.25, 0.125])


def _place(box, aspect, M, min_w, seed=0):
    """Window, cut and the content kept on the sheet (as prep.manifest measures it)."""
    (x, y, w, h), cut = place_window(np.random.default_rng(seed), box, aspect, M, min_w)
    return (x, y, w, h), cut, (*box[:3], min(box[3], y + h * cut - box[1]))


def _stats(mask, pics, kept):
    ii = lambda m: cv2.integral(m.astype(np.uint8)).astype(np.int64)
    fill, share = window_stats(ii(mask), ii(pics), 1.0, kept, 10)
    return float(fill[0]), float(share[0])


def test_window_margins_drawn_on_every_side():
    """Each margin drawn in [min, max] of the window (left / right of its width, top of its height), per draw."""
    box, got = (50, 60, 200, 200), []  # short content: nothing cut, the bottom margin the rest
    for seed in range(30):
        (x, y, w, h), cut, _ = _place(box, 0.707, (0.05, 0.1), 0.0, seed)
        assert abs(w / h - 0.707) < 1e-9 and cut == 1.0
        sides = np.array([50 - x, x + w - 250]) / w
        assert (sides >= 0.05 - 1e-9).all() and (sides <= 0.1 + 1e-9).all()
        assert 0.05 - 1e-9 <= (60 - y) / h <= 0.1 + 1e-9 and (y + h - 260) / h >= 0.05
        got.append(sides.sum())
    assert np.ptp(got) > 0.03


def test_tall_content_cut_with_margin():
    """Content taller than the window leaves: cut at the bottom, the sheet blank from `cut` (the bottom margin kept)."""
    for seed in range(10):
        (x, y, w, h), cut, _ = _place((50, 10, 200, 380), 1.0, (0.05, 0.1), 0.0, seed)
        assert 0.9 - 1e-9 <= cut <= 0.95 + 1e-9 and (10 - y) / h >= 0.05 - 1e-9
    (x, y, w, h), *_ = _place((50, 60, 100, 100), 1.0, (0.0, 0.1), 150.0)
    assert w == 150


def test_margins_never_reject_a_page():
    """Fill and picture share are measured on the content kept: the margins drawn do not change them."""
    mask = np.zeros((400, 300), bool)
    mask[60:260, 50:250] = True  # short content: never cut
    pics = np.zeros_like(mask)
    pics[60:120, 50:250] = True
    got = {_stats(mask, pics, _place((50, 60, 200, 200), 0.707, m, 0.0)[2]) for m in ((0.0, 0.0), (0.05, 0.1), (0.1, 0.1))}
    assert len(got) == 1 and got.pop()[0] == 1.0


def test_content_mask_finds_text_and_images():
    page = np.full((800, 600), 255, np.uint8)
    cv2.putText(page, "Text line", (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3)
    cv2.rectangle(page, (100, 400), (500, 700), 90, -1)
    cv2.circle(page, (300, 550), 80, 20, 6)
    mask, s = content_mask(page)
    assert mask[int(200 * s) - 5 : int(200 * s) + 2].any()
    assert mask[int(550 * s)].any()
    assert not mask[: int(120 * s)].any()


def test_content_mask_drops_edge_streaks_keeps_bleed():
    """A scan's edge shadow and a thin border line along the page edge are not content; a picture to the edge is."""
    page = np.full((800, 600), 255, np.uint8)
    cv2.putText(page, "Text line", (150, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3)
    page[:, :25] = np.linspace(80, 255, 25, dtype=np.uint8)  # edge shadow
    page[-3:] = 0  # border line
    mask, s = content_mask(page)
    y0, y1, x0, x1 = bbox(mask)
    assert x0 > 100 * s and y1 < 700 * s
    page[600:, 300:] = np.random.default_rng(0).integers(0, 255, (200, 300))  # full-bleed (textured) picture in the corner
    y0, y1, x0, x1 = bbox(content_mask(page)[0])
    assert y1 == mask.shape[0] - 1 and x1 == mask.shape[1] - 1


def test_layouts_filled_visible_realistic(full_small, manifest, fonts):
    rng = np.random.default_rng(0)
    pw, ph = full_small.layout.page_px
    kinds = set()
    for k, idx in enumerate(rng.choice(len(manifest), 4, replace=False)):
        L = make_layout(np.random.default_rng(k), manifest[idx], full_small, fonts)
        (page, gray, _), m = draw_layout(L["desc"], 1.0, full_small), L["meta"]
        kinds.add(m["kind"])
        assert page.shape == (ph, pw) and gray.shape == (ph, pw)
        mx, my = round(m["margin"] * pw), round(m["margin"] * ph)
        if mx and m["kind"] == "refont":
            assert gray[:, :mx].min() == 255 and gray[:, -mx:].min() == 255
        inner = gray[my : ph - my, mx : pw - mx]
        mask, _ = content_mask(inner)
        cells = [c for row in np.array_split(mask, 4) for c in np.array_split(row, 4, axis=1)]
        assert np.mean([c.any() for c in cells]) >= 0.75
        ink, paper_ = gray < 100, gray > 200
        if ink.any():
            lum = page.astype(float)
            assert lum[paper_].mean() - lum[ink].mean() > 60
        assert 150 < page[paper_].mean() < 250
        assert m.get("upscale", 1.0) <= 1.0 + 1e-6 or not m["source"].lower().endswith(".pdf")
        c = full_small.layout
        assert m["fill"] >= c.min_fill and (m["kind"] != "raster" or m["image_share"] <= c.max_image + 1e-6)
    assert kinds


def test_picture_share_of_the_content_kept():
    """Picture share counts only the content kept above the cut."""
    mask = np.ones((400, 100), bool)
    pics = np.zeros_like(mask)
    pics[:40] = True
    _, _, kept = _place((0, 0, 100, 400), 1.0, (0.0, 0.0), 0.0)  # the top 100 rows kept: 40 % pictures
    assert abs(_stats(mask, pics, kept)[1] - 0.4) < 0.05


def test_ruled_form_is_not_a_picture(full_small):
    from pathlib import Path

    import pytest

    from dspages.layout.pictures import picture_area

    if not Path(full_small.layout.pictures.model).expanduser().exists():
        pytest.skip("picture model not installed")
    page = np.full((1200, 850), 255, np.uint8)
    for y in range(100, 1100, 40):
        cv2.rectangle(page, (60, y), (790, y + 40), 0, 2)
        cv2.putText(page, "Name / Date / Signature", (80, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2)
    assert (
        picture_area(np.repeat(page[..., None], 3, -1), (600, 425), full_small.layout.pictures).mean()
        <= full_small.layout.max_image
    )


def test_rotate180_turns_layout_half_circle(full_small, manifest, fonts):
    from dataclasses import replace

    entry = manifest[0]
    turned = replace(full_small, layout=replace(full_small.layout, rotate180_prob=1.0))
    plain = replace(full_small, layout=replace(full_small.layout, rotate180_prob=0.0))
    a = make_layout(np.random.default_rng(3), entry, plain, fonts)
    b = make_layout(np.random.default_rng(3), entry, turned, fonts)
    assert not a["meta"]["rotate180"] and b["meta"]["rotate180"]
    (pa, ga, _), (pb, gb, _) = (draw_layout(L["desc"], 1.0, full_small) for L in (a, b))
    assert (gb == ga[::-1, ::-1]).all() and (pb == pa[::-1, ::-1]).all()


def test_paper_grain_is_correlated_and_scale_free():
    """Paper grain: sd grain_amp, smoothed to grain_px of the photo (kp sheet px per photo px): the same structure in the
    photo whatever the drawing scale, not white pixel noise the photo's sampling averages away."""
    import cv2

    from dspages.layout.paper import paper_texture

    p = dict(fiber_amp=(0.0, 0.0), fiber_mm=(1.0, 1.0), fiber_stretch=(1.0, 1.0), cloud_amp=(0.0, 0.0), cloud_mm=(10.0, 10.0),
             fleck_prob=0.0, fleck_amp=(0.0, 0.0), grain_amp=(0.02, 0.02), grain_px=(1.0, 1.0))
    sd = []
    for kp in (1.0, 2.0):
        t = paper_texture(np.random.default_rng(0), int(400 * kp), int(400 * kp), 5.0 * kp, p, 1.0, kp)
        t = cv2.resize(t, (400, 400), interpolation=cv2.INTER_AREA)  # as the photo sees it
        assert abs(t.std() - 0.02) < 0.004, t.std()
        sd.append((t - cv2.GaussianBlur(t, (0, 0), 0.5)).std() / t.std())  # share above 0.5 px: small for smooth grain
    assert max(sd) < 0.45 and abs(sd[0] - sd[1]) < 0.1, sd


def test_fill_is_that_of_the_content_kept():
    """Fill counts only the kept part (ink below the cut neither helps nor hurts); blank bands inside it lower it."""
    mask = np.zeros((800, 200), bool)
    mask[0:200] = True  # kept: top half inked, bottom half blank
    mask[400:800] = True  # below the window: never counted
    (x, y, w, h), cut, kept = _place((0, 0, 200, 800), 0.5, (0.0, 0.0), 0.0)
    assert h == 400 and kept[3] == 400 and abs(_stats(mask, mask, kept)[0] - 0.5) < 0.05


def test_is_scan():
    """A PDF page is a scan without text or with one image over (nearly) all of it, an OCR text layer or not."""
    import pymupdf

    from dspages.prep.manifest import is_scan

    png = cv2.imencode(".png", np.full((40, 30), 128, np.uint8))[1].tobytes()
    doc = pymupdf.open()
    text = doc.new_page(width=300, height=400)
    text.insert_text((50, 50), "typed text")
    ocr = doc.new_page(width=300, height=400)
    ocr.insert_image(ocr.rect, stream=png)
    ocr.insert_text((50, 50), "ocr layer")
    figure = doc.new_page(width=300, height=400)
    figure.insert_image(pymupdf.Rect(50, 50, 250, 200), stream=png)
    figure.insert_text((50, 300), "caption")
    assert [is_scan(p) for p in doc] == [False, True, False]
    assert is_scan(doc.new_page())  # no text


def test_landscape_page_turned_onto_portrait_sheet():
    """A landscape page is turned a quarter onto the portrait sheet, once (no turn back); a portrait one stays."""
    from dspages.prep.manifest import _page_record

    def page(w, h):
        img = np.full((h, w, 3), 255, np.uint8)
        for y in range(40, h - 40, 24):
            cv2.putText(img, "text line " * 6, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        return img

    for (w, h), scan, turned in (((560, 400), False, True), ((560, 400), True, True), ((400, 560), True, False), ((400, 500), True, False)):
        r = _page_record(page(w, h), "x.png", 0, "en", "sheet_music", scan, (4 * w, 4 * h))  # 4 page px per img px
        assert r["kind"] == "raster" and (r["rotate90"] != 0) == turned
        x, y, ww, wh = r["window"]
        assert ww < wh and r["used_w"] < r["used_h"]  # upright on the portrait sheet either way
        assert {r["used_w"], r["used_h"]} == {4 * w, 4 * h}  # the page's own size, not rebuilt from the reduced render
        if scan:  # a scan's sheet is its page at full width from the top, never zoomed up: paper below a short page
            assert y == 0 and ww == max(r["used_w"], 1024) and abs(x + ww / 2 - r["used_w"] / 2) < 0.5 and wh == ww * 1440 / 1024


def test_page_size_is_the_files_not_the_reduced_render():
    """A 1024 x 1447 scan checked on a 566-px-wide render: its size is the file's (no rounding loss)."""
    from dspages.prep.manifest import _page_record

    img = np.full((800, 566, 3), 255, np.uint8)
    img[100:700:20, 50:500] = 0
    r = _page_record(img, "x.jpg", 0, "en", "text", True, (1024, 1447))
    assert r["kind"] == "raster" and (r["used_w"], r["used_h"]) == (1024, 1447)


def test_wide_blur_on_a_smaller_page_matches_the_full_blur():
    """paper._soft: blurs of sigma >= 8 px made on the page scaled down stay within 1% of the field's range of the full
    GaussianBlur; narrow ones are the GaussianBlur itself."""
    from dspages.layout.paper import _soft

    rng = np.random.default_rng(0)
    img = (rng.random((300, 200)) < 0.05).astype(np.float32)  # sparse ink dots and a stain-like blob
    cv2.circle(img, (90, 140), 60, 1.0, -1)
    for s in (1.0, 5.5, 8.0, 12.0, 25.0):
        ref = cv2.GaussianBlur(img, (0, 0), s)
        err = np.abs(_soft(img, s) - ref)[int(3 * s) : -int(3 * s), int(3 * s) : -int(3 * s)].max()
        assert err <= (0 if s < 8 else 0.01 * np.ptp(ref)), (s, err)


def test_paper_level_is_numpys_95th_percentile():
    """layout.generate._paper (histogram) = int(np.percentile(page, 95)) exactly."""
    from dspages.layout.generate import _paper

    rng = np.random.default_rng(0)
    for k in range(2000):
        n = int(rng.integers(1, 3000))
        a = np.clip(rng.normal(rng.uniform(0, 255), rng.uniform(0, 40), n), 0, 255).astype(np.uint8)
        assert _paper(a) == int(np.percentile(a, 95)), (k, n)
