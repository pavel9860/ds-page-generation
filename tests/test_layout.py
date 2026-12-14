import cv2
import numpy as np

from dspages.layout.content import content_mask, place_window, window_stats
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
    mask = np.ones((400, 300), bool)
    return place_window(
        np.random.default_rng(seed), box, aspect, M, min_w, mask, 1.0, np.zeros_like(mask), 0.5, 10, 0.6
    )


def test_window_keeps_margins_within_limit():
    for seed in range(20):
        (x, y, w, h), _, _, _ = _place((50, 60, 200, 290), 0.707, 0.1, 0.0, seed)
        assert abs(w / h - 0.707) < 1e-9
        assert x <= 50 and y <= 60 and x + w >= 250 and y + h >= 350
        assert max(50 - x, x + w - 250, 60 - y, y + h - 350) <= 0.1 * max(w, h) + 1e-9


def test_window_crops_only_the_long_axis_and_respects_min_width():
    (x, y, w, h), _, _, _ = _place((50, 10, 200, 380), 1.0, 0.0, 0.0)
    assert w == h == 200 and x == 50 and 10 <= y and y + h <= 390
    (x, y, w, h), _, _, _ = _place((50, 60, 100, 100), 1.0, 0.1, 150.0)
    assert w == 150


def test_content_mask_finds_text_and_images():
    page = np.full((800, 600), 255, np.uint8)
    cv2.putText(page, "Text line", (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3)
    cv2.rectangle(page, (100, 400), (500, 700), 90, -1)
    cv2.circle(page, (300, 550), 80, 20, 6)
    mask, s = content_mask(page)
    assert mask[int(200 * s) - 5 : int(200 * s) + 2].any()
    assert mask[int(550 * s)].any()
    assert not mask[: int(120 * s)].any()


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


def test_picture_share_limit():
    mask = np.ones((400, 100), bool)
    pictures = np.zeros_like(mask)
    pictures[:200] = True
    _, _, share, ok = place_window(
        np.random.default_rng(0), (0, 0, 100, 400), 1.0, 0.0, 0.0, mask, 1.0, pictures, 0.5, 10, 0.3
    )
    assert share <= 0.3 and ok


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


def test_rotate180_turns_the_finished_layout_half_a_circle(full_small, manifest, fonts):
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
