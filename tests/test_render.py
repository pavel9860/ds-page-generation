from dataclasses import replace

import numpy as np
import pytest
from conftest import fake_manifest

from dspages.conditions import plan
from dspages.geometry.surface import make_surface
from dspages.layout.generate import draw_layout, make_layout
from dspages.render.generate import make_sample
from dspages.render.raster import grid_faces, rasterize


def test_raster_plane_is_linear():
    nu, nv = 5, 4
    uu, vv = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
    pix = np.stack([10 + 80 * uu.ravel(), 20 + 60 * vv.ravel()], -1)
    uv, a, z = rasterize(
        pix,
        np.full(nu * nv, 100.0),
        np.stack([uu.ravel(), vv.ravel(), np.ones(nu * nv)], -1),
        grid_faces(nv, nu),
        (100, 100),
    )
    ys, xs = np.mgrid[0:100, 0:100] + 0.5
    inside = np.isfinite(uv[..., 0])
    assert inside[25:75, 15:85].all() and not inside[:15].any()
    assert np.allclose(uv[..., 0][inside], ((xs - 10) / 80)[inside], atol=1e-5)
    assert np.allclose(uv[..., 1][inside], ((ys - 20) / 60)[inside], atol=1e-5)


def _samples(P, n):
    P = replace(P, layout=replace(P.layout, grid_prob=1.0))
    man = fake_manifest()
    for k, spec in enumerate(plan(P, n, 1, man)):
        cond = {key: spec[key] for key in ("combo", "two", "along_long", "bend_dir", "gsm", "shallow", "deep")}
        surf = make_surface(np.random.default_rng(k), P.geometry, P.paper, cond)
        desc = make_layout(np.random.default_rng(k), man[spec["entry"]], P, None)["desc"]
        yield draw_layout(desc, 1.0, P)[0], surf, make_sample(np.random.default_rng(k), desc, surf, P)


@pytest.mark.parametrize("name", ["demo", "full"])
def test_samples_in_frame_readable_consistent(name, demo, full_small):
    P = demo if name == "demo" else full_small
    P = replace(P, geometry=replace(P.geometry, mesh=(64, 90), n_slices=3))
    for page, surf, o in _samples(P, 6):
        mask, g2 = o["mask"], o["grid2d"]
        h, w = mask.shape
        view = o["meta"]["view"]
        assert mask.any()
        if not view["cut"]:
            assert not (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        assert np.isfinite(g2).all() and np.abs(g2).max() < 1 + 2 / (min(h, w) - 1)
        g2 = np.clip(g2, -1, 1)
        x, y = np.rint((g2 + 1) * 0.5 * np.array([w - 1, h - 1])[:, None, None]).astype(int)
        assert mask[y[1:-1, 1:-1], x[1:-1, 1:-1]].mean() > 0.99
        assert view["max_incidence_deg"] <= P.render.camera.incidence_deg + 1e-6
        assert o["grid3d"].shape == (3,) + g2.shape[1:] == (3,) + surf["X"].shape
        assert o["flat"].shape == o["warped"].shape
        if name == "demo":
            assert abs(o["warped"][mask].mean() - page.mean()) < 20


def test_page_in_photo_sharp_and_unaliased():
    """1:1 view: the page itself, no blur. Steep view (3 page px per photo px across): fine lines along the shrink
    averaged (no aliasing), lines across it kept at full contrast (no blur along the page)."""
    from dspages.render.generate import _page_in_photo

    y, x = np.mgrid[0:200, 0:600].astype(np.float32)
    mask = np.ones(y.shape, bool)
    page = (x.astype(int) % 2).astype(np.float32) * ((y.astype(int) // 2) % 2)  # 1 px stripes in x, 2 px in y
    assert np.allclose(_page_in_photo(page, x, y, mask)[2:-2, 2:-2], page[2:-2, 2:-2])
    xs, ys = x[:, :200] * 3, y[:, :200]
    out = _page_in_photo(page, xs, ys, mask[:, :200])[2:-2, 2:-2]
    rows = (y[2:-2, 2:198].astype(int) // 2) % 2
    assert np.abs(out[rows == 0]).max() < 1e-6  # dark rows stay dark: not blurred along y
    assert np.abs(out[rows == 1] - 0.5).max() < 0.2  # 1 px stripes, 3 a pixel: a box mean (1/3, 2/3), not 0 / 1


def test_footprint_is_the_jacobians_long_axis():
    """_footprint (one numba pass) = the long axis of J J^T from np.gradient of the page coordinates, 0 off the mask."""
    from dspages.render.generate import _footprint

    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:40, 0:50].astype(np.float32)
    mx, my = (2.5 * x + 0.3 * y + rng.normal(0, 0.2, x.shape)).astype(np.float32), (0.4 * x + 1.2 * y).astype(np.float32)
    inner = np.ones(x.shape, bool)
    inner[:3] = False
    ex, ey, top = _footprint(mx, my, inner)
    (b, a), (d, c) = np.gradient(mx), np.gradient(my)
    m11, m12, m22 = a * a + b * b, a * c + b * d, c * c + d * d
    lam = 0.5 * (m11 + m22 + np.sqrt((m11 - m22) ** 2 + 4 * m12 * m12))
    u, v = np.where(m11 >= m22, lam - m22, m12), np.where(m11 >= m22, m12, lam - m11)
    k = np.where(inner, np.sqrt(lam / np.maximum(u * u + v * v, 1e-12)), 0)
    assert np.allclose(ex, u * k, atol=1e-4) and np.allclose(ey, v * k, atol=1e-4)
    assert np.isclose(top, lam[inner].max(), rtol=1e-5)


def test_bounds_are_numpys_min_max():
    from dspages.render.camera import bounds

    P = np.random.default_rng(0).normal(size=(30, 20, 3))
    lo, hi = bounds(P)
    assert np.array_equal(lo, P.min((0, 1))) and np.array_equal(hi, P.max((0, 1)))
