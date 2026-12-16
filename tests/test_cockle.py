import numpy as np

from dspages.creases import cockle

STEP = (210 / 255, 297 / 359)


def _flat():
    y, x = np.mgrid[0:360, 0:256].astype(float)
    return np.dstack([x * STEP[0], y * STEP[1], np.zeros_like(x)])


def _ratio(G, ts, seeds, scale=1.0):
    return np.array(
        [
            cockle.bands(cockle.apply(G, np.random.default_rng(s), t, scale)[..., 2]).std((1, 2)) / t["rms"]
            for t in ts
            for s in seeds
        ]
    )


def test_flat_page_reaches_every_band():
    r = _ratio(_flat(), cockle.targets()[:8], range(3))
    m = np.sqrt((r**2).mean(0))
    assert np.all(np.abs(m[:3] - 1) < 0.1) and 0.4 < m[3] < 1.1, m  # 8..16 nodes: partly the page's bend, not reached
    assert np.all(np.abs(r[:, :3] - 1) < 0.2)  # fine bands: many cycles per page, little scatter


def test_present_energy_is_kept_not_doubled():
    t = cockle.targets()[0]
    once = cockle.apply(_flat(), np.random.default_rng(1), t)
    r = cockle.bands(cockle.apply(once, np.random.default_rng(2), t)[..., 2]).std((1, 2)) / t["rms"]
    assert np.all(r < 1.25), r


def test_scale_and_xy_shift():
    G = _flat()
    r = _ratio(G, cockle.targets()[3:4], range(4), scale=0.5)
    assert np.all(np.abs(np.sqrt((r[:, :3] ** 2).mean(0)) - 0.5) < 0.07), np.sqrt((r**2).mean(0))
    C = cockle.apply(G, np.random.default_rng(0), cockle.targets()[3])
    assert np.allclose(C[..., :2], G[..., :2]) and C[..., 2].min() == 0


def test_only_local_shape():
    """No page-scale waves (the real pages' own bend), no offset of the sheet, no amplification of the wet part."""
    import cv2

    t = cockle.targets()[0]
    h = cockle.field((360, 256), np.random.default_rng(0), t)
    coarse = cv2.GaussianBlur(h, (0, 0), 32, borderType=cv2.BORDER_REPLICATE)
    assert coarse.std() < 0.35 * h.std() and abs(h.mean()) < 1e-9
    w = cockle.local(h, np.random.default_rng(1), 0.3, 200, 0.3)
    assert np.all(np.abs(w) <= np.abs(h) + 1e-12)


def test_water_normal_one_side(monkeypatch):
    """A sheet whose normal tilts past vertical (a steep fold) is displaced to one side, not flipped node by node."""
    from dspages.config import GeometryCfg
    from dspages.geometry.surface import _water

    monkeypatch.setattr(cockle, "field", lambda shape, *a: np.ones(shape))  # unit push along the normal
    monkeypatch.setattr(cockle, "local", lambda h, *a: h)
    g = GeometryCfg()
    v, u = np.meshgrid(np.linspace(0, 0.297, 360), np.linspace(0, 0.21, 256), indexing="ij")
    a = np.linspace(0, 1.2 * np.pi, 256)[None]  # across: flat, then over the top (normal z < 0 at the end)
    S = np.dstack([0.21 / (1.2 * np.pi) * np.sin(a) + 0 * v, v, 0.21 / (1.2 * np.pi) * (1 - np.cos(a)) + 0 * v])
    W = _water(np.random.default_rng(0), S, g, 1.0)
    d = W - S
    assert np.isfinite(W).all()
    assert np.linalg.norm(np.diff(d, axis=1), axis=-1).max() < 1e-4  # 1 mm push, no 2 mm jump where n_z changes sign


def test_elongation_along_height():
    t = dict(rms=np.full(len(cockle.BANDS), 0.5), lx=np.full(len(cockle.BANDS), 1.0), ly=np.full(len(cockle.BANDS), 2.0))
    m = cockle.measure(cockle.field((360, 256), np.random.default_rng(3), t), STEP)
    iso = cockle.measure(np.random.default_rng(0).standard_normal((360, 256)), STEP)
    assert m["ly"][3] / m["lx"][3] > 1.3 * iso["ly"][3] / iso["lx"][3]


def test_surface_with_water(full_small):
    """Added energy: Z at the band tables' pitch reaches the drawn page's bands (the wet sheet within max_strain, not dried)."""
    import cv2

    from dspages.geometry.surface import make_surface

    cond = dict(
        combo=("book", 0, False, False), two=False, along_long=False, bend_dir=0.0, gsm=80.0, shallow=False, deep=""
    )
    from dataclasses import replace

    g, p = replace(full_small.geometry, mesh=(256, 360)), full_small.paper  # the page mesh: the coarse test mesh cannot lay cockling flat
    dry = make_surface(np.random.default_rng(0), g, p, cond)
    wet = make_surface(np.random.default_rng(0), g, p, dict(cond, water=1.0))
    assert wet["box_strain"] <= g.max_strain
    b0, b1 = (cockle.bands(cv2.resize(s["Z"].astype(float), (256, 360))).std((1, 2)) for s in (dry, wet))
    assert np.all(b1[2:] > b0[2:]), (b0, b1)
    assert np.isfinite(wet["Z"]).all() and wet["Z"].min() >= 0
