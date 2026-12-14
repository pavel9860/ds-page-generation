import numpy as np

from dspages.prep.realmaps import MESH, SHEET, draw_aug, sample, step_error


def _page():
    """A sheet bent along its rows (z = 20 sin), equal steps, (360, 256, 3) mm."""
    u = np.linspace(0, 1, MESH[0])
    s = np.linspace(0, SHEET[0], 4000)
    z = 20 * np.sin(np.pi * s / SHEET[0])
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(s), np.diff(z)))]
    t = u * arc[-1]
    x, zz = np.interp(t, arc, s), np.interp(t, arc, z)
    y = np.linspace(SHEET[1], 0, MESH[1])
    return np.stack(np.broadcast_arrays(x[None] * SHEET[0] / arc[-1], y[:, None], zz[None]), -1)


def test_variants_keep_the_sheet():
    G = _page()
    rng = np.random.default_rng(0)
    for mode in ("full", "rot", "slide", "zoom"):
        for _ in range(3):
            g, eye = sample(G, draw_aug(rng, mode, *G.shape[:2]), [105.0, 150.0, 400.0])
            g = np.moveaxis(g, 0, -1)
            assert np.isfinite(eye).all() and eye[2] > g[..., 2].max()  # the camera stays above the page
            assert g.shape == (MESH[1], MESH[0], 3) and np.isfinite(g).all()
            assert step_error(g)[1] < 0.01
            assert abs(g[..., 2].min()) < 1e-3 and g[..., 2].max() > 1.0
            du, dv = np.gradient(g, axis=1), np.gradient(g, axis=0)
            assert (np.cross(du, -dv)[..., 2] > 0).mean() > 0.99  # face up, right-handed
            assert g[0, :, 1].mean() > g[-1, :, 1].mean()  # row 0 at the top


def _csv(path, H, W, hole=None):
    """a tilted flat page of H x W crossings as build_maps.py writes it (X, Y, Z in pitch units), a hole of filled cells"""
    r, c = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    rows = ["x,y,conf,X,Y,Z,row,col,kept,filled"]
    for i, j in zip(r.ravel(), c.ravel()):
        f = hole is not None and hole[0] <= i < hole[1] and hole[2] <= j < hole[3]
        rows.append(f"0,0,{0.5 if f else 1.0},{j - W / 2:.4f},{(i - H / 2) * 0.98:.4f},{140 + (i - H / 2) * 0.2:.4f},{i},{j},{int(not f)},{int(f)}")
    path.write_text("\n".join(rows))


def test_prepare_takes_a_cut_window_as_the_whole_sheet(tmp_path):
    from dspages.prep.realmaps import PITCH, prepare

    (tmp_path / "csv").mkdir()
    _csv(tmp_path / "csv" / "a.csv", 144, 100)
    _csv(tmp_path / "csv" / "b.csv", 101, 70, hole=(20, 24, 30, 35))  # a window cut at scale 0.7, with a filled hole
    for stem in "ab":
        r, G = prepare((str(tmp_path), ".", stem, PITCH))
        assert G.shape == (MESH[1], MESH[0], 3) and np.isfinite(G).all() and step_error(G)[1] < 0.02
    assert r["missing"] == 0.0  # the filled cells with a Z count as nodes
