import numpy as np

from dspages.prep.realmaps import MESH, SHEET, draw_aug, frame, sample, step_error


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


def test_margin_past_a_noisy_lattice_edge_keeps_equal_steps(tmp_path):
    """The margin put past the lattice (extend) follows the edge's direction over TANGENT steps, and the mesh laid on it keeps
    exact steps (p99 within 0.1 %) even with detection noise on the last nodes of a curled page."""
    from dspages.prep.realmaps import PITCH, prepare

    H, W = 144, 100
    rng = np.random.default_rng(0)
    r, c = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    a = (c - W / 2) / W * 1.2  # curled across: an arc of 1.2 rad
    X, Z = W / 1.2 * np.sin(a), 140 + W / 1.2 * (1 - np.cos(a))
    Y = (r - H / 2).astype(float)
    edge = (r < 2) | (r >= H - 2) | (c < 2) | (c >= W - 2)
    X, Y, Z = (v + edge * rng.normal(0, 0.15, v.shape) for v in (X, Y, Z))  # the last two nodes: 0.3 px of noise
    rows = ["x,y,conf,X,Y,Z,row,col,kept,filled"] + [f"0,0,1,{X[i, j]:.4f},{Y[i, j]:.4f},{Z[i, j]:.4f},{i},{j},1,0" for i, j in zip(r.ravel(), c.ravel())]
    (tmp_path / "csv").mkdir()
    (tmp_path / "csv" / "a.csv").write_text("\n".join(rows))
    _, G = prepare((str(tmp_path), ".", "a", PITCH))
    assert step_error(G)[1] < 1e-3, step_error(G)  # exact steps but where 15 % jitter folds the edge (real maps: all exact)


def test_even_steps_and_straight_past_the_ends():
    """even: steps of d along every curve, past the ends straight on along the end segment; a repeated node is harmless."""
    from dspages.prep.realmaps import even

    a = np.sort(np.random.default_rng(0).uniform(0, np.pi, (3, 40)), 1)
    a[:, 0], a[:, -1] = 0.0, np.pi
    a[1, 5] = a[1, 4]  # a repeated node
    Q = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], -1) * 50.0
    L = np.linalg.norm(np.diff(Q, axis=1), axis=-1).sum(1)
    E = even(Q, 1.1 * L[0] / 39, 1)  # longer steps: the ends are passed
    assert np.allclose(np.linalg.norm(np.diff(E[0, 2:-2], axis=0), axis=-1), 1.1 * L[0] / 39, rtol=1e-2)
    d0, d1 = E[0, 1] - E[0, 0], Q[0, 1] - Q[0, 0]  # before the first node: along the first segment
    assert abs(np.dot(d0, d1) / np.linalg.norm(d0) / np.linalg.norm(d1)) > 0.999
    assert np.allclose(even(Q.transpose(1, 0, 2), 1.0, 0), even(Q, 1.0, 1).transpose(1, 0, 2))


def _cylinder(H=170, W=125, R=60.0, stretch=0.0):
    """a lattice bent round a cylinder of radius R [mm] (developable: lies flat without stretch), rows PITCH apart; stretch:
    the columns past the middle moved on by that share of the width (a band of stretched steps, as a bad 3D solve leaves)."""
    from dspages.prep.realmaps import PITCH

    r, c = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    a = ((c - (W - 1) / 2) * PITCH + stretch * W * PITCH * (c > (W - 1) / 2 + 5)) / R
    return np.stack([R * np.sin(a), (r - (H - 1) / 2) * PITCH, R * (1 - np.cos(a))], -1)


def test_net_lays_equal_steps_on_the_shape():
    """net: every row and column step exactly the mesh step, every node on the surface, the sheet's width as arc along the bend;
    a stretched band of the input is not passed on (the steps stay exact, the mesh covers less of it)."""
    from dspages.prep.realmaps import STEP, net

    for stretch in (0.0, 0.04):
        P = _cylinder(stretch=stretch)
        G = net(P, ((P.shape[0] - 1) / 2, (P.shape[1] - 1) / 2), (0.0, 1.0), STEP)
        assert G.shape == (MESH[1], MESH[0], 3) and step_error(G)[0] < 1e-3, step_error(G)
        rad, ang = np.hypot(G[..., 0], 60 - G[..., 2]), np.arctan2(G[..., 0], 60 - G[..., 2])
        assert stretch or np.abs(rad - 60).max() < 0.02  # on the cylinder (the cubic spline between lattice nodes)
        assert abs(np.ptp(ang * 60, axis=1).mean() - SHEET[0]) < 0.05 and abs(np.ptp(G[..., 1], axis=0).mean() - SHEET[1]) < 0.05
    assert np.ptp(net(P, ((P.shape[0] - 1) / 2, 20.0), (0.0, 1.0), STEP)[..., 0], axis=1).mean() < SHEET[0]  # off centre: also exact


def test_a_window_cut_at_scale_098_is_zoomed_to_the_sheet(tmp_path):
    """build_maps.py's rect() cuts 141 x 98 at scale 0.98: a window zoomed to the whole sheet, so a page curled across keeps its curl
    out to the sheet's edge (the 144 x 100 lattice instead gets straight margins past it)."""
    from dspages.prep.realmaps import PITCH, prepare

    def curled(H, W):
        r, c = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        a = (c - W / 2) / W * 1.2
        X, Z, Y = W / 1.2 * np.sin(a), 140 + W / 1.2 * (1 - np.cos(a)), (r - H / 2).astype(float)
        return ["x,y,conf,X,Y,Z,row,col,kept,filled"] + [f"0,0,1,{X[i, j]:.4f},{Y[i, j]:.4f},{Z[i, j]:.4f},{i},{j},1,0" for i, j in zip(r.ravel(), c.ravel())]

    (tmp_path / "csv").mkdir()
    bend = {}
    for stem, (H, W) in (("cut", (141, 98)), ("full", (144, 100))):
        (tmp_path / "csv" / f"{stem}.csv").write_text("\n".join(curled(H, W)))
        _, G = prepare((str(tmp_path), ".", stem, PITCH))
        d = np.diff(G[180, :6], axis=0)  # the first steps of the middle row, at the sheet's edge
        bend[stem] = np.degrees(np.arccos(np.clip((d[0] @ d[-1]) / np.linalg.norm(d[0]) / np.linalg.norm(d[-1]), -1, 1)))
    assert bend["cut"] > 2.5 * bend["full"], bend  # measured 0.99 against 0.32 deg (the spline rounds the margin's start)


def test_frame_levels_a_tilted_page_rigidly():
    """a bent page turned 25 deg and lifted: frame() puts its mean normal along Z, the lowest point at Z = 0, distances kept"""
    G = _page()
    a = np.radians(25)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    P = G @ R.T + [30, -40, 70]
    Q = frame(P)
    n = np.cross(Q[2:, 1:-1] - Q[:-2, 1:-1], Q[1:-1, 2:] - Q[1:-1, :-2]).sum((0, 1))
    assert np.degrees(np.arccos(n[2] / np.linalg.norm(n))) < 1e-6
    assert abs(Q[..., 2].min()) < 1e-9 and Q[..., :2].min() > -1e-9
    i, j = np.random.default_rng(0).integers(0, G.shape[0] * G.shape[1], (2, 200))
    d = lambda A: np.linalg.norm(A.reshape(-1, 3)[i] - A.reshape(-1, 3)[j], axis=1)
    assert np.allclose(d(Q), d(G), atol=1e-6)


def test_surface_upside_down_keeps_the_sheet(tmp_path):
    from dspages.prep.realmaps import surface

    G = _page()
    np.savez(tmp_path / "m.npz", grid3d=np.moveaxis(G, -1, 0).astype(np.float32), eye=np.array([105.0, 150.0, 400.0]))
    for flip in (False, True):
        for half in (False, True):
            s = surface(tmp_path / "m.npz", SHEET, flip, half, True)
            g = np.stack([s["X"], s["Y"], s["Z"]], -1).astype(np.float64)
            assert s["eye"] is None and step_error(g)[1] < 0.01  # the camera of the photo would be under the table
            assert abs(g[..., 2].min()) < 1e-3 and np.ptp(g[..., 2]) > 19  # the arch is a trough: same relief, upside down
            assert g[[0, -1], :, 2][:, [0, -1]].min() > 19 and g[180, 128, 2] < 1  # edges up, middle on the table
    assert surface(tmp_path / "m.npz", SHEET, True, False, False)["eye"] is not None


def test_collect_keeps_usable_maps(tmp_path):
    import csv
    import json

    from dspages.prep.realmaps import collect

    sets = []
    for name, rows in (("GridPages_v2.0", [dict(stem="a"), dict(stem="b", usable=0), dict(stem="c", usable=1)]), ("GridPages_v3.0", [dict(stem="d", usable=1), dict(stem="gone")])):
        d = tmp_path / name / "maps3d"
        (d / "csv").mkdir(parents=True)
        for r in rows:
            if r["stem"] != "gone":
                (d / "csv" / f"{r['stem']}.csv").write_text("x\n")
        (d / "report.json").write_text(json.dumps(dict(rows=rows)))
        (d / "pitch.json").write_text(json.dumps(dict(pitch_short_mm=2.0)))
        sets.append(tmp_path / name)
    src = tmp_path / "src"
    collect(sets, src)
    m = {r["stem"]: r for r in csv.DictReader(open(src / "manifest.csv"))}
    assert {k: (r["status"], r["set"]) for k, r in m.items()} == {"a": ("ok", "GridPages_v2.0"), "b": ("unusable", "GridPages_v2.0"), "c": ("ok", "GridPages_v2.0"), "d": ("ok", "GridPages_v3.0")}
    assert sorted(f.stem for f in (src / "csv").glob("*.csv")) == ["a", "c", "d"]
