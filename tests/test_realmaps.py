import numpy as np

from conftest import bent_page

from dspages.geometry.surface import frame, step_errors, surface
from dspages.prep.realmaps import MESH, PITCH, SHEET, STEP, TANGENT, collect, draw_aug, extend, net, prepare, sample


def step_error(G):
    return step_errors(G, STEP)


def test_variants_keep_the_sheet():
    G = bent_page()
    rng = np.random.default_rng(0)
    for mode in ("full", "rot", "slide", "zoom"):
        for _ in range(1):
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


def test_prepare_takes_cut_window_as_whole_sheet(tmp_path):
    (tmp_path / "csv").mkdir()
    _csv(tmp_path / "csv" / "a.csv", 144, 100)
    _csv(tmp_path / "csv" / "b.csv", 101, 70, hole=(20, 24, 30, 35))  # a window cut at scale 0.7, with a filled hole
    for stem in "ab":
        r, G = prepare((str(tmp_path), ".", stem, PITCH))
        assert G.shape == (MESH[1], MESH[0], 3) and np.isfinite(G).all() and step_error(G)[1] < 0.02
    assert r["missing"] == 0.0  # the filled cells with a Z count as nodes


def test_margin_past_noisy_lattice_keeps_equal_steps(tmp_path):
    """The margin put past the lattice (extend) follows the edge's direction over TANGENT steps, and the mesh laid on it keeps
    the sheet's steps (rows, columns and diagonals) past the band of detection noise on the last nodes of a curled page."""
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
    assert step_error(G)[0] < 0.1 and step_error(G[16:-16, 16:-16])[1] < 5e-3, step_error(G)  # no fold; the jittered band's bumps stay near it


def _cylinder(H=170, W=125, R=60.0, stretch=0.0):
    """a lattice bent round a cylinder of radius R [mm] (developable: lies flat without stretch), rows PITCH apart; stretch:
    the columns past the middle moved on by that share of the width (a band of stretched steps, as a bad 3D solve leaves)."""
    r, c = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    a = ((c - (W - 1) / 2) * PITCH + stretch * W * PITCH * (c > (W - 1) / 2 + 5)) / R
    return np.stack([R * np.sin(a), (r - (H - 1) / 2) * PITCH, R * (1 - np.cos(a))], -1)


def test_net_keeps_the_shape_and_the_sheets_lengths():
    """net: on a developable shape every row, column and diagonal step is the sheet's and every node is on the surface; a band
    of stretched steps in the input (a bad 3D solve) is spread out, not passed on; off centre the mesh covers less of it."""
    for stretch in (0.0, 0.01):
        P = _cylinder(stretch=stretch)
        G = net(P, ((P.shape[0] - 1) / 2, (P.shape[1] - 1) / 2), (STEP[0] / PITCH, STEP[1] / PITCH), np.zeros(3))[0]
        assert G.shape == (MESH[1], MESH[0], 3) and step_error(G)[0] < (2e-2 if stretch else 2e-4), step_error(G)
        x, z = G[..., 0].ravel(), G[..., 2].ravel()  # levelled (frame): the axis along Y, its centre found (circle fit)
        cx, cz, c = np.linalg.lstsq(np.c_[2 * x, 2 * z, np.ones_like(x)], x**2 + z**2, rcond=None)[0]
        rad = np.hypot(G[..., 0] - cx, G[..., 2] - cz)
        ang = np.unwrap(np.arctan2(G[..., 0] - cx, G[..., 2] - cz), axis=1)
        assert np.abs(rad - 60).max() < (0.1 if stretch else 0.01)  # on the cylinder
        assert abs(np.ptp(ang * rad, axis=1).mean() - SHEET[0]) < 0.5 and abs(np.ptp(G[..., 1], axis=0).mean() - SHEET[1]) < 0.5


def test_window_at_scale_098_zoomed_to_sheet(tmp_path):
    """build_maps.py's rect() cuts 141 x 98 at scale 0.98: a window zoomed to the whole sheet, so a page curled across keeps its curl
    out to the sheet's edge (the 144 x 100 lattice instead gets straight margins past it)."""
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
    G = bent_page()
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
    G = bent_page()
    np.savez(tmp_path / "m.npz", grid3d=np.moveaxis(G, -1, 0).astype(np.float32), eye=np.array([105.0, 150.0, 400.0]))
    for flip in (False, True):
        for half in (False, True):
            s = surface(tmp_path / "m.npz", SHEET, flip, half, True)
            g = np.stack([s["X"], s["Y"], s["Z"]], -1).astype(np.float64)
            assert s["eye"] is None and step_error(g)[1] < 0.01  # the camera of the photo would be under the table
            assert abs(g[..., 2].min()) < 1e-3 and np.ptp(g[..., 2]) > 19  # the arch is a trough: same relief, upside down
            assert g[[0, -1], :, 2][:, [0, -1]].min() > 19 and g[180, 128, 2] < 1  # edges up, middle on the table
    assert surface(tmp_path / "m.npz", SHEET, True, False, False)["eye"] is not None


def test_collect_takes_every_solved_map(tmp_path):
    """collect: every map the 3D solve gave (a csv), partial ones (many dots missed) too; its missed dots recorded."""
    import csv
    import json

    sets = []
    miss = dict(a=0, b=100, c=99, d=3, gone=0)
    for name, rows in (("GridPages_v2.0", [dict(stem="a"), dict(stem="b", usable=1), dict(stem="c", usable=0)]), ("GridPages_v3.0", [dict(stem="d"), dict(stem="gone")])):
        d = tmp_path / name / "maps3d"
        (tmp_path / name / "maps_raw").mkdir(parents=True)
        (tmp_path / name / "maps_raw" / "maps.csv").write_text("stem,missing\n" + "".join(f"{r['stem']},{miss[r['stem']]}\n" for r in rows))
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
    assert {k: (r["status"], r["set"], r["missing"]) for k, r in m.items()} == {
        "a": ("ok", "GridPages_v2.0", "0"), "b": ("ok", "GridPages_v2.0", "100"), "c": ("ok", "GridPages_v2.0", "99"), "d": ("ok", "GridPages_v3.0", "3")}
    assert sorted(f.stem for f in (src / "csv").glob("*.csv")) == ["a", "b", "c", "d"]


def test_extend_puts_the_margins_straight_on():
    """extend: the nodes outside the filled stretch continue its end steps in straight lines, the stretch kept"""
    rng = np.random.default_rng(0)
    B = rng.normal(size=(4, 20, 3))
    inner = B[:, 5:15].copy()
    out = extend(B.copy(), 1, 5, 10)
    lo = (inner[:, TANGENT] - inner[:, 0]) / TANGENT
    hi = (inner[:, -1] - inner[:, -1 - TANGENT]) / TANGENT
    assert np.allclose(out[:, 5:15], inner)
    assert np.allclose(out[:, :5], inner[:, :1] - np.arange(5, 0, -1)[None, :, None] * lo[:, None])
    assert np.allclose(out[:, 15:], inner[:, -1:] + np.arange(1, 6)[None, :, None] * hi[:, None])
    assert np.allclose(np.swapaxes(extend(np.swapaxes(B.copy(), 0, 1), 0, 5, 10), 0, 1), out)


def test_check_counts_bad_files_leaks_and_steps(tmp_path):
    """check -> qc.json: a broken map named, a source in two splits counted, step shares over the good maps"""
    import json

    from dspages.prep.realmaps import check

    (tmp_path / "maps").mkdir()
    G = np.moveaxis(bent_page(), -1, 0).astype(np.float32)
    np.savez(tmp_path / "maps" / "m0_0.npz", grid3d=G)
    np.savez(tmp_path / "maps" / "m1_0.npz", grid3d=np.full_like(G, np.nan))
    maps = [dict(id="m0_0", split="train"), dict(id="m1_0", split="val")]
    srcs = [dict(source=0, group=0, split="train", category=".", stem="a", missing=0.0),
            dict(source=0, group=1, split="val", category=".", stem="b", missing=0.1)]
    qc = check(tmp_path, maps, srcs)
    assert qc == json.loads((tmp_path / "qc.json").read_text())
    assert qc["bad_files"] == ["m1_0"] and qc["leaks_across_splits"] == {"source": 1, "group": 0}
    assert qc["sources_over_5pct_missing"] == 1 and qc["maps_with_filled_nodes"] == 0.5
