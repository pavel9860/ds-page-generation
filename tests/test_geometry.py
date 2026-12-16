import numpy as np
import pytest
from conftest import DATA, small

from dspages.config import SceneCfg
from dspages.creases import deep, shallow
from dspages.geometry.scenes import _spline, curve_profile, sample_ends
from dspages.geometry.strip import solve_strip
from dspages.geometry.surface import make_surface


def _reference_cases():
    f = np.load(DATA / "reference_profiles.npz")
    for i in range(int(f["n"])):
        kind, L, *p = str(f[f"c{i}_key"]).split("|")
        L = float(L)
        if kind == "clamp":
            kw = dict(clamp=np.radians(float(p[0])))
        elif kind == "center":
            kw = dict(supports=[(L / 2, float(p[0]))])
        else:
            a = [float(v) for v in p[0].split(",")]
            kw = dict(supports=[(a[0] * L, a[1]), (a[2] * L, a[3])])
        yield L, kw, f[f"c{i}_s"], f[f"c{i}_z"], float(f["q"]), float(f["d"])


@pytest.mark.parametrize("case", list(_reference_cases()), ids=lambda c: str(c[1]))
def test_strip_matches_reference_solvers(case):
    L, kw, s_ref, z_ref, q, d = case
    s, x, z, _ = solve_strip(L, q, d, **kw)
    assert np.abs(np.interp(s_ref, s, z) - z_ref).max() < 2e-5
    assert np.all(np.diff(x) > 0)


def test_scene_feasibility(full_small):
    c = full_small.geometry.scene
    rng = np.random.default_rng(0)
    for i in range(400):
        combo = c.combos[i % len(c.combos)][0]
        L, W = (0.297, 0.21) if i % 2 else (0.21, 0.297)
        sa, sb = sample_ends(rng, c, L, W, True, combo)
        for sc in (sa, sb):
            s = [p for p, _ in sc["supports"]]
            assert np.all(np.diff(s) >= c.support_min_gap - 1e-12)
            prev = (0.0, 0.0) if sc["clamp"] is not None else None
            for p, h in sc["supports"]:
                assert h >= 0
                if prev:
                    assert abs(h - prev[1]) <= c.reach_slope * (p - prev[0]) + 1e-12
                prev = (p, h)
            for hf in sc["halves"] or ():
                assert c.open_deg[0] - 1e-6 <= np.degrees(hf["clamp"]) <= c.open_deg[1] + 1e-6
                assert all(
                    H <= c.book_reach * s0 * np.sin(hf["clamp"]) + 1e-12 and s1 == L / 2 for s0, s1, H in hf["base"]
                )
            if sc["folds"]:
                total = np.degrees((sc["clamp"] or 0) + sum(abs(t) for _, t, _ in sc["folds"]))
                assert total <= (c.fold_total_deg_supported if sc["supports"] else c.fold_total_deg) + 1e-6
                assert all(abs(np.degrees(t)) <= c.fold_angle_deg[1] + 1e-6 for _, t, _ in sc["folds"])
        if sa["halves"]:
            assert all(
                abs(ha["clamp"] - hb["clamp"]) <= np.radians(c.open_side_b_deg) + 1e-9
                for ha, hb in zip(sa["halves"], sb["halves"])
            )
        for f in sa["folds"]:
            assert all(
                f[0] <= min(a, b) - c.fold_min_gap + 1e-12 or f[0] >= max(a, b) + c.fold_min_gap - 1e-12
                for (a, _), (b, _) in zip(sa["supports"], sb["supports"])
            )


def _arc(p):
    return np.linalg.norm(np.diff(p, axis=0), axis=1).sum()


def _conds(P):
    for i, (combo, _) in enumerate(P.geometry.scene.combos):
        yield dict(
            combo=combo,
            two=not combo[3] and i % 2 == 0,
            along_long=bool(i % 2),
            bend_dir=float(-40 + 7 * i),
            gsm=P.paper.gsm[i % len(P.paper.gsm)],
            shallow=bool(i % 2),
            deep=("medium", "heavy")[i % 2] if combo[3] else "light" if i % 4 == 1 else "",
        )


def _tilt_deg(X, Y, Z):
    """angle of a page grid's mean normal (mean cross of its row and column directions, as realmaps.frame) to Z"""
    P = np.stack([X, Y, Z], -1)
    n = np.cross(P[2:, 1:-1] - P[:-2, 1:-1], P[1:-1, 2:] - P[1:-1, :-2]).sum((0, 1))  # as realmaps.frame: inner nodes, central steps
    return float(np.degrees(np.arccos(abs(n[2]) / np.linalg.norm(n))))


@pytest.mark.parametrize("i", [i for i, (c, _) in enumerate(SceneCfg().combos) if c[0] != "open"])  # the open book has its own strain bound
def test_surface_isometric_on_table(full_small, i):
    cond = list(_conds(full_small))[i]
    s = make_surface(np.random.default_rng(i), full_small.geometry, full_small.paper, cond)
    X, Y, Z = s["X"], s["Y"], s["Z"]
    assert np.isfinite(X).all() and np.isfinite(Y).all() and np.isfinite(Z).all()
    assert Z.min() >= -0.02 and Z.min() < 0.02  # the lowest point on the table
    assert _tilt_deg(X, Y, Z) < 0.1  # levelled as the real maps (realmaps.frame): the mean normal along Z
    assert s["box_strain"] <= full_small.geometry.max_strain  # what a curved sheet cannot keep, spread over its steps
    w, h = full_small.geometry.sheet_mm
    rows = [np.stack([X[k], Y[k], Z[k]], -1) for k in (0, -1)]
    cols = [np.stack([X[:, k], Y[:, k], Z[:, k]], -1) for k in (0, -1)]
    edges = [_arc(e) / w - 1 for e in rows] + [_arc(e) / h - 1 for e in cols]
    assert np.abs(edges).max() < 0.01


def test_surface_right_handed_face_up(full_small):
    cond = dict(
        combo=(False, 0, False, False), two=False, along_long=False, bend_dir=0.0, gsm=80, shallow=False, deep=""
    )
    s = make_surface(np.random.default_rng(0), full_small.geometry, full_small.paper, cond)
    du = np.array([s["X"][0, -1] - s["X"][0, 0], s["Y"][0, -1] - s["Y"][0, 0], 0])
    dv = np.array([s["X"][-1, 0] - s["X"][0, 0], s["Y"][-1, 0] - s["Y"][0, 0], 0])
    assert np.cross(du, -dv)[2] > 0


def test_crease_heights_bounded(full_small):
    g = full_small.geometry
    rng = np.random.default_rng(0)
    c = g.shallow
    lines = shallow.sample(
        rng, 210, 297, c.mean_groups, c.p_isolated, c.mean_extra, c.radius_mm, c.spread_deg, c.singles_per_group, c.k
    )
    assert np.abs(shallow.render(lines, 210, 297, 1.0, c.w_max_mm)).max() <= c.w_max_mm
    for level in ("light", "medium", "heavy"):
        h = deep.render(deep.sample(rng, 210, 297, level, g.deep), 210, 297, level, g.deep, 1.0)
        assert 0 < np.ptp(h) <= g.deep.max_depth_mm[level]


def test_surface_independent_of_previous_runs(full_small):
    """The parts of a sample draw from their own streams: a layout made first does not change the page surface."""
    from dspages.layout import paper

    cond = dict(
        combo=(False, 0, False, True), two=False, along_long=False, bend_dir=0.0, gsm=80, shallow=True, deep="heavy"
    )
    a = make_surface(np.random.default_rng(3), full_small.geometry, full_small.paper, cond)["Z"]
    paper.apply(
        np.random.default_rng(9),
        np.full((300, 200), 255, np.uint8),
        5.0,
        full_small.layout,
        full_small.geometry.shallow,
    )
    b = make_surface(np.random.default_rng(3), full_small.geometry, full_small.paper, cond)["Z"]
    assert np.array_equal(a, b)


def test_creases_rise_along_normal_of_tilted_sheet():
    from dspages.geometry.surface import fit

    x, y = np.linspace(0, 0.2, 200), np.linspace(0, 0.2, 190)
    t = 0.6
    P = np.stack([np.meshgrid(x * np.cos(t), y)[0], np.meshgrid(x, y)[1], np.meshgrid(x * np.sin(t), y)[0]], -1)
    h = 0.002 * np.exp(-(((np.meshgrid(x, y)[0] - 0.1) / 0.005) ** 2))
    n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    Q = fit(P + h[..., None] * n / np.linalg.norm(n, axis=-1, keepdims=True), (x[1], y[1]))
    assert abs(((Q - P) @ np.array([-np.sin(t), 0, np.cos(t)])).max() - 0.002) < 1e-4
    assert np.allclose(np.linalg.norm(np.diff(Q, axis=1), axis=2), np.diff(x)[0], rtol=2e-3)  # FIT_ITS: within 0.2 %
    assert np.allclose(np.linalg.norm(Q[1:, 1:] - Q[:-1, :-1], axis=2), np.hypot(x[1], y[1]), rtol=2e-3)  # no shear


def test_fit_spreads_what_a_curved_shape_cannot_keep():
    """fit on a sphere cap (no flat sheet lies on it): rows, columns and diagonals share the stretch, no step taken exactly at the
    others' cost (an equal-step net puts it all in the diagonals), and the nodes stay on the sphere."""
    from dspages.geometry.surface import fit

    R, h = 300.0, 1.0
    a, b = np.meshgrid(np.arange(-90, 90) * h / R, np.arange(-64, 64) * h / R, indexing="ij")
    S = R * np.stack([np.sin(b) * np.cos(a), np.sin(a), np.cos(a) * np.cos(b)], -1)  # rows along latitude: steps shrink off the equator
    G = fit(S, (h, h))
    from dspages.geometry.surface import step_errors

    before, after = step_errors(S, (h, h))[0], step_errors(G, (h, h))[0]
    assert after < 0.5 * before, (before, after)
    assert np.abs(np.linalg.norm(G, axis=-1) - R).max() < 0.05


def test_spline_profile_respects_limits():
    c, rng, L, n = SceneCfg().spline, np.random.default_rng(0), 0.3, 600
    peaks, radii = [], []
    for _ in range(300):
        s, x, z = curve_profile(_spline(rng, c, L), L, n)
        a = np.arctan2(np.diff(z), np.diff(x))
        assert np.allclose(np.hypot(np.diff(x), np.diff(z)), L / n) and z.min() == 0.0  # arc length kept, on the table
        peaks.append(np.degrees(np.abs(a).max()))
        radii.append(1e3 * L / n / max(np.abs(np.diff(a)).max(), 1e-12))
    assert max(peaks) <= c.deg + 0.1 and min(radii) >= 0.95 * c.r_mm[0]
    assert np.percentile(peaks, 10) < 0.2 * c.deg < 0.5 * c.deg < np.percentile(peaks, 90)  # relaxed .. strong
    assert np.percentile(radii, 10) < 60 and np.percentile(radii, 90) > 150  # sharp .. gentle


def test_spline_ends_share_knots(full_small):
    c, rng = full_small.geometry.scene, np.random.default_rng(1)
    sa, sb = sample_ends(rng, c, 0.3, 0.2, False, ("spline", 0, False, False))
    assert sa is sb
    sa, sb = sample_ends(rng, c, 0.3, 0.2, True, ("spline", 0, False, False))
    assert np.array_equal(sa["curve"][0], sb["curve"][0]) and not np.allclose(sa["curve"][1], sb["curve"][1])


@pytest.mark.parametrize("two,along_long", [(False, False), (True, False), (False, True), (True, True)], ids=["same_horizontal", "two_horizontal", "same_vertical", "two_vertical"])
def test_spline_surface_strain_and_height(full_small, two, along_long):
    g = full_small.geometry
    cond = dict(combo=("spline", 0, False, False), two=two, along_long=along_long, bend_dir=17.0, gsm=80, shallow=False, deep="")
    s = make_surface(np.random.default_rng(0), g, full_small.paper, cond)
    assert s["label"] == "spline" and s["box_strain"] <= g.max_strain and s["Z"].min() >= -0.02 and s["Z"].max() > 1.0
    assert _tilt_deg(s["X"], s["Y"], s["Z"]) < 0.1


def test_lerp2_is_the_numpy_formula_bit_for_bit():
    """geometry.surface._lerp2 (compiled) = the numpy expression it replaced, extrapolating past the axes."""
    from dspages.geometry.surface import _lerp2

    rng = np.random.default_rng(0)
    a, b = np.linspace(0.0, 2.0, 11), np.linspace(-1.0, 3.0, 17)
    V = rng.normal(size=(11, 17, 3))
    pts = np.stack([rng.uniform(-0.5, 2.5, (40, 9)), rng.uniform(-1.5, 3.5, (40, 9))], -1)
    idx, frac = [], []
    for k, ax in enumerate((a, b)):
        q = (pts[..., k] - ax[0]) / (ax[1] - ax[0])
        i = np.clip(np.floor(q).astype(np.int64), 0, len(ax) - 2)
        idx.append(i)
        frac.append(q - i)
    (i, j), (s, t) = idx, frac
    s, t = s[..., None], t[..., None]
    ref = (1 - s) * ((1 - t) * V[i, j] + t * V[i, j + 1]) + s * ((1 - t) * V[i + 1, j] + t * V[i + 1, j + 1])
    assert np.array_equal(_lerp2((a, b), V, pts), ref)
    assert np.array_equal(_lerp2((a, b), V[..., 0], pts), ref[..., 0])


def test_along_normal_moves_a_flat_sheet_up_by_its_heights():
    """a flat sheet moved by h along its normals: Z = h, X and Y kept, whichever way its rows run"""
    from dspages.creases.cockle import along_normal

    y, x = np.mgrid[0:20, 0:30].astype(float)
    h = np.random.default_rng(0).uniform(0, 0.1, x.shape)
    for S in (np.stack([x, y, 0 * x], -1), np.stack([x, -y, 0 * x], -1)):
        out = along_normal(S, h)
        assert np.allclose(out[..., 2], h) and np.allclose(out[..., :2], S[..., :2])


def test_step_errors_reads_a_uniform_stretch():
    """a grid stretched 1 % along X: rows 1 %, columns 0, diagonals in between; max and p99 of all of them"""
    from dspages.geometry.surface import step_errors

    y, x = np.mgrid[0:30, 0:40].astype(float)
    G = np.stack([1.01 * x, y, 0 * x], -1)
    worst, p99 = step_errors(G, (1.0, 1.0))
    assert abs(worst - 0.01) < 1e-9 and 0.005 < p99 <= worst
    assert step_errors(np.stack([x, y, 0 * x], -1), (1.0, 1.0)) == (0.0, 0.0)


def test_water_page_too_stretched_is_drawn_dry():
    """make_surface: no water draw within max_strain -> the same page dry, not a stretched one"""
    from dataclasses import replace

    from dspages.geometry.surface import make_surface

    P = small("demo")
    g = replace(P.geometry, max_strain=-1.0, view_tries=1)
    cond = dict(combo=("book", 0, False, False), two=False, along_long=False, bend_dir=0.0, gsm=80.0, shallow=False, deep="", water=1.0)
    s = make_surface(np.random.default_rng(0), g, P.paper, cond)
    assert s["cond"].get("water", 0.0) == 0.0
