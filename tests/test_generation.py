"""Whole-page generation on real 3D maps (prep.realmaps output) and on synthetic surfaces: the pages, the choice of the
map by the plan, determinism, the one-pass rasterizer, and per-operation speed budgets (slow; one thread, warm)."""

import json
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import raster_manifest
from test_realmaps import _page

from dspages import cli
from dspages.conditions import geometry_cond, plan, sample_preset
from dspages.config import get_preset
from dspages.geometry.surface import make_surface
from dspages.layout.generate import make_layout
from dspages.layout.sources import load_manifest
from dspages.prep import realmaps
from dspages.render.generate import make_sample
from dspages.render.raster import grid_faces, rasterize

FULL = dict(aug=dict(flip=False, half=False, mode="full", theta=0.0, scale=1.0, centre=[0.0, 0.0]))


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """(full preset, manifest entries, plan, maps dir): 4 raster pages, a real-map dir with one bent sheet seen from above."""
    d = tmp_path_factory.mktemp("gen")
    P = get_preset("full")
    man = load_manifest(str(raster_manifest(d, 4)))
    (d / "maps" / "maps").mkdir(parents=True)
    grid, eye = realmaps.sample(_page(), FULL["aug"], [105.0, 150.0, 450.0])
    np.savez(d / "maps" / "maps" / "m0000_00.npz", grid3d=grid, eye=eye)
    (d / "maps" / "maps.jsonl").write_text(json.dumps(dict(id="m0000_00", split="train", **FULL)) + "\n")
    specs = [s for s in plan(P, 4, 0, man) if s["combo"][0] != "open"]
    return P, man, specs, d / "maps"


def _page_on(P, man, spec, surf, k=0):
    Ps = sample_preset(P, spec)
    desc = make_layout(np.random.default_rng(k), man[spec["entry"]], Ps, None)["desc"]
    return make_sample(np.random.default_rng(k), desc, surf, Ps)


def _synthetic(P, spec, k=0):
    Ps = sample_preset(P, spec)
    s = make_surface(np.random.default_rng(k), Ps.geometry, Ps.paper, geometry_cond(spec), Ps.render.camera)
    return {a: s[a].astype(np.float32) for a in ("X", "Y", "Z")} | {a: s[a] for a in ("u", "v", "W", "Wu", "Wv")}


def _real(P, spec, maps):
    return realmaps.surface(maps / "maps" / "m0000_00.npz", sample_preset(P, spec).geometry.sheet_mm)


def test_page_on_a_real_map(setup):
    P, man, specs, maps = setup
    surf = _real(P, specs[0], maps)
    o = _page_on(P, man, specs[0], surf)
    rows, cols = P.geometry.mesh[::-1]
    assert o["grid3d"].shape == (3, rows, cols) and o["grid2d"].shape == (2, rows, cols)
    assert np.isfinite(o["grid3d"]).all() and np.isfinite(o["grid2d"]).all()
    z = o["grid3d"][2]
    assert surf["Z"].min() - 1e-3 <= z.min() and z.max() <= surf["Z"].max() + 1e-3 and z.max() > 1.0  # the map's relief
    assert o["mask"].mean() > 0.2 and o["warped"].shape == o["flat"].shape == P.layout.page_px[::-1]
    assert abs(float(o["warped"].astype(float).mean()) - float(o["flat"].astype(float).mean())) < 120


def test_the_plan_names_the_map_and_cli_uses_it(setup, tmp_path):
    P, man, specs, maps = setup
    plan_rows = [dict(s, map="m0000_00") if k == 0 else s for k, s in enumerate(specs)]
    (tmp_path / "plan.jsonl").write_text("".join(json.dumps(r) + "\n" for r in plan_rows))
    src = Path(man[0]["source_path"]).parent / "manifest_pages.jsonl"
    cli._init("full", str(tmp_path), 0, str(src), maps=str(maps))
    real, synth = cli._geometry(0, False), cli._geometry(1, False)
    assert np.array_equal(real["X"], np.load(maps / "maps" / "m0000_00.npz")["grid3d"][0]) and "eye" in real
    assert "eye" not in synth and synth["X"].shape == tuple(P.geometry.mesh[::-1])


def test_same_seed_same_page(setup):
    P, man, specs, maps = setup
    for surf in (_real(P, specs[0], maps), _synthetic(P, specs[0])):
        a, b = _page_on(P, man, specs[0], surf), _page_on(P, man, specs[0], surf)
        for k in ("flat", "warped", "grid2d", "grid3d", "mask"):
            assert np.array_equal(a[k], b[k]), k


def test_one_pass_of_several_attributes_is_the_passes_of_each():
    nu, nv = 9, 7
    uu, vv = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
    rng = np.random.default_rng(0)
    pix = np.stack([10 + 80 * uu.ravel(), 20 + 60 * vv.ravel()], -1) + rng.normal(0, 0.5, (nu * nv, 2))
    depth, a1, a2 = rng.uniform(90, 110, nu * nv), rng.random(nu * nv), rng.random(nu * nv)
    base = [uu.ravel(), vv.ravel()]
    uv, both, z = rasterize(pix, depth, np.stack([*base, a1, a2], -1), grid_faces(nv, nu), (100, 100))
    for k, a in enumerate((a1, a2)):
        uv1, one, z1 = rasterize(pix, depth, np.stack([*base, a], -1), grid_faces(nv, nu), (100, 100))
        assert np.array_equal(uv, uv1, equal_nan=True) and np.array_equal(z, z1) and np.array_equal(both[..., k], one)


BUDGET = dict(layout=0.15, geometry_synthetic=0.6, geometry_real=0.03, render=1.0)  # s/page, one thread (measured: 0.03, 0.15-0.4, 0.002, 0.45-0.6)


@pytest.mark.slow
@pytest.mark.skipif(bool(__import__("os").environ.get("PYTEST_XDIST_WORKER")), reason="timing: run alone, pytest -n 0 -m slow")
def test_speed_of_each_operation(setup):
    """Warm per-page time of each operation within BUDGET (about 1.5-2x what it takes on the 6-core dev machine); run alone."""
    from threadpoolctl import threadpool_limits

    P, man, specs, maps = setup
    _page_on(P, man, specs[0], _real(P, specs[0], maps))  # numba / caches warm
    t = dict.fromkeys(BUDGET, 0.0)
    with threadpool_limits(1):
        for k, spec in enumerate(specs):
            Ps = sample_preset(P, spec)
            a = time.perf_counter()
            desc = make_layout(np.random.default_rng(k), man[spec["entry"]], Ps, None)["desc"]
            t["layout"] += time.perf_counter() - a
            a = time.perf_counter()
            s = _synthetic(P, spec, k)
            t["geometry_synthetic"] += time.perf_counter() - a
            a = time.perf_counter()
            r = _real(P, spec, maps)
            t["geometry_real"] += time.perf_counter() - a
            a = time.perf_counter()
            make_sample(np.random.default_rng(k), desc, s if k % 2 else r, Ps)
            t["render"] += time.perf_counter() - a
    per = {k: v / len(specs) for k, v in t.items()}
    print("s/page:", {k: round(v, 3) for k, v in per.items()})
    slow = {k: round(v, 3) for k, v in per.items() if v > BUDGET[k]}
    assert not slow, f"over budget (s/page): {slow}, budget {BUDGET}"



def _build_ds():
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
    import build_ds

    return build_ds


L = get_preset("full").layout
ASPECT, MARGIN = L.page_px[0] / L.page_px[1], L.margin_frac[1]
WINDOWS = {  # content window (x, y, w, h), page (w, h), turned
    "portrait": ((60, 50, 880, 1300), (1000, 1400), False),
    "landscape": ((50, 40, 1300, 900), (1400, 1000), True),
    "wide content": ((50, 40, 900, 400), (1000, 1400), False),
    "tall narrow page": ((200, 30, 500, 3800), (900, 3900), False),  # a web newsletter: 1 x 5
}


@pytest.mark.parametrize("case", list(WINDOWS))
def test_sheet_window(case):
    """Landscape pages turned onto the portrait sheet; the window is the regular manifest's: sheet aspect, the content's whole width."""
    win, (w, h), turned = WINDOWS[case]
    rot, (x, y, ww, wh), (W, H) = _build_ds().sheet_window(win, w, h, L, False)
    cx, cy, cw, ch = (h - win[1] - win[3], win[0], win[3], win[2]) if turned else win  # the content on the turned page
    assert (rot == 90) == turned and W <= H and abs(ww / wh - ASPECT) < 2e-2
    assert x <= cx + 1 and x + ww >= cx + cw - 1
