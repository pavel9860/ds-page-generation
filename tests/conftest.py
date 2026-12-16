import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from dspages.config import get_preset

DATA = Path(__file__).parent / "data"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))  # the tools scripts, importable by the tests


def _hwsynth_fonts():
    try:
        from hwsynth.config import Paths
    except ImportError:
        return False
    return any(Paths().fonts.glob("*.ttf"))


def _legacy_tables():
    from pathlib import Path

    from dspages.layout.legacy import CACHE

    return (Path(CACHE) / "tables").is_dir()


needs_fonts = pytest.mark.skipif(not _hwsynth_fonts(), reason="hwsynth fonts not fetched")
needs_tables = pytest.mark.skipif(not _legacy_tables(), reason="legacy-font tables of the corpus not on this machine")


def small(name):
    """The preset on a coarse grid with few blend slices: same physics, fast."""
    P = get_preset(name)
    g = replace(P.geometry, mesh=(64, 90), n_slices=3, strip_segments=100)
    return replace(P, geometry=g)


def fake_manifest():
    """Pages of every script group (raster and restyled pages, as the manifest writes them after its checks)."""
    langs = ["en", "eu", "cyr", "zh", "el", "unknown"]
    out = [
        dict(source_path=f"x{i}.png", page_index=0, kind="raster", language=langs[i % 6], category=None)
        for i in range(60)
    ]
    out += [
        dict(
            source_path=f"b{i % 3}.pdf",
            page_index=i,
            kind="refont",
            language=langs[i % 5],
            category="books_pdf",
            body_pt=10.0 + i % 16,
        )
        for i in range(60)
    ]
    return out


@pytest.fixture(scope="session")
def full_small():
    return small("full")


@pytest.fixture(scope="session")
def demo():
    return get_preset("demo")


@pytest.fixture(scope="session")
def manifest(full_small):
    from dspages.layout.sources import load_manifest

    if not Path(full_small.paths.manifest).exists():
        pytest.skip("manifest not available")
    m = load_manifest(full_small.paths.manifest)
    if not all("window" in e or "scale" in e for e in m[:100]):
        pytest.skip("manifest of an older format: rebuild it")
    return m


@pytest.fixture(scope="session")
def fonts(full_small):
    from dspages.layout.refont import font_set

    return font_set(full_small.paths.font_dirs)


def raster_manifest(tmp_path, n, missing=()):
    """A manifest of n text-like raster pages written to tmp_path (the `missing` ones not written): pages the pipeline renders without the corpus."""
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        p = tmp_path / f"page{i}.png"
        if i not in missing:
            img = np.full((420, 300), 250, np.uint8)
            for y in range(40, 380, 14):
                img[y : y + 6, 30 : 30 + int(rng.integers(150, 240))] = 20
            cv2.imwrite(str(p), img)
        out.append(
            dict(
                source_path=str(p),
                page_index=0,
                kind="raster",
                language="en",
                category="test",
                rotate90=0,
                deskew_deg=0.0,
                used_h=420,
                used_w=300,
                window=[0.0, 0.0, 300.0, 420.0],
                margin=0.05,
                fill=0.8,
                picture_share=0.0,
            )
        )
    path = tmp_path / "manifest_pages.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in out))
    return path


def bent_page():
    """A sheet bent along its rows (z = 20 sin), equal steps, (360, 256, 3) mm."""
    u = np.linspace(0, 1, 256)
    s = np.linspace(0, 210.0, 4000)
    z = 20 * np.sin(np.pi * s / 210.0)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(s), np.diff(z)))]
    t = u * arc[-1]
    x, zz = np.interp(t, arc, s), np.interp(t, arc, z)
    y = np.linspace(297.0, 0, 360)
    return np.stack(np.broadcast_arrays(x[None] * 210.0 / arc[-1], y[:, None], zz[None]), -1)
