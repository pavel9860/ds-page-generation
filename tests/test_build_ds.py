import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import build_ds  # noqa: E402


def test_real_maps_every_variant_then_damaged_least_crumpled(tmp_path):
    n_maps, flat = 6, 2
    (tmp_path / "maps.jsonl").write_text("".join(json.dumps(dict(id=f"m{k:04d}_00", source=k)) + "\n" for k in range(n_maps)))
    (tmp_path / "sources.jsonl").write_text("".join(json.dumps(dict(source=k, hf_mm=float(n_maps - k))) + "\n" for k in range(n_maps)))
    specs = [dict(combo=[False, 0, False, False]) for _ in range(200)]
    build_ds.real_maps(specs, tmp_path, 40, flat)
    on = [s for s in specs if "map" in s]
    plain, dmg = [s for s in on if "damage" not in s], [s for s in on if "damage" in s]
    assert len(build_ds.VARIANTS) == len(set(build_ds.VARIANTS)) == 8
    assert Counter((s["map"], tuple(s["variant"])) for s in plain) == Counter((f"m{k:04d}_00", v) for k in range(n_maps) for v in build_ds.VARIANTS)
    assert len(dmg) == 40 and {s["map"] for s in dmg} == {"m0005_00", "m0004_00"}  # the least crumpled sources only
    assert len({(s["map"], tuple(s["variant"]), tuple(s["damage"])) for s in dmg}) == 40  # no repeat
    assert {tuple(s["damage"]) for s in dmg} == set(build_ds.DAMAGE)
