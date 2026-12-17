import json
from collections import Counter

import numpy as np

import build_ds  # noqa: E402


def test_real_maps_every_variant_then_damaged_least_crumpled(tmp_path):
    n_maps, flat = 6, 2
    (tmp_path / "maps.jsonl").write_text("".join(json.dumps(dict(id=f"m{k:04d}_00", source=k, split="train")) + "\n" for k in range(n_maps))
                                         + json.dumps(dict(id="v", source=90, split="val")) + "\n" + json.dumps(dict(id="t", source=91, split="test")) + "\n")
    (tmp_path / "sources.jsonl").write_text("".join(json.dumps(dict(source=k, hf_mm=float(n_maps - k))) + "\n" for k in range(n_maps)))
    specs = [dict(combo=[False, 0, False, False]) for _ in range(4 * build_ds.SHARD)]  # 2 train shards, val, test
    build_ds.real_maps(specs, tmp_path, 40, flat)
    order = np.random.default_rng(build_ds.SEED).permutation(len(specs))
    split = {int(i): ["train", "train", "val", "test"][p // build_ds.SHARD] for p, i in enumerate(order)}
    assert {(s["map"][0] if s["map"] in "vt" else "m", split[j]) for j, s in enumerate(specs) if "map" in s} == {("m", "train"), ("v", "val"), ("t", "test")}  # a map only in its split
    on = [s for s in specs if "map" in s and s["map"].startswith("m")]
    plain, dmg = [s for s in on if "damage" not in s], [s for s in on if "damage" in s]
    assert len(build_ds.VARIANTS) == len(set(build_ds.VARIANTS)) == 8
    assert Counter((s["map"], tuple(s["variant"])) for s in plain) == Counter((f"m{k:04d}_00", v) for k in range(n_maps) for v in build_ds.VARIANTS)
    assert len(dmg) == 40 and {s["map"] for s in dmg} == {"m0005_00", "m0004_00"}  # the least crumpled sources only
    assert len({(s["map"], tuple(s["variant"]), tuple(s["damage"])) for s in dmg}) == 40  # no repeat
    assert {tuple(s["damage"]) for s in dmg} == set(build_ds.DAMAGE)


def test_paths_carry_one_dataset_version():
    """build_ds's work dir and Kaggle name and realmaps's maps all carry dspages.config.DS_VERSION; ds_run.sh takes them from there"""
    from pathlib import Path

    import build_ds as b

    from dspages.config import DS_VERSION
    from dspages.prep import realmaps

    assert b.VERSION == DS_VERSION and b.WORK.name.endswith(DS_VERSION) and b.DS_NAME.endswith(DS_VERSION.replace(".", "-"))
    assert realmaps.OUT.name.endswith(DS_VERSION) and realmaps.SRC.name.endswith(DS_VERSION)
    sh = (Path(__file__).parents[1] / "tools" / "ds_run.sh").read_text()
    assert "realmaps as r" in sh and DS_VERSION not in sh  # no version written in the script
