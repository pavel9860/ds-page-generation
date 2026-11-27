import numpy as np
import torch
import torch.nn.functional as F

from dspages.ingest import select as S


def test_farthest_caps_languages_unique():
    g = np.random.default_rng(0)
    n = 3000
    Z = F.normalize(torch.from_numpy(g.normal(size=(n, 16)).astype(np.float32)), dim=1)
    scan, lang = g.random(n) < 0.5, g.integers(0, 5, n)
    rules = {"scan": (scan.astype(int) - 1, [300]), "lang": (lang, [n] * 5)}
    o = S.farthest(Z, scan, rules, 1000, 50)
    assert len(o) == 1000 == len(set(o.tolist()))
    assert scan[o].sum() <= 300
    assert (np.bincount(lang[o], minlength=5) >= 50).all()
