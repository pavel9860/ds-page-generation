"""Pages taken out of the corpus tables: embeddings (emb_out), hw_det, scan_pct (+ parquet). One backup `*.bak` of each file (state before)."""

import csv
import json
import os
import re
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from . import embstore
from .paths import DB, EMB, MANIFEST_DB, PARQUET
from .registry import db

HEX = re.compile(r"(?<![0-9a-f])[0-9a-f]{12}(?![0-9a-f])")


def candidate_pages(folder):
    """(hash, page) of the queue.csv rows (tools/ds_targets candidate pages) whose jpg is no longer in the folder: dropped by hand."""
    have = set(os.listdir(folder))
    return [(r["h"], int(r["page"])) for r in csv.DictReader(open(Path(folder) / "queue.csv")) if r["name"] not in have]


def drop_pages(pairs):
    """pairs: (name hash, page) -> removed from emb_out, hw_det, scan_pct. -> counts."""
    by = {}
    for d, p in embstore.manifest().items():
        m = HEX.search(p.rsplit("/", 1)[-1])
        if m:
            by.setdefault(m.group(0), []).append(d)
    rows = {(d, pg) for h, pg in pairs for d in by.get(h, [])}
    key = {d * 100000 + pg for d, pg in rows}
    ids = np.load(EMB / "ids.npy")
    present = {k for k in embstore.keys(ids).tolist() if k in key}
    out = {"pages": len(rows), "emb rows": len(present)}
    if present:
        embstore.merge_rows(np.zeros((0, embstore.DIM), np.float16), np.zeros((0, 2), np.int32), drop=present)
    embstore.backup((MANIFEST_DB.name,), MANIFEST_DB.parent)
    with sqlite3.connect(MANIFEST_DB, timeout=600) as m:
        out["hw_det"] = m.executemany("delete from hw_det where doc = ? and page = ?", sorted(rows)).rowcount
        out["scan_pct"] = m.executemany("delete from scan_pct where hash = ? and page = ?", sorted(set(pairs))).rowcount
    if PARQUET.exists():
        embstore.backup((PARQUET.name,), PARQUET.parent)
        P = pd.read_parquet(PARQUET)
        gone = (P.doc.astype(np.int64) * 100000 + P.page).isin(key)
        out["parquet"] = int(gone.sum())
        P[~gone].to_parquet(PARQUET)
    return out


HASH_TABLES = ("docs", "feats", "fonts", "fonts_done", "lang_res", "lang_strip", "lang_text", "lang_img", "ft_probs", "ft_more")


def _canonical(ids, hashes, pages, path):
    """The document id a file keeps: one with a hash, the hash of its file name, the most embedded pages, the lowest id."""
    name = HEX.search(path.rsplit("/", 1)[-1])
    return max(ids, key=lambda d: (hashes.get(d) is not None, bool(name) and hashes.get(d) == name.group(0), len(pages.get(d, ())), -d))


def dedup_ids():
    """One document id per file and one plan row per file: the other ids go, a page only they have moves to the id kept. -> counts."""
    by = {}
    for d, p in embstore.manifest().items():
        by.setdefault(p, []).append(d)
    by = {p: v for p, v in by.items() if len(v) > 1}
    ids = np.load(EMB / "ids.npy")
    pages = {}
    for i, (d, p) in enumerate(ids.tolist()):
        pages.setdefault(d, {})[p] = i
    embstore.backup((MANIFEST_DB.name,), MANIFEST_DB.parent)
    embstore.backup((PARQUET.name,), PARQUET.parent)
    shutil.copy2(DB, f"{DB}.bak")
    m, c = sqlite3.connect(MANIFEST_DB, timeout=600), db()
    hashes = dict(m.execute("select doc, max(hash) from hw_det group by doc"))
    moved, gone = [], {}  # moved: (row, loser, kept, page); gone: {loser: kept}
    for path, v in by.items():
        keep = _canonical(v, hashes, pages, path)
        have = set(pages.get(keep, ()))
        for d in sorted(set(v) - {keep}):
            gone[d] = keep
            for p, row in sorted(pages.get(d, {}).items()):
                if p not in have:
                    have.add(p)
                    moved.append((row, d, keep, p))
    E = np.load(EMB / "embeddings.npy", mmap_mode="r")
    rows = sorted(r[0] for r in moved)
    new = {r[0]: r for r in moved}
    drop = {d * 100000 + p for d in gone for p in pages.get(d, ())}
    removed, added, total = embstore.merge_rows(
        np.asarray(E[rows], np.float16).reshape(-1, embstore.DIM),
        np.array([(new[r][2], new[r][3]) for r in rows], np.int32).reshape(-1, 2),
        drop=drop,
    )
    for _, d, keep, p in moved:
        m.execute("update hw_det set doc = ?, hash = ? where doc = ? and page = ?", (keep, hashes[keep], d, p))
        if hashes.get(d):
            m.execute("update or ignore scan_pct set hash = ? where hash = ? and page = ?", (hashes[keep], hashes[d], p))
    m.executemany("delete from hw_det where doc = ?", [(d,) for d in gone])
    live = {h for (h,) in m.execute("select distinct hash from hw_det")}
    dead = {hashes[d] for d in gone if hashes.get(d)} - live
    m.executemany("delete from scan_pct where hash = ?", [(h,) for h in dead])
    plan = {}
    for k, p in m.execute("select doc, new_path from plan"):
        plan.setdefault(p, []).append(k)
    extra = [k for p, v in plan.items() if len(v) > 1 for k in v if not p.rsplit("/", 1)[-1].startswith(k)]
    m.executemany("delete from plan where doc = ?", [(k,) for k in extra])
    for t in HASH_TABLES:
        m.executemany(f"delete from {t} where doc = ?", [(k,) for k in extra])
    c.executemany("delete from pages where doc = ?", [(d,) for d in gone])
    c.executemany("delete from docs where doc = ?", [(d,) for d in gone])
    P = pd.read_parquet(PARQUET)
    for _, d, keep, p in moved:
        P.loc[(P.doc == d) & (P.page == p), ["doc", "hash"]] = [keep, hashes[keep]]
    P[~P.doc.isin(gone)].to_parquet(PARQUET)
    embstore.backup(("manifest.jsonl",))
    with open(EMB / "manifest.jsonl.new", "w") as f:
        f.writelines(json.dumps({"id": d, "path": p}) + "\n" for d, p in sorted(embstore.manifest().items()) if d not in gone)
    m.commit()
    c.commit()
    os.replace(EMB / "manifest.jsonl.new", EMB / "manifest.jsonl")
    return {"files": len(by), "ids removed": len(gone), "pages moved": len(moved), "emb removed": removed, "emb total": total, "plan rows": len(extra)}
