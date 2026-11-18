"""Merged documents into the corpus folders: <pdf|jpg>/<type>/<sha12>_<lang>.<ext>, the type from dspages.ingest.classify. The file is moved (never copied); emb_out
manifest.jsonl, the registry and manifest.sqlite plan follow. Every document is committed on its own: a run that stops goes on from the next one."""

import json
import os
import sqlite3

from . import classify, embstore
from .paths import ACQ_DB, EMB, LAYOUTS, MANIFEST_DB
from .registry import db


def scan_pages():
    with sqlite3.connect(f"file:{ACQ_DB}?mode=ro", uri=True) as a:
        return {
            f.split("/")[-1].split(".")[0]: (n, s)
            for f, n, s in a.execute("select file, pages, scan_pages from got where status = 'ok'")
        }


def moved(key, path):
    """The file of a document: `path`, or where a run that stopped between the move and its commit left it."""
    if (LAYOUTS / path).exists():
        return path
    ext = os.path.splitext(path)[1].lower()
    return str(next(LAYOUTS.glob(f"{'pdf' if ext == '.pdf' else 'jpg'}/*/{key}_*{ext}")).relative_to(LAYOUTS))


def place():
    """-> {folder: documents}."""
    c = db()
    embstore.backup(("manifest.jsonl",))
    scans = scan_pages()
    man = embstore.manifest()
    out = {}
    rows = [
        (d, k, kind, moved(k, p), *rest)
        for d, k, kind, p, *rest in c.execute(
            "select doc, key, kind, path, pages, lang, lang_src from docs where state = 'merged' and origin != 'corpus'"
        ).fetchall()
    ]
    types = classify.doc_types({r[0]: r[3] for r in rows})
    missing = [r[3] for r in rows if r[0] not in types]
    assert not missing, f"{len(missing)} merged documents have no embedded page, e.g. {missing[:3]}"
    with sqlite3.connect(MANIFEST_DB, timeout=600) as m:
        for doc, key, kind, path, pages, lang, src in rows:
            typ = types[doc]
            ext = os.path.splitext(path)[1].lower()
            rel = f"{'pdf' if ext == '.pdf' else 'jpg'}/{typ}/{key}_{lang or 'unknown'}{ext}"
            dst = LAYOUTS / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if path != rel:
                os.replace(LAYOUTS / path, dst)
            n, s = scans.get(key, (1, 1))
            scan = kind == "img" or s >= 0.5 * n
            m.execute("delete from plan where doc = ?", (key,))
            m.execute(
                "insert into plan values (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    key,
                    "scans" if scan else "docs",
                    typ,
                    lang,
                    f"ingest_{src}",
                    "scan-like" if scan else "text",
                    rel,
                    ext,
                    pages,
                    dst.stat().st_size / 1e6,
                    lang,
                    typ,
                ),
            )
            c.execute("update docs set path = ?, state = 'placed' where doc = ?", (rel, doc))
            m.commit()
            c.commit()
            out[typ] = out.get(typ, 0) + 1
    keep = {**man, **{d: p for d, p in c.execute("select doc, path from docs where state = 'placed'") if d in man}}
    tmp = EMB / "manifest.jsonl.new"
    with open(tmp, "w") as fh:
        fh.writelines(json.dumps({"id": d, "path": p}) + "\n" for d, p in sorted(keep.items()))
    os.replace(tmp, EMB / "manifest.jsonl")
    return out
