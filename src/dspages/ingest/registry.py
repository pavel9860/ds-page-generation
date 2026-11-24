"""The documents of an ingest: one row per file (sha256[:12] of the bytes = the name hash the corpus tables key on), its embedding-table id, kind
(pdf / img), pages picked, language. Doc ids are assigned once, above the largest id of the embedding table, and never change.
Sources: the kept downloads of dspages.acquire (acquired/pdf) and the Lens images (acquired/lens/got.csv, minus `excluded`)."""

import csv
import hashlib
import os
import re
import sqlite3
from pathlib import Path

import numpy as np
import pymupdf

from . import embstore
from .paths import ACQ, ACQ_DB, DB, EMB, LAYOUTS, LENS, MANIFEST_DB, WORK

SCHEMA = """
create table if not exists docs (key text primary key, kind text, path text, doc int unique, pages int, picked int, src text, origin text,
                                 lang text, lang_src text, lang_p real, state text default 'new');
create table if not exists pages (doc int, page int, shard text, primary key (doc, page));
create table if not exists excluded (file text primary key, why text);
"""


def db():
    WORK.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB, timeout=60)
    c.executescript(SCHEMA)
    return c


def sha12(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:12]


def corpus_hashes():
    with sqlite3.connect(f"file:{MANIFEST_DB}?mode=ro", uri=True) as m:
        return {h for (h,) in m.execute("select doc from plan")} | {
            h for (h,) in m.execute("select hash from src_urls")
        }


def exclude_dropped(snapshot, folders):
    """Images of the snapshot got.csv that are in none of the folders any more were dropped by hand: never ingested. -> number excluded."""
    here = {f for d in folders for f in os.listdir(d)}
    c = db()
    rows = [
        (r["file"], "dropped by hand from " + Path(snapshot).parent.name)
        for r in csv.DictReader(open(snapshot))
        if os.path.basename(r["file"]) not in here
    ]
    c.executemany("insert or ignore into excluded values (?,?)", rows)
    c.commit()
    return len(rows)


def pdf_sources():
    """(key, relative path, pages, url) of the kept downloads, and of the valid pdfs of acquired/pdf that no row of the download log knows (url None)."""
    with sqlite3.connect(f"file:{ACQ_DB}?mode=ro", uri=True) as a:
        rows = [
            (Path(f).stem, f"archive/acquired/{f}", n, u)
            for u, f, n in a.execute("select url, file, pages from got where status = 'ok' and file is not null")
        ]
        known = {f for (f,) in a.execute("select file from got where file is not null")}
    for f in sorted(os.listdir(ACQ / "pdf")) if (ACQ / "pdf").is_dir() else []:
        if f"pdf/{f}" in known:
            continue
        try:
            with pymupdf.open(ACQ / "pdf" / f) as doc:
                if 0 < doc.page_count <= 400:
                    rows.append((sha12(ACQ / "pdf" / f), f"archive/acquired/pdf/{f}", doc.page_count, None))
        except Exception:
            pass
    return rows


def folder_images(folders):
    """(key, relative path, 1, None) of the jpg / png files of loose folders (test downloads), linked into acquired/img/<sha12>.<ext>; a file inside
    Layouts (generated/) stays where it is, under its own path."""
    out = []
    for d in folders:
        for root, _, names in os.walk(d):
            for n in sorted(names):
                ext = os.path.splitext(n)[1].lower()
                if ext not in (".jpg", ".jpeg", ".png"):
                    continue
                k = sha12(Path(root) / n)
                if Path(root).resolve().is_relative_to(LAYOUTS.resolve()):
                    out.append((k, str((Path(root) / n).resolve().relative_to(LAYOUTS.resolve())), 1, None))
                    continue
                dst = ACQ / "img" / f"{k}{ext}"
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    os.link(Path(root) / n, dst)
                out.append((k, f"archive/acquired/img/{k}{ext}", 1, None))
    return out


def folder_pdfs(folders):
    """(key, relative path, pages, None) of the readable pdfs of folders inside Layouts; they stay where they are until `place`."""
    out = []
    for d in folders:
        for p in sorted(Path(d).rglob("*.pdf")):
            try:
                with pymupdf.open(p) as doc:
                    out.append((sha12(p), str(p.resolve().relative_to(LAYOUTS.resolve())), doc.page_count, None))
            except (pymupdf.FileDataError, pymupdf.EmptyFileError):
                print("unreadable, not registered:", p, flush=True)
    return out


def img_sources(c):
    """(key, relative path, 1, url) of the Lens images not excluded; the file is linked into acquired/img/<sha12>.jpg (one name per content)."""
    skip = {f for (f,) in c.execute("select file from excluded")}
    out = []
    for r in csv.DictReader(open(LENS / "got.csv")) if (LENS / "got.csv").exists() else []:
        if r["file"] in skip:
            continue
        src = LENS / "got" / r["file"]
        if not src.exists():
            continue
        k = sha12(src)
        dst = ACQ / "img" / f"{k}.jpg"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
        out.append((k, f"archive/acquired/img/{k}.jpg", 1, r["url"]))
    return out


def complete_pages(m):
    """(name hash, page) with embedding, hw_det and scan_pct rows: a page image named <hash>[_<lang>][_p<page>] of these needs nothing."""
    name = {d: Path(p).stem[:12] for d, p in embstore.manifest().items()}
    emb = {(name[d], p) for d, p in np.load(EMB / "ids.npy").tolist() if d in name}
    return emb & set(m.execute("select hash, page from hw_det")) & set(m.execute("select hash, page from scan_pct"))


def corpus_gaps(folders=(), pdfs=True):
    """(key, relative path, pages, lang) of the corpus files with no hw_det rows: plan documents, and pdf / jpg / png files of loose Layouts folders
    (pdfs=False: images only; an image whose page is complete is skipped)."""
    with sqlite3.connect(f"file:{MANIFEST_DB}?mode=ro", uri=True) as m:
        done = {h for (h,) in m.execute("select distinct hash from hw_det")}
        rows = m.execute("select doc, new_path, pages, lang from plan").fetchall()
        full = complete_pages(m) if folders else set()
    known = set(embstore.manifest().values())
    out = []
    for k, path, n, lg in rows:
        if path.startswith(("pdf/", "jpg/")) and os.path.exists(LAYOUTS / path) and k not in done:
            out.append((k if len(k) == 12 else sha12(LAYOUTS / path), path, n, lg))
    for d in folders:
        for root, _, names in os.walk(d):
            for f in sorted(names):
                if os.path.splitext(f)[1].lower() in ((".pdf",) if pdfs else ()) + (".jpg", ".jpeg", ".png"):
                    m = re.match(r"([0-9a-f]{12})(?:_[a-z]{2,3})?(?:_p(\d+))?\.", f)
                    if m and (m[1], int(m[2] or 0)) in full:
                        continue
                    p = Path(root) / f
                    rel = str(p.resolve().relative_to(LAYOUTS.resolve()))
                    if rel not in known:
                        out.append((sha12(p), rel, None, None))
    return [r for r in out if r[0] not in done]


def register_gaps(folders=(), pdfs=True):
    """Corpus files without detections -> docs (origin `corpus`, state `new`); place leaves them where they are. -> {kind: added}."""
    c = db()
    have = {k for (k,) in c.execute("select key from docs")}
    nxt = max(embstore.max_doc(), c.execute("select coalesce(max(doc), 0) from docs").fetchone()[0]) + 1
    added = {"pdf": 0, "img": 0}
    for k, path, n, lg in sorted(corpus_gaps(folders, pdfs), key=lambda r: r[:2]):
        if k in have:
            continue
        have.add(k)
        kind = "pdf" if path.lower().endswith(".pdf") else "img"
        if n is None:
            try:
                n = pymupdf.open(LAYOUTS / path).page_count if kind == "pdf" else 1
            except (pymupdf.FileDataError, pymupdf.EmptyFileError):
                n = 0  # broken file: select marks it unreadable
        c.execute(
            "insert into docs (key, kind, path, doc, pages, origin, lang, lang_src) values (?,?,?,?,?,?,?,?)",
            (k, kind, path, nxt, n, "corpus", lg, "plan" if lg else None),
        )
        nxt += 1
        added[kind] += 1
    c.commit()
    return added


def register(folders=(), acquired=True):
    """New documents -> docs (state `new`) with ids above the largest; a content the corpus or the registry has is skipped. -> {kind: added}.
    acquired=False: only the pdfs and images of the folders (not the acquire downloads and Lens images)."""
    c = db()
    have = {k for (k,) in c.execute("select key from docs")} | corpus_hashes()
    nxt = max(embstore.max_doc(), c.execute("select coalesce(max(doc), 0) from docs").fetchone()[0]) + 1
    added = {"pdf": 0, "img": 0}
    for kind, rows in (
        ("pdf", (pdf_sources() if acquired else []) + folder_pdfs(folders)),
        ("img", (img_sources(c) if acquired else []) + folder_images(folders)),
    ):
        for k, path, n, url in sorted(rows, key=lambda r: r[0]):
            if k in have:
                continue
            have.add(k)
            c.execute(
                "insert into docs (key, kind, path, doc, pages, src, origin) values (?,?,?,?,?,?,?)",
                (
                    k,
                    kind,
                    path,
                    nxt,
                    n,
                    url,
                    "acquire" if kind == "pdf" else "generated" if path.startswith("generated/") else "lens",
                ),
            )
            nxt += 1
            added[kind] += 1
    c.commit()
    return added
