"""Document type from the pages: a linear model on the SigLIP 2 embedding times gradient boosting on the layout features (dspages.hand.pagekind), the text / hw box
counts and the aspect ratio; a document takes the type most of its embedded pages get.
Labels: the hand-labelled pages of Labels/pagetype_labelled and page 0 of the clean folders (organize.clean_label, sheet_music, receipts). Flyers and certificates are
no classes, and sheet music and receipts are never predicted: those folders only grow by review."""

import os
import re
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pymupdf

from ..hand import pagekind as PK
from ..paths import ROOT, corpus_folder
from . import embstore
from .config import CLASSIFY_FOLDER_PAGES, CLASSIFY_FOLDS, CLASSIFY_WORKERS
from .paths import EMB, LAYOUTS, MANIFEST_DB

MODEL_FILE = Path(__file__).with_name("classifier.joblib")
LABELS = ROOT / "Labels" / "pagetype_labelled"
HAND = {
    "plain": "text",
    "formatted": "text",
    "poems": "text",
    "forms_blank": "forms",
    "forms_filled": "filled_forms",
    "handwritten": "handwritten",
    "scientific": "scientific_paper",
    "music": "sheet_music",
    "recieps": "receipts",
    "bureaucracy": "bureaucracy",
    "tables": "tables",
    "magazines": "magazines",
    "maps": "maps",
    "blueprints": "blueprints",
}
EXCLUDED = ("books", "generated", "flyers", "certificates")  # never training data
REVIEW_ONLY = ("sheet_music", "receipts")
HASH = re.compile(r"(?<![0-9a-f])[0-9a-f]{12}(?![0-9a-f])")
PAGE = re.compile(r"_p(\d+)\.[a-z]+$")


def page_features(job):
    """(path, page) -> layout features + aspect ratio; NaN for what the file does not have."""
    path, page = job
    try:
        with pymupdf.open(path) as doc:
            p = doc[min(page, len(doc) - 1)]
            f = PK.features(p) if path.lower().endswith(".pdf") else [np.nan] * len(PK.NAMES)
            return [*f, p.rect.width / p.rect.height]
    except Exception:
        return [np.nan] * (len(PK.NAMES) + 1)


def _matrix(rows, ids, boxes):
    """rows of the embedding table -> (normalised embeddings, features)."""
    E = np.load(EMB / "embeddings.npy", mmap_mode="r")
    Z = np.asarray(E[rows], np.float32)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    with ProcessPoolExecutor(CLASSIFY_WORKERS) as ex:
        F = np.array(list(ex.map(page_features, ids, chunksize=32)), np.float32)
    return Z, np.c_[F[:, :-1], boxes, F[:, -1:]]


def _boxes(pairs):
    with sqlite3.connect(f"file:{MANIFEST_DB}?mode=ro", uri=True) as m:
        got = {(d, p): (t, h) for d, p, t, h in m.execute("select doc, page, text, hw from hw_det")}
    return np.array([got.get(k, (np.nan, np.nan)) for k in pairs], np.float32)


def labelled_pages(rng):
    """-> (rows of the embedding table, labels, hand-labelled or not)."""
    man = {d: p for d, p in embstore.manifest().items() if corpus_folder(p) not in EXCLUDED}
    by_hash = {m.group(): d for d, p in man.items() if (m := HASH.search(os.path.basename(p)))}
    ids = np.load(EMB / "ids.npy")
    row = {(int(d), int(p)): i for i, (d, p) in enumerate(ids.tolist())}
    hand = {}
    for c, y in HAND.items():
        for f in (LABELS / c).glob("*"):
            m, g = HASH.search(f.name), PAGE.search(f.name)
            k = (by_hash.get(m.group()), int(g.group(1)) if g else 0) if m else None
            if k in row:
                hand[row[k]] = y
    with sqlite3.connect(f"file:{MANIFEST_DB}?mode=ro", uri=True) as m:
        clean = dict(m.execute("select new_path, clean_label from organize where clean_label is not null"))
    names = {"forms_clean": "forms", "tables_clean": "tables"}
    folder = {d: names[clean[p]] if p in clean else corpus_folder(p) for d, p in man.items() if p in clean or corpus_folder(p) in REVIEW_ONLY}
    first = np.flatnonzero((ids[:, 1] == 0) & np.isin(ids[:, 0], list(folder)))
    y = np.array([folder[int(d)] for d in ids[first, 0]])
    rows, labels = list(hand), list(hand.values())
    for c in np.unique(y):
        a = first[y == c]
        a = [int(i) for i in rng.choice(a, min(CLASSIFY_FOLDER_PAGES, len(a)), replace=False) if int(i) not in hand]
        rows += a
        labels += [str(c)] * len(a)
    return np.array(rows), np.array(labels), np.arange(len(rows)) < len(hand)


def _fit(Z, X, y):
    from sklearn.linear_model import SGDClassifier
    from sklearn.utils.class_weight import compute_sample_weight
    from xgboost import XGBClassifier

    lr = SGDClassifier(loss="log_loss", alpha=1e-5, class_weight="balanced", max_iter=30, n_jobs=-1, random_state=0).fit(Z, y)
    xg = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method="hist")
    return lr, xg.fit(X, y, sample_weight=compute_sample_weight("balanced", y))


def _log_p(lr, xg, Z, X):
    return np.log(lr.predict_proba(Z) + 1e-4) + np.log(xg.predict_proba(X) + 1e-4)


def train(seed=0):
    """Grouped cross-validation on the hand labels, then the model on all pages -> MODEL_FILE. -> held-out accuracy."""
    import joblib
    from sklearn.metrics import classification_report
    from sklearn.model_selection import StratifiedGroupKFold

    rows, labels, hand = labelled_pages(np.random.default_rng(seed))
    order = np.argsort(rows)
    rows, labels, hand = rows[order], labels[order], hand[order]
    ids, man = np.load(EMB / "ids.npy")[rows], embstore.manifest()
    Z, X = _matrix(rows, [(str(LAYOUTS / man[int(d)]), int(p)) for d, p in ids], _boxes([(int(d), int(p)) for d, p in ids]))
    classes = np.unique(labels)
    y = np.searchsorted(classes, labels)
    P = np.zeros((len(y), len(classes)))
    for tr, te in StratifiedGroupKFold(CLASSIFY_FOLDS, shuffle=True, random_state=seed).split(Z, y, ids[:, 0]):
        P[te] = _log_p(*_fit(Z[tr], X[tr], y[tr]), Z[te], X[te])
    pred = P.argmax(1)
    print(classification_report(y[hand], pred[hand], labels=range(len(classes)), target_names=classes, digits=3, zero_division=0))
    joblib.dump({"classes": classes, "models": _fit(Z, X, y)}, MODEL_FILE)
    return float((pred[hand] == y[hand]).mean())


def vote(pages):
    """Types of the pages of a document -> the most frequent one (the first in sorted order on a tie)."""
    names, n = np.unique(pages, return_counts=True)
    return str(names[n.argmax()])


def doc_types(docs):
    """{doc: relative path} -> {doc: type}, documents without embedded pages left out."""
    import joblib

    m = joblib.load(MODEL_FILE)
    classes = m["classes"]
    ids = np.load(EMB / "ids.npy")
    rows = np.flatnonzero(np.isin(ids[:, 0], list(docs)))
    if not len(rows):
        return {}
    pairs = [(int(d), int(p)) for d, p in ids[rows]]
    Z, X = _matrix(rows, [(str(LAYOUTS / docs[d]), p) for d, p in pairs], _boxes(pairs))
    L = _log_p(*m["models"], Z, X)
    L[:, np.isin(classes, REVIEW_ONLY)] = -np.inf
    by = {}
    for (d, _), t in zip(pairs, classes[L.argmax(1)]):
        by.setdefault(d, []).append(t)
    return {d: vote(t) for d, t in by.items()}
