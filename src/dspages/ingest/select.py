"""Layout selection: N real pages spread evenly over the 16-d page space, borders included (farthest-point sampling under caps).

Scope: a page of the corpus (pdf/, jpg/), an image (file or whole PDF page) at least MIN_PX on a side, page fill > PAGE_FILL, pic < PIC, not warped, not a copy of another page (cleaned_trace: warped, warped_doc, dup).
Space: head trained on the page kind labels and on the hw class of the box counts (HEAD, in the data folder Layouts/info/select).
Rules: at most CAPS pages per group; every language gets LANG_MIN pages first; a scan must be DIGITAL_BONUS x farther than a digital page to be taken before it.
Result: table `selection` of manifest.sqlite (pick order, path, page, groups).
Gaps: the GAPS points between neighbouring selected pages that lie farthest from every in-scope page, spread apart; what the corpus lacks most.
Table `selection_gaps`: distance to the nearest page, its 3 nearest pages, their type / language / hw class vote, the 16-d point.

Extension: `extend` takes EXTEND digital-born pages (a text layer, no handwriting yet, not selected) nearest to the gap points and to the border of the
selection (its pages with the largest 10-NN distance), PER_TARGET each, to be written by hand where the gap is large (moves a page far) or filled in where it is small (moves it little); the pages lie around the gap, so the edited page can land in it. Table `extension`.

python -m dspages.ingest.select head | pick [--n 100000] | pick --more --n 40000 [--scan-cap 4000] [--gen-cap 2000] | pick --n 100000 --gen-cap 10000 | pick --n 150000 --table pages_selection | gaps | extend"""

import argparse
import json
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .paths import INFO

HEAD = INFO / "select" / "head.pt"  # data (trained weights), not code
LABELS = INFO.parents[1] / "Labels" / "labelset"
EMB = INFO / "emb_out"
MANIFEST = INFO / "manifest.sqlite"
WORKERS = 6
MIN_PX = (1024, 1440)  # an image page (a file, or a PDF page that is one image): short side or long side at least (the sheet, 1024 x 1440)
PAGE_FILL, PIC, DIGITAL_BONUS = 0.6, 0.3, 1.6  # as the manifest check (config min_fill, max_image)
CORPUS_DIRS = ("pdf/", "jpg/")  # the corpus; archive/ (extra_pictures, distorted, _part.pdf ...) is not part of it
N = 100_000  # pages of the selection; the caps below are for 200 000 and scale with it
CAPS = {"scan": 20_000, "generated": 10_000, "hw": 20_000, "filled": 20_000}
LANG_MIN = 1000  # every language first gets this many pages (all it has when fewer)
DIM, BATCH, TAU, STEPS, ROUND = 16, 512, 0.1, 3000, 100
GAPS, GAP_POOL = 1000, 20_000
EXTEND, PER_TARGET, BORDER, DOC_MAX = 10_000, 5, 1000, 2
AROUND = 2.0  # pages within this multiple of the gap size count as around it
POOL = {"fill": ("forms",), "hw": ("text", "books")}  # edits by page type: filling moves a page less than writing it by hand
HW_NAMES = np.array(["none", "filled", "hw"])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def hw_class(hw, text):
    """0 none, 1 filled (hw > 2, text > 10), 2 hw (hw > 10, text < 5)."""
    return np.where((hw > 10) & (text < 5), 2, np.where((hw > 2) & (text > 10), 1, 0)).astype(np.int8)


def page_fill(s):
    """Filled share of the whole page: window fill x the part of the window on the page."""
    ox = np.clip(s.wx + s.ww, 0, 1) - np.clip(s.wx, 0, 1)
    oy = np.clip(s.wy + s.wh, 0, 1) - np.clip(s.wy, 0, 1)
    return s.fill * ox * oy


def big_enough(path, pages):
    """Per page: its image of at least MIN_PX (short, long) on either side, portrait or landscape. An image file: its size;
    a PDF page: the size of an image over (nearly) all of it (the PDF's records, nothing decoded), any size when it has none
    (rendered at the sheet's zoom)."""
    import fitz
    from PIL import Image

    ok = lambda size: sorted(size)[0] >= MIN_PX[0] or sorted(size)[1] >= MIN_PX[1]
    try:
        if not str(path).lower().endswith(".pdf"):
            with Image.open(path) as im:
                return [ok(im.size)] * len(pages)
        with fitz.open(path) as doc:
            out = []
            for pg in pages:
                p = doc[int(pg)]
                if all(ok(im[2:4]) for im in p.get_images()):  # every image large enough (0.3 ms): no placement needed
                    out.append(True)
                    continue
                area = p.rect.width * p.rect.height  # a small one: is it over the whole page (8 ms)
                out.append(all(ok((i["width"], i["height"])) for i in p.get_image_info() if fitz.Rect(i["bbox"]).get_area() >= 0.9 * area))
            return out
    except Exception as e:  # an unreadable file: its pages out, named
        log(f"size check: {path} left out: {type(e).__name__}: {e}")
        return [False] * len(pages)


def pages():
    """Every embedded page in embedding order: row, doc, page, path, h, type, lang, scan, generated, hw class, in scope."""
    ids = np.load(EMB / "ids.npy")
    P = pd.DataFrame({"row": np.arange(len(ids)), "doc": ids[:, 0], "page": ids[:, 1]})
    M = pd.DataFrame([json.loads(x) for x in open(EMB / "manifest.jsonl")]).rename(columns={"id": "doc"})
    M["h"] = M.path.map(lambda p: Path(p).name[:12])
    P = P.merge(M, on="doc", how="left", validate="m:1")
    if P.path.isna().any():  # embedded pages without a manifest path: left out, counted
        log(f"{int(P.path.isna().sum())} embedded pages without a manifest path left out")
        P = P[P.path.notna()]
    with sqlite3.connect(f"file:{MANIFEST}?mode=ro", uri=True) as db:
        plan = pd.read_sql("select doc h, type, lang, cls from plan", db).drop_duplicates("h").set_index("h")
        box = pd.read_sql("select doc, page, text, hw from hw_det", db)
        bad = pd.read_sql("select doc h, page, verdict from cleaned_trace where verdict in ('warped', 'warped_doc', 'dup')", db)
    s = pd.read_parquet(INFO / "scan_pct.parquet", columns=["doc", "page", "fill", "pic", "wx", "wy", "ww", "wh"])
    P = P.join(plan, on="h").merge(box, on=["doc", "page"], how="left").merge(s, on=["doc", "page"], how="left")
    if P.row.duplicated().any():  # a page repeated by the joined tables: its first row kept
        log(f"{int(P.row.duplicated().sum())} repeated page rows dropped")
        P = P.drop_duplicates("row")
    P = P.sort_values("row", ignore_index=True)
    P["lang"] = P.lang.fillna("unknown")
    P["type"] = P.type.fillna("_untyped")
    P["generated"] = P.path.str.startswith("jpg/generated/")
    P["scan"] = (~P.path.str.lower().str.endswith(".pdf") | P.cls.eq("scan-like") | P.cls.isna()) & ~P.generated  # generated: own cap
    P["hwc"] = hw_class(P.hw.fillna(0).to_numpy(), P.text.fillna(0).to_numpy())
    whole = set(bad.h[bad.verdict == "warped_doc"])
    warped = set(zip(bad.h[bad.verdict != "warped_doc"], bad.page[bad.verdict != "warped_doc"].fillna(-1).astype(int)))  # a warped page, a copy of another page (dup)
    P["warped"] = P.h.isin(whole).to_numpy() | np.array([k in warped for k in zip(P.h, P.page)])
    P["scope"] = (page_fill(P) > PAGE_FILL) & (P.pic < PIC) & ~P.warped & P.path.str.startswith(CORPUS_DIRS)  # no scan_pct data: NaN, out
    here = {p: (INFO.parent / p).exists() for p in P.path[P.scope].unique()}  # moved to archive/ since the embedding
    P["scope"] &= P.path.map(here).fillna(False).astype(bool)
    by = P[P.scope].groupby("path").page
    with ProcessPoolExecutor(WORKERS) as ex:  # image headers and PDF image records only (processes: fitz is not thread-safe)
        big = ex.map(big_enough, [INFO.parent / p for p, _ in by], [g.tolist() for _, g in by], chunksize=64)
        keep = {k: b for (p, g), bs in zip(by, big) for k, b in zip(zip([p] * len(g), g), bs)}
    P["scope"] &= np.array([keep.get(k, True) for k in zip(P.path, P.page)])
    S = P[P.scope].assign(jpg=~P.path.str.lower().str.endswith(".pdf")).sort_values(["jpg", "row"])
    P["scope"] = P.index.isin(S.index[~S.duplicated(["h", "page"])])  # a page once: its pdf, not a jpg render of it
    return P


def vectors(rows):
    """1536-d float32 vectors of the embedding rows."""
    E = np.load(EMB / "embeddings.npy", mmap_mode="r")
    o = np.argsort(rows)
    out = np.empty((len(rows), E.shape[1]), np.float32)
    out[o] = E[rows[o]].astype(np.float32)
    return out


def labelled(P):
    """(vectors, class, document) of the hand-labelled pages: corpus vector when the page is embedded, else the labelset run's."""
    L = pd.read_parquet(LABELS / "items_v2.parquet")
    L = L[~L.cls.isin(["images", "pages_photo"])].reset_index(drop=True)
    at = {k: r for k, r in zip(zip(P.h, P.page), P.row)}
    rows = np.array([at.get(k, -1) for k in zip(L.h, L.page)])
    X = np.full((len(L), 1536), np.nan, np.float32)
    X[rows >= 0] = vectors(rows[rows >= 0])
    for f in sorted(LABELS.glob("out*/**/ids.npy")):
        keys, V = np.load(f)[:, 0], np.load(f.parent / "embeddings.npy", mmap_mode="r")
        pos = {int(k): i for i, k in enumerate(keys)}
        for i in np.flatnonzero(np.isnan(X[:, 0]) & L.k.notna().to_numpy()):
            if int(L.k[i]) in pos:
                X[i] = V[pos[int(L.k[i])]].astype(np.float32)
    ok = ~np.isnan(X[:, 0])
    doc = L.h.fillna(L.path.map(lambda p: Path(p).stem)).astype(str)  # labelled files outside the corpus have no hash
    return X[ok], L.cls.to_numpy()[ok], doc.to_numpy()[ok]


def net():
    return nn.Sequential(nn.Linear(1536, 512), nn.GELU(), nn.Linear(512, DIM))


def supcon(z, y):
    s = z @ z.T / TAU - torch.eye(len(z)) * 1e9
    pos = (y[:, None] == y[None]).float() - torch.eye(len(z))
    lp = s - torch.logsumexp(s, 1, keepdim=True)
    return -((lp * pos).sum(1) / pos.sum(1).clamp(min=1)).mean()


def knn_accuracy(Zq, yq, Zr, yr, k=10):
    """Balanced 10-NN accuracy of the query pages."""
    nb = torch.cat([torch.cdist(Zq[a : a + 2048], Zr).topk(k, largest=False).indices for a in range(0, len(Zq), 2048)])
    pred = torch.mode(yr[nb], 1).values
    return float(np.mean([(pred[yq == c] == c).float().mean().item() for c in yq.unique()]))


def cmd_head(_):
    """Two supervised contrastive losses on one output (page kind, hw class), spread loss on the pages with handwriting."""
    torch.manual_seed(0)
    g = np.random.default_rng(0)
    P = pages()
    S = P[P.scope]
    xk, ck, dk = labelled(P)
    names = sorted(set(ck))
    yk = np.array([names.index(c) for c in ck])
    hold = np.isin(dk, g.choice(np.unique(dk), len(np.unique(dk)) // 10, replace=False))
    docs = S.doc.unique()
    held = S.doc.isin(g.choice(docs, len(docs) // 10, replace=False)).to_numpy()
    yh = S.hwc.to_numpy()
    tr = np.flatnonzero(~held)
    keep = np.concatenate([tr[yh[tr] > 0], g.choice(tr[yh[tr] == 0], 60_000, replace=False)])
    log(f"{len(xk)} labelled pages, {len(names)} kinds; hw training pages {np.bincount(yh[keep]).tolist()}")
    eh, yh_ = torch.from_numpy(vectors(S.row.to_numpy()[keep])), torch.from_numpy(yh[keep]).long()
    ek, yk_ = torch.from_numpy(xk), torch.from_numpy(yk)
    by_k = [np.flatnonzero(~hold & (yk == c)) for c in range(len(names))]
    by_h = [np.flatnonzero(yh_.numpy() == c) for c in range(3)]
    draw = lambda groups: np.concatenate([g.choice(x, BATCH // len(groups), replace=len(x) < BATCH // len(groups)) for x in groups if len(x)])
    model = net()
    f = lambda x: F.normalize(model(x), dim=1)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=STEPS)
    for s in range(STEPS):
        bk, bh = draw(by_k), draw(by_h)
        zh = f(eh[bh])
        w = zh[yh_[bh] > 0]
        loss = supcon(f(ek[bk]), yk_[bk]) + supcon(zh, yh_[bh]) + torch.pdist(w).pow(2).mul(-2).exp().mean().log()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if s % 500 == 0:
            log(f"step {s} loss {float(loss):.3f}")
    model.eval()
    with torch.no_grad():
        zk = f(ek)
        h = torch.from_numpy(hold)
        q = np.concatenate([g.choice(np.flatnonzero(held), 20_000, replace=False), np.flatnonzero(held & (yh > 0))])
        zq = f(torch.from_numpy(vectors(S.row.to_numpy()[q])))
        log(f"held out, balanced 10-NN accuracy: kind {knn_accuracy(zk[h], yk_[h], zk[~h], yk_[~h]):.3f}, "
            f"hw {knn_accuracy(zq, torch.from_numpy(yh[q]).long(), f(eh), yh_):.3f}")
    torch.save(model.state_dict(), HEAD)
    log("saved", HEAD)


def space(rows):
    """Unit 16-d vectors of the embedding rows."""
    model = net()
    model.load_state_dict(torch.load(HEAD, map_location="cpu"))
    Z = []
    with torch.no_grad():
        for a in range(0, len(rows), 50_000):
            Z.append(F.normalize(model(torch.from_numpy(vectors(rows[a : a + 50_000]))), dim=1))
    return torch.cat(Z)


def groups(S, n):
    """(group of every page per rule, cap per group) with the caps scaled to n."""
    share = n / 200_000
    lang, names = pd.factorize(S.lang)
    return {
        "scan": (S.scan.to_numpy().astype(int) - 1, [round(CAPS["scan"] * share)]),
        "generated": (S.generated.to_numpy().astype(int) - 1, [round(CAPS["generated"] * share)]),
        "hw": ((S.hwc.to_numpy() == 2).astype(int) - 1, [round(CAPS["hw"] * share)]),
        "filled": ((S.hwc.to_numpy() == 1).astype(int) - 1, [round(CAPS["filled"] * share)]),
        "lang": (lang, [n] * len(names)),
    }


def seed_dist(Z, seed, zc=256, xc=4096):
    """Squared distance of every unit row of Z to its nearest seed row: 2 - 2 max cos, in tiles that stay in the cache (256 x 4096: 5x faster than 4096 x 8192)."""
    X = Z[torch.from_numpy(seed)].T.contiguous()
    out = torch.empty(len(Z))
    for a in range(0, len(Z), zc):
        q, m = Z[a : a + zc], torch.full((min(zc, len(Z) - a),), -2.0)
        for c in range(0, X.shape[1], xc):
            torch.maximum(m, (q @ X[:, c : c + xc]).amax(1), out=m)
        out[a : a + zc] = m
    return (2 - 2 * out).clamp_(min=0)


def farthest(Z, scan, rules, n, lang_min, seed=None):
    """Pick order: each round takes the pages farthest from the set (scans count DIGITAL_BONUS x nearer); a full group leaves the pool.
    First the languages are held to lang_min until no page is left; then languages are free and picking goes on from the same set.
    seed: rows already chosen (not picked again, not counted in the caps): the picks fill the space around them, sparsest first."""
    weight = torch.where(torch.from_numpy(scan), torch.tensor(1 / DIGITAL_BONUS**2), torch.tensor(1.0))
    alive = torch.ones(len(Z), dtype=torch.bool)
    names = list(rules)
    G = np.stack([rules[k][0] for k in names])  # (rules, pages) group of every page per rule, -1: none
    count = [np.zeros(len(rules[k][1]), int) for k in names]
    lang_cap = list(rules["lang"][1])
    caps = [np.array(rules[k][1]) for k in names]
    li = names.index("lang")
    floor = lang_min > 0
    if floor:
        caps[li] = np.full(len(lang_cap), lang_min)

    def block():  # pages of full groups leave the pool
        for r in range(len(names)):
            full = np.flatnonzero(count[r] >= caps[r])
            if len(full):
                alive.logical_and_(torch.from_numpy(~np.isin(G[r], full)))

    if seed is not None and len(seed):
        d = seed_dist(Z, seed)
        alive[torch.from_numpy(seed)] = False
        first = int((d * weight).where(alive, torch.tensor(-1.0)).argmax())
    else:
        d = torch.full((len(Z),), float("inf"))
        first = int(((Z - Z.mean(0)) ** 2).sum(1).argmin())
    pick, new, t0, nxt = [], [first], time.time(), 10_000
    while True:
        pick += new
        alive[new] = False
        gn = G[:, new]
        for r in range(len(names)):
            ok = gn[r] >= 0
            np.add.at(count[r], gn[r][ok], 1)
            if ok.any() and (count[r][gn[r][ok]] >= caps[r][gn[r][ok]]).any():
                full = np.unique(gn[r][ok][count[r][gn[r][ok]] >= caps[r][gn[r][ok]]])
                alive.logical_and_(torch.from_numpy(~np.isin(G[r], full)))
        if floor and not alive.any():
            floor, caps[li] = False, np.array(lang_cap)
            log(f"language minimum done: {len(pick)} pages")
            alive.fill_(True)
            alive[pick] = False
            if seed is not None:
                alive[torch.from_numpy(seed)] = False
            block()
        if len(pick) >= n or not alive.any():
            return np.array(pick)
        torch.minimum(d, (2 - 2 * (Z @ Z[new].T).amax(1)).clamp_(min=0), out=d)  # one pass: the largest cosine, not a distance matrix
        key = (d * weight).where(alive, torch.tensor(-1.0))
        kv, cand = key.topk(min(4 * ROUND, len(Z)))
        cand, kv = cand.numpy(), kv.numpy()
        zc_ = Z[cand]
        pair = (2 - 2 * zc_ @ zc_.T).numpy()  # distances between the candidates, once per round
        dc, gc = d[cand].numpy(), G[:, cand]
        seen = [np.zeros_like(c) for c in count]
        take = []
        for i in range(len(cand)):
            if kv[i] < 0 or len(take) == ROUND or len(pick) + len(take) == n:
                break
            g = gc[:, i]
            if all(g[r] < 0 or count[r][g[r]] + seen[r][g[r]] < caps[r][g[r]] for r in range(len(names))) and (
                not take or pair[i, take].min() >= dc[i]
            ):
                take.append(i)
                for r in range(len(names)):
                    if g[r] >= 0:
                        seen[r][g[r]] += 1
        new = cand[take].tolist()
        if len(pick) >= nxt:
            nxt += 10_000
            log(f"{len(pick)} picked, spacing {float(d[alive].max()) ** 0.5:.4f}, {int(time.time() - t0)} s")
        if not new:
            log(f"no page can be taken in this round: {len(pick)} picked")
            return np.array(pick)


def nearest(Q, R, k):
    """(squared distances, rows) of the k nearest unit rows of R for every unit row of Q."""
    out = [(2 - 2 * Q[a : a + 2048] @ R.T).clamp_(min=0).topk(k, largest=False) for a in range(0, len(Q), 2048)]
    return torch.cat([x.values for x in out]), torch.cat([x.indices for x in out])


def vote(v):
    return pd.Series(v).value_counts().index[0]


def cmd_gaps(_):
    P = pages()
    S = P[P.scope].reset_index(drop=True)
    Z = space(S.row.to_numpy())
    with sqlite3.connect(f"file:{MANIFEST}?mode=ro", uri=True) as db:
        R = pd.read_sql("select doc, page from selection", db)
    at = pd.Series(S.index, index=pd.MultiIndex.from_frame(S[["doc", "page"]]))
    X = Z[at.reindex(pd.MultiIndex.from_frame(R)).dropna().astype(int).to_numpy()]  # selected pages judged warped since are out of scope
    _, nb = nearest(X, X, 11)
    g = torch.Generator().manual_seed(0)
    other = nb[torch.arange(len(X)), torch.randint(1, 11, (len(X),), generator=g)]
    C = F.normalize(X + torch.rand(len(X), 1, generator=g) * (X[other] - X), dim=1)
    far = nearest(C, X, 1)[0][:, 0].topk(GAP_POOL).indices
    C = C[far]
    d = nearest(C, Z, 1)[0][:, 0]
    log(f"{len(C)} candidates, distance to the nearest page: median {d.median().sqrt():.4f}, max {d.max().sqrt():.4f}")
    first, pick = d.clone(), []
    for _ in range(GAPS):
        j = int(d.argmax())
        pick.append(j)
        d = torch.minimum(d, (2 - 2 * C @ C[j]).clamp_(min=0))
    G = C[pick]
    _, nb = nearest(G, Z, 10)
    rows = []
    for i, ii in enumerate(nb.numpy()):
        N = S.iloc[ii]
        rows.append({"gap": i, "dist": float(first[pick[i]].sqrt()), "type": vote(N.type), "lang": vote(N.lang),
                     "hw_class": HW_NAMES[vote(N.hwc)], "scan_share": float(N.scan.mean()),
                     **{f"near{k + 1}": f"{N.path.iat[k]} p{N.page.iat[k]}" for k in range(3)},
                     "point": json.dumps(np.round(G[i].numpy(), 5).tolist())})
    T = pd.DataFrame(rows)
    with sqlite3.connect(MANIFEST) as db:
        T.to_sql("selection_gaps", db, if_exists="replace", index=False)
    log(f"{len(T)} gaps -> selection_gaps; distance max {T.dist.max():.4f}, median {T.dist.median():.4f}, min {T.dist.min():.4f}")
    for c in ("type", "hw_class"):
        log(c, T[c].value_counts().to_dict())
    log("lang", T.lang.value_counts().head(12).to_dict())


def cmd_pick(a):
    P = pages()
    S = P[P.scope].reset_index(drop=True)
    log(f"{len(P)} embedded pages, {len(S)} in scope")
    Z = space(S.row.to_numpy())
    rules, seed, lang_min = groups(S, a.n), None, max(1, round(LANG_MIN * a.n / 200_000))
    if a.more:  # pages added to the selection: seeded with it, caps on the new pages only, no language minimum (the selection gave it)
        with sqlite3.connect(f"file:{MANIFEST}?mode=ro", uri=True) as db:
            R0 = pd.read_sql("select doc, page from selection", db)
        at = pd.Series(S.index, index=pd.MultiIndex.from_frame(S[["doc", "page"]]))
        seed = at.reindex(pd.MultiIndex.from_frame(R0)).dropna().astype(int).to_numpy()
        rules["scan"][1][0], rules["generated"][1][0], lang_min = a.scan_cap or 4000, a.gen_cap or 2000, 0
        log(f"seeded with {len(seed)} of {len(R0)} selected pages (the rest left the scope); caps {[(k, c[0]) for k, (_, c) in rules.items() if k != 'lang']}")
    if not a.more and a.gen_cap:
        rules["generated"][1][0] = a.gen_cap
    if not a.more and a.scan_cap:
        rules["scan"][1][0] = a.scan_cap
    o = farthest(Z, S.scan.to_numpy(), rules, a.n, lang_min, seed)
    if len(o) < a.n:
        log(f"only {len(o)} of {a.n} pages can be taken under the caps: {len(o)} written")
    R = S.iloc[o][["doc", "page", "path", "h", "type", "lang", "scan", "generated", "fill", "pic"]].reset_index(drop=True)
    R.insert(0, "pick", np.arange(len(R)))
    R["hw_class"] = HW_NAMES[S.hwc.to_numpy()[o]]
    table = "selection_more" if a.more else a.table
    with sqlite3.connect(MANIFEST) as db:
        R.to_sql(table, db, if_exists="replace", index=False)
    log(f"{len(R)} pages -> {table}")
    for c in ("scan", "generated", "hw_class", "type"):
        log(c, R[c].value_counts().to_dict())
    log("lang", R.lang.value_counts().head(12).to_dict(), "languages", R.lang.nunique())
    have, want = R.lang.value_counts(), S.lang.value_counts().clip(upper=round(LANG_MIN * a.n / 200_000))
    short = (want - have.reindex(want.index).fillna(0)).astype(int)
    log("languages below the minimum:", short[short > 0].to_dict())
    q = torch.from_numpy(np.random.default_rng(0).choice(len(S), 20_000, replace=False))
    for name, X in (("set", Z[o]),) if seed is None else (("selection", Z[seed]), ("selection + more", Z[np.concatenate([seed, o])])):
        near = torch.cat([(2 - 2 * Z[q[a : a + 2048]] @ X.T).clamp(min=0).min(1).values for a in range(0, len(q), 2048)]).sqrt()
        log(f"distance of a scope page to the {name}: median {near.median():.4f}, p99 {near.quantile(0.99):.4f}, max {near.max():.4f}")


def cmd_extend(_):
    P = pages()
    S = P[P.scope].reset_index(drop=True)
    Z = space(S.row.to_numpy())
    with sqlite3.connect(f"file:{MANIFEST}?mode=ro", uri=True) as db:
        R = pd.read_sql("select doc, page from selection", db)
        G = pd.read_sql("select point, dist from selection_gaps", db)
    key = pd.MultiIndex.from_frame(S[["doc", "page"]])
    chosen = key.isin(pd.MultiIndex.from_frame(R))
    X = Z[np.flatnonzero(chosen)]
    d10 = nearest(X, X, 11)[0][:, -1].sqrt()
    top = d10.topk(BORDER).indices
    edge = X[top]
    T = torch.cat([torch.tensor([json.loads(x) for x in G.point], dtype=torch.float32), edge])
    reach = torch.cat([torch.tensor(G.dist.to_numpy(), dtype=torch.float32), d10[top]])  # gap size (a border page: its 10-NN distance)
    small = reach < reach.median()
    kind = np.array(["gap"] * len(G) + ["border"] * len(edge))
    digital = ~S.scan & ~S.generated & S.path.str.lower().str.endswith(".pdf") & (S.hwc == 0) & ~chosen & (S.text.fillna(0) >= 3)
    log(f"{len(T)} targets, gap size median {float(reach.median()):.4f}; digital candidates {int(digital.sum())}")
    used, docs, out = set(), {}, []
    for edit, types in POOL.items():
        mine = np.flatnonzero(digital & S.type.isin(types))
        tg = np.flatnonzero((small if edit == "fill" else ~small).numpy())
        D, I = nearest(T[tg], Z[mine], 300)
        for t in np.random.default_rng(0).permutation(len(tg)):
            # the pages around the gap (within REACH x its size), spread over its sides: farthest-first from each other, so the edit can land in it
            near = [c for c in range(300) if D[t, c].sqrt() <= AROUND * reach[tg[t]] and mine[I[t, c]] not in used and docs.get(S.doc[mine[I[t, c]]], 0) < DOC_MAX]
            near += [c for c in range(300) if c not in near and mine[I[t, c]] not in used and docs.get(S.doc[mine[I[t, c]]], 0) < DOC_MAX][: max(0, PER_TARGET - len(near))]
            if not near:
                continue
            V = Z[mine[I[t, near]]]
            take = [0]
            while len(take) < min(PER_TARGET, len(near)):
                take.append(int((2 - 2 * V @ V[take].T).clamp(min=0).min(1).values.argmax()))
            for c in take:
                j = mine[I[t, near[c]]]
                used.add(j)
                docs[S.doc[j]] = docs.get(S.doc[j], 0) + 1
                out.append((j, edit, tg[t], float(D[t, near[c]].sqrt())))
    o = pd.DataFrame(out, columns=["j", "edit", "target", "dist"])
    o = o.sample(frac=1, random_state=0).head(EXTEND)
    E = S.iloc[o.j][["doc", "page", "path", "h", "type", "lang"]].reset_index(drop=True)
    E["edit"], E["target"], E["target_kind"], E["dist"] = o.edit.to_numpy(), o.target.to_numpy(), kind[o.target.to_numpy()], o.dist.to_numpy()
    with sqlite3.connect(MANIFEST) as db:
        E.to_sql("extension", db, if_exists="replace", index=False)
    log(f"{len(E)} pages -> extension; dist median {E.dist.median():.4f}, max {E.dist.max():.4f}")
    for c in ("edit", "target_kind", "type"):
        log(c, E[c].value_counts().to_dict())
    log("lang", E.lang.value_counts().head(12).to_dict(), "languages", E.lang.nunique())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["head", "pick", "gaps", "extend"])
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--table", default="pages_selection", help="pick: the table written (tools/build_ds.py TABLE reads it)")
    ap.add_argument("--more", action="store_true", help="pick: --n pages added to `selection` (not in it) -> table selection_more")
    ap.add_argument("--scan-cap", type=int, help="pick: scans at most (default: CAPS scaled to --n; --more: 4000 among the new pages)")
    ap.add_argument("--gen-cap", type=int, help="pick: generated pages at most (default: CAPS scaled to --n; --more: 2000 among the new pages)")
    args = ap.parse_args()
    {"head": cmd_head, "pick": cmd_pick, "gaps": cmd_gaps, "extend": cmd_extend}[args.cmd](args)
