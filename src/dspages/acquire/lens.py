"""Handwritten pages and filled forms by Google Lens visual search, for the open hw / filled points of a ds_targets run (or, without a
run, the gaps and borders of the two classes in the ds_head space). Google blocks automated browsers, so the browser steps run in the in-app
browser, driven by a Haiku agent (`agent` prints its prompt) or by hand.

  queries RUN  -> LENS/queue.csv, LENS/query/<name>.jpg (768 x 1024): per open point of class hw / filled the nearest in-scope page of the class,
                  one per document (--n N instead: the N pages of both classes ranked by max(gap, border), gap = distance to the nearest selected
                  point, border = share of the other class among the 10 nearest pages)
  seeds DIR..  -> appends the pages of the directories (e.g. generated hw pages, filled forms) as queries seed_<dir>_<file>.jpg to the queue
  serve        -> http://127.0.0.1:8765/save stores the visual matches of a query (LENS/save.jsonl) and hands out the next one
  worker       -> images of at least 1440 x 1024 from the matches, boxes counted (yolo26s), stored as LENS/got/<hw|filled|none>/<sha12>.jpg
                  (the document name of the corpus), LENS/got.csv (query, url, file, cls, hw, text); dspages.ingest takes it from there
  worker --unsorted -> download only, to LENS/got/unsorted
  label push|fetch -> the box counts of got/unsorted on Kaggle (T4), then hw / filled / none as worker
  agent        -> the prompt of the browser agent"""

import base64
import collections
import hashlib
import http.server
import json
import sys
import time
import urllib.parse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PORT  # noqa: F401
from .paths import LAYOUTS, STORE, TOOLS

LENS = STORE / "lens"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"}
CLS = ("none", "filled", "hw")


def big(w, h):
    return max(w, h) >= 1440 and min(w, h) >= 1024


def tools():
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))


def queries(run=None, n=3000):
    tools()
    import ds_metric as DM
    import ds_targets as T
    import torch

    from ..ingest.render import run_jobs

    R = T.pages()
    Z = torch.from_numpy(np.load(T.OUT / "aux" / "Z.npz")["Z"].astype(np.float32))
    c = DM.hw_class(R.hw, R.text)
    rows = []
    if run:
        X = np.load(run / "out" / "targets.npz")
        cls = pd.read_csv(run / "targets.csv").hw.to_numpy()
        Xt = torch.from_numpy(X["Xt"].astype(np.float32))
        for k in (1, 2):
            ix = np.flatnonzero(c == k)
            d, j = torch.cdist(Xt[np.flatnonzero(cls == CLS[k])], Z[ix]).min(1)
            rows.append(
                R.iloc[ix[j.numpy()]]
                .assign(cls=CLS[k], gap=d.numpy(), border=0.0, score=-d.numpy())
                .sort_values("score", ascending=False)
                .drop_duplicates("h")
            )
    else:
        X = np.load(T.OUT / "n200k" / "out" / "targets.npz")
        P = Z[torch.from_numpy(X["pick"][X["from_page"]])]
        for k in (1, 2):
            ix = np.flatnonzero(c == k)
            gap = torch.cat(
                [torch.cdist(Z[ix[s : s + 4096]], P).min(1).values for s in range(0, len(ix), 4096)]
            ).numpy()
            nb = torch.cat(
                [
                    torch.cdist(Z[ix[s : s + 4096]], Z).topk(11, largest=False).indices[:, 1:]
                    for s in range(0, len(ix), 4096)
                ]
            ).numpy()
            rk = lambda v: pd.Series(v).rank(pct=True).to_numpy()
            D = R.iloc[ix].assign(
                cls=CLS[k], gap=gap, border=(c[nb] != k).mean(1), score=np.maximum(rk(gap), rk((c[nb] != k).mean(1)))
            )
            rows.append(D.sort_values("score", ascending=False).drop_duplicates("h").head(n // 2))
    Q = pd.concat(rows)
    Q["r"] = Q.groupby("cls").cumcount()
    Q = Q.sort_values(["r", "cls"]).reset_index(drop=True)  # hw and filled in turn, best first
    Q["name"] = [f"{i:05d}_{c}_{h}_p{p}.jpg" for i, (c, h, p) in enumerate(zip(Q.cls, Q.h, Q.page))]
    (LENS / "query").mkdir(parents=True, exist_ok=True)
    J = {
        i: j
        for i, _, j in run_jobs([(str(LAYOUTS / p), [(i, int(g))]) for i, (p, g) in enumerate(zip(Q.path, Q.page))])
    }
    for i, nm in enumerate(Q.name):
        if i in J:
            (LENS / "query" / nm).write_bytes(J[i])
    Q[Q.index.isin(J)][["name", "cls", "h", "page", "lang", "hw", "text", "gap", "border", "score"]].to_csv(
        LENS / "queue.csv", index=False
    )
    print(len(J), "query pages ->", LENS / "queue.csv", Q.cls.value_counts().to_dict())


def seeds(dirs):
    """Query pages from images of directories, stretched to 768 x 1024; appended to queue.csv (a query already there is kept)."""
    import cv2

    (LENS / "query").mkdir(parents=True, exist_ok=True)
    q = LENS / "queue.csv"
    Q = pd.read_csv(q) if q.exists() else pd.DataFrame(columns=["name", "cls"])
    rows = []
    for d in map(Path, dirs):
        for f in sorted(d.glob("*.jpg")):
            name = f"seed_{d.name}_{f.stem}.jpg"
            if name in set(Q.name):
                continue
            cv2.imwrite(
                str(LENS / "query" / name),
                cv2.resize(cv2.imread(str(f)), (768, 1024), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )
            rows.append(
                {
                    "name": name,
                    "cls": d.name,
                    "h": f.stem,
                    "lang": f.stem.split("_")[1] if f.stem.count("_") >= 2 else "en",
                }
            )
    pd.concat([Q, pd.DataFrame(rows)]).to_csv(q, index=False)
    print(len(rows), "seed queries appended ->", q)


STEP = r"""(async()=>{const sl=ms=>new Promise(r=>setTimeout(r,ms)),poll=async(f,to)=>{const t=Date.now();while(Date.now()-t<to){const v=f();if(v)return v;await sl(50)}},S=sessionStorage;
const u=new URL(location.href),vs=u.searchParams.get('vsrid');let d=[];
const get=()=>{const s=new Set();for(const m of document.documentElement.innerHTML.matchAll(/\["(https?:\/\/[^"]+?)",(\d+),(\d+)\]/gi))if(!/gstatic|google\./.test(m[1]))s.add(m[1]+'|'+m[3]+'x'+m[2]);return [...s]};
if(vs&&S.lensq&&vs!==S.lensvs){if(u.searchParams.get('udm')!=='44'){const a=await poll(()=>[...document.querySelectorAll('a')].find(x=>x.textContent.trim()==='Visual matches'),10000);if(a){a.click();await sl(20000);return 'vm'}}
S.lensvs=vs;await poll(()=>get().length,5000);d=get()}
else if(vs&&vs===S.lensvs&&S.lensup&&Date.now()-S.lensup<20000){await sl(20000);return 'wait'}
const j=await (await fetch('http://127.0.0.1:8765/save?g='+(S.lensq||'')+'&d='+encodeURIComponent(JSON.stringify(d)))).json();if(!j.g)return 'ALL DONE';
S.lensn=(+S.lensn||0)+1;if(S.lensn%12===0)await sl(10000);S.lensq=j.g;S.lensup=Date.now();window.scrollTo(0,0);(await poll(()=>document.querySelector('[aria-label="Search by image"]'),8000)).click();
const inp=await poll(()=>[...document.querySelectorAll('input[type=file]')].find(i=>/image\/jpeg/.test(i.accept)),8000);
const bin=Uint8Array.from(atob(j.b),c=>c.charCodeAt(0)),dt=new DataTransfer();dt.items.add(new File([bin],'q.jpg',{type:'image/jpeg'}));inp.files=dt.files;setTimeout(()=>inp.dispatchEvent(new Event('change',{bubbles:true})),0);return 'got '+d.length+', up '+j.g})()"""

AGENT = """Drive the in-app browser (mcp__Claude_Browser__*) through the Google Lens queries, until a result says ALL DONE. Do not read, summarise or explain pages.
1. navigate to https://www.google.com/?hl=en (once; on a consent banner click "Reject all" only).
2. Once, run with javascript_tool:  localStorage.s = %s ;
3. Then repeat in browser_batch (24 actions per batch): javascript_tool  eval(localStorage.s)
   A run on the All page opens Visual matches ('vm'); a run on Visual matches saves them and uploads the next query ('got <n>, up <query>'). 'wait', errors and "page navigated" notes are normal: go on.
4. On a CAPTCHA page stop and say CAPTCHA. When the tab is not on google.com, navigate to https://www.google.com/?hl=en and go on from 3.
Answer only with the number of queries done (stats: LENS/stats.txt)."""


def serve():
    def queue():  # read again at every request: seeds can be appended while the server runs
        return pd.read_csv(LENS / "queue.csv").name.tolist()

    out = {}  # query -> time handed out: tabs working in parallel get different queries

    def done():
        f = LENS / "save.jsonl"
        if not f.exists():
            return set()
        n = collections.Counter()  # an empty result (an error page) is tried once more
        for l in open(f):
            r = json.loads(l)
            n[r["g"]] += 1 if r["d"] else 0.5
        return {g for g, v in n.items() if v >= 1}

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_OPTIONS(self):
            self.send_response(204)
            for k, v in (
                ("Access-Control-Allow-Origin", "*"),
                ("Access-Control-Allow-Private-Network", "true"),
                ("Access-Control-Allow-Headers", "*"),
            ):
                self.send_header(k, v)
            self.end_headers()

        def do_GET(self):  # /save?g=<query>&d=<matches>: stores them, answers the next query {g, b: base64 jpeg}
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            g = q.get("g", [""])[0]
            if g not in ("", "null"):  # a tab without a query saves nothing
                with open(LENS / "save.jsonl", "a") as f:
                    f.write(json.dumps({"t": time.time(), "g": g, "d": json.loads(q["d"][0])}) + "\n")
            Q, d = queue(), done()
            out.pop(g, None)
            nxt = next((n for n in Q if n not in d and time.time() - out.get(n, 0) > 120), None)
            out[nxt] = time.time()
            b64 = base64.b64encode((LENS / "query" / nxt).read_bytes()).decode() if nxt else ""
            body = json.dumps({"g": nxt, "b": b64}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

    print(f"http://127.0.0.1:{PORT}/save", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()


def fetch(job):
    """(query, url) -> (query, url, jpeg bytes of an image of at least 1440 x 1024, else None)."""
    import cv2
    import httpx

    g, u = job
    try:
        i = cv2.imdecode(
            np.frombuffer(httpx.get(u, headers=UA, timeout=20, follow_redirects=True).content, np.uint8),
            cv2.IMREAD_COLOR,
        )
        if i is None or not big(i.shape[1], i.shape[0]):
            return g, u, None
        return g, u, cv2.imencode(".jpg", i, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    except Exception:
        return g, u, None


def detect(images):
    """jpeg bytes -> (hw, text) box counts of the 768 x 1024 page, as the corpus detection (yolo26s, conf 0.25)."""
    import os

    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):  # torch.set_num_threads alone leaves the OpenMP pool at all cores
        os.environ[k] = "1"
    os.nice(15)
    import cv2
    import torch
    from ultralytics import YOLO

    tools()
    import kaggle_topup as KT

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    m = YOLO(str(KT.WEIGHTS))
    out = []
    for b in images:
        c = (
            m.predict(
                cv2.resize(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), (768, 1024)),
                imgsz=1024,
                conf=0.25,
                verbose=False,
            )[0]
            .boxes.cls.int()
            .numpy()
        )
        out.append((int((c == 0).sum()), int((c == 1).sum())))
    return out


def worker(unsorted=False):
    """unsorted: no box detection, the images go to LENS/got/unsorted (cls unsorted) for labelling later."""
    tools()
    import ds_metric as DM

    for c in (*CLS, "unsorted"):
        (LENS / "got" / c).mkdir(parents=True, exist_ok=True)
    log = LENS / "got.csv"
    L0 = pd.read_csv(log) if log.exists() else pd.DataFrame(columns=["query", "url"])
    seen, q = set(L0.url), set(L0["query"])
    S = [json.loads(l) for l in open(LENS / "save.jsonl")] if (LENS / "save.jsonl").exists() else []
    pos = 1 + max(
        (i for i, r in enumerate(S) if r["g"] in q), default=-1
    )  # after the last query already downloaded: earlier failures are not retried
    with ThreadPoolExecutor(64) as io, ProcessPoolExecutor(2) as cpu:
        while True:
            S = [json.loads(l) for l in open(LENS / "save.jsonl")] if (LENS / "save.jsonl").exists() else []
            new = S[
                pos : pos + 40
            ]  # 40 queries per round: a restart re-reads every save, all its images at once ran out of memory
            pos += len(new)
            jobs = [
                (r["g"], x.rsplit("|", 1)[0])
                for r in new
                for x in r["d"]
                if big(*map(int, x.rsplit("|", 1)[1].split("x")))
            ]
            jobs = list({u: (g, u) for g, u in jobs if u not in seen}.values())  # one job per url
            seen |= {u for _, u in jobs}
            got = [r for r in io.map(fetch, jobs) if r[2]]
            have = {p.name for c in (*CLS, "unsorted") for p in (LENS / "got" / c).glob("*.jpg")}
            got = list(
                {hashlib.sha256(b).hexdigest()[:12]: (g, u, b) for g, u, b in got}.items()
            )  # one image per content
            got = [(k, g, u, b) for k, (g, u, b) in got if f"{k}.jpg" not in have]
            if got:
                parts = [p for p in np.array_split(np.arange(len(got)), 2) if len(p)]
                box = (
                    [(None, None)] * len(got)
                    if unsorted
                    else [x for r in cpu.map(detect, [[got[i][3] for i in p] for p in parts]) for x in r]
                )
                rows = []
                for (k, g, u, b), (h, t) in zip(got, box):
                    c = "unsorted" if unsorted else CLS[int(DM.hw_class([h], [t])[0])]
                    (LENS / "got" / c / f"{k}.jpg").write_bytes(b)
                    rows.append(
                        {"query": g, "url": u, "file": f"{c}/{k}.jpg", "cls": c, "hw": h, "text": t, "t": time.time()}
                    )
                pd.DataFrame(rows).to_csv(log, mode="a", header=not log.exists(), index=False)
            if new or got:
                L = pd.read_csv(log) if log.exists() else pd.DataFrame(columns=["query", "cls"])
                el = (S[-1]["t"] - S[0]["t"]) / 60 if len(S) > 1 else 0
                n = L.cls.value_counts().to_dict()
                (LENS / "stats.txt").write_text(
                    f"queries {len(S)} in {el:.0f} min; downloaded {len(L)}: {n}; per query {len(L) / max(len(S), 1):.1f}, "
                    f"per min hw {n.get('hw', 0) / max(el, 1e-9):.1f} filled {n.get('filled', 0) / max(el, 1e-9):.1f}\n"
                )
            time.sleep(0 if len(new) == 40 else 20)


LABEL_DS, LABEL_K = "pavel9860/lens-unsorted", "pavel9860/lens-label"
LABEL_KERNEL = r"""
import glob, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.175"], check=True)
import cv2, pandas as pd
from ultralytics import YOLO
m = YOLO(glob.glob("/kaggle/input/**/yolo26s-ds3k3250v3.pt", recursive=True)[0])
for z in glob.glob("/kaggle/input/**/*.zip", recursive=True):  # one zip: 13k single files upload too slowly
    subprocess.run(["unzip", "-q", "-o", z, "-d", "/kaggle/tmp/img"], check=True)
fs = sorted(glob.glob("/kaggle/tmp/img/*.jpg") + glob.glob("/kaggle/input/**/*.jpg", recursive=True))
rows = []
for a in range(0, len(fs), 32):
    b = fs[a : a + 32]
    for f, r in zip(b, m.predict([cv2.imread(f) for f in b], imgsz=1024, conf=0.25, verbose=False, batch=32)):
        c = r.boxes.cls.int().cpu().numpy()
        rows.append((f.rsplit("/", 1)[1], int((c == 0).sum()), int((c == 1).sum())))
    print(a, flush=True)
pd.DataFrame(rows, columns=["name", "hw", "text"]).to_csv("/kaggle/working/boxes.csv", index=False)
"""


def _small(f):
    import cv2

    cv2.imwrite(str(LENS / "label" / "ds" / f.name), cv2.resize(cv2.imread(str(f)), (768, 1024)))


def label(step):
    """push: got/unsorted at 768 x 1024 as a Kaggle dataset, the yolo26s box count kernel on a T4 (as detect);
    fetch: its boxes.csv -> hw / filled / none, files moved, got.csv rewritten."""
    import subprocess

    def kg(*a):
        subprocess.run([sys.executable, "-W", "ignore", "-m", "kaggle", *a], check=True, timeout=7200)

    W = LENS / "label"
    if step == "push":
        (W / "ds").mkdir(parents=True, exist_ok=True)
        for f in (W / "ds").glob("*.jpg"):
            f.unlink()
        with ProcessPoolExecutor(6) as p:
            list(p.map(_small, sorted((LENS / "got" / "unsorted").glob("*.jpg")), chunksize=64))
        (W / "ds" / "dataset-metadata.json").write_text(
            json.dumps({"title": LABEL_DS.split("/")[1], "id": LABEL_DS, "licenses": [{"name": "CC-BY-NC-SA-4.0"}]})
        )
        subprocess.run(
            ["zip", "-q", "-0", "-j", "-m", "-r", str(W / "ds" / "unsorted.zip"), *map(str, (W / "ds").glob("*.jpg"))],
            check=True,
        )

        def ready():
            st = [sys.executable, "-W", "ignore", "-m", "kaggle", "datasets", "status", LABEL_DS]
            return "ready" in subprocess.run(st, capture_output=True, text=True).stdout

        if ready():  # a later run: a new version of the dataset
            kg("datasets", "version", "-p", str(W / "ds"), "-m", "unsorted", "-q", "--delete-old-versions")
            time.sleep(60)
        else:
            kg("datasets", "create", "-p", str(W / "ds"), "-q")
        while not ready():  # the kernel gets no data while the dataset is processed
            time.sleep(30)
        (W / "k").mkdir(exist_ok=True)
        (W / "k" / "run.py").write_text(LABEL_KERNEL)
        (W / "k" / "kernel-metadata.json").write_text(
            json.dumps(
                {
                    "id": LABEL_K,
                    "title": LABEL_K.split("/")[1],
                    "code_file": "run.py",
                    "language": "python",
                    "kernel_type": "script",
                    "is_private": True,
                    "enable_gpu": True,
                    "enable_internet": True,
                    "dataset_sources": [LABEL_DS, "pavel9860/hwdet-yolo26s-weights"],
                    "machine_shape": "NvidiaTeslaT4",
                }
            )
        )
        kg("kernels", "push", "-p", str(W / "k"))
        return
    tools()
    import ds_metric as DM

    kg("kernels", "output", LABEL_K, "-p", str(W / "out"))
    B = pd.read_csv(W / "out" / "boxes.csv").set_index("name")
    log = LENS / "got.csv"
    L = pd.read_csv(log)
    n = 0
    for i in L.index[L.cls == "unsorted"]:
        k = L.file[i].split("/")[1]
        if k not in B.index:
            continue
        h, t = int(B.hw[k]), int(B.text[k])
        c = CLS[int(DM.hw_class([h], [t])[0])]
        (LENS / "got" / L.file[i]).rename(LENS / "got" / c / k)
        L.loc[i, ["file", "cls", "hw", "text"]] = [f"{c}/{k}", c, h, t]
        n += 1
    L.to_csv(log, index=False)
    print(n, "labelled;", L.cls.value_counts().to_dict())


def agent():
    print(AGENT % json.dumps(STEP))
