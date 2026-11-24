"""Pages for the gaps of the layout selection (dspages.ingest.select) by Google Lens visual search. Google blocks automated browsers, so the search runs as one script
in the page of the in-app browser (`agent` prints it and how to start it).

  queries      -> LENS/queue.csv, LENS/query/<name>.jpg (768 x 1024): the nearest page of every gap of `selection_gaps`, one per document
  seeds DIR..  -> appends the pages of the directories (e.g. generated hw pages, filled forms) as queries seed_<dir>_<file>.jpg to the queue
  serve        -> http://127.0.0.1:8790/save stores the visual matches of a query (LENS/save.jsonl) and hands out the next one
  worker       -> the first PER_SEED images of at least 1440 x 1024 of every query's matches, boxes counted (yolo26s) in parallel to the downloads,
                  stored as LENS/got/<hw|filled|none>/<sha12>.jpg (the document name of the corpus), LENS/got.csv (query, url, file, cls, hw, text);
                  dspages.ingest takes it from there
  agent        -> the page script and its start"""

import base64
import collections
import hashlib
import http.server
import json
import time
import urllib.parse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PER_SEED, PORT  # noqa: F401
from .paths import LAYOUTS, STORE

LENS = STORE / "lens"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"}
CLS = ("none", "filled", "hw")


def big(w, h):
    return max(w, h) >= 1440 and min(w, h) >= 1024


def queries(per_gap=1):
    """The per_gap nearest in-scope pages of every gap of `selection_gaps` (generated pages included), one page per document over all gaps,
    the nearest page of every gap first."""
    import sqlite3

    import torch

    from ..ingest import select as T
    from ..ingest.render import run_jobs

    P = T.pages()
    S = P[P.scope].reset_index(drop=True)
    with sqlite3.connect(f"file:{T.MANIFEST}?mode=ro", uri=True) as db:
        G = pd.read_sql("select gap, dist, hw_class, point from selection_gaps order by gap", db)
    X = torch.tensor(np.array([json.loads(p) for p in G.point]), dtype=torch.float32)
    _, nb = T.nearest(X, T.space(S.row.to_numpy()), 300)
    doc, at, used, rows = S.h.to_numpy(), [0] * len(G), set(), []
    for r in range(per_gap):
        for g, near in enumerate(nb.numpy()):
            while at[g] < len(near) and doc[near[at[g]]] in used:
                at[g] += 1
            assert at[g] < len(near), f"gap {g}: no unused document among its nearest pages"
            used.add(doc[near[at[g]]])
            rows.append((g, r, near[at[g]]))
    Q = S.iloc[[x[2] for x in rows]].reset_index(drop=True)
    Q["gap"], Q["r"] = [x[0] for x in rows], [x[1] for x in rows]
    Q["cls"], Q["gap_dist"] = G.hw_class.to_numpy()[Q.gap], G.dist.to_numpy()[Q.gap]
    Q["name"] = [f"{g:04d}_{r}_{c}_{h}_p{p}.jpg" for g, r, c, h, p in zip(Q.gap, Q.r, Q.cls, Q.h, Q.page)]
    (LENS / "query").mkdir(parents=True, exist_ok=True)
    J = {i: j for i, _, j in run_jobs([(str(LAYOUTS / p), [(i, int(g))]) for i, (p, g) in enumerate(zip(Q.path, Q.page))])}
    assert len(J) == len(Q), f"{len(Q) - len(J)} query pages could not be rendered"
    for i, nm in enumerate(Q.name):
        (LENS / "query" / nm).write_bytes(J[i])
    Q[["name", "gap", "r", "cls", "gap_dist", "h", "page", "lang", "generated"]].to_csv(LENS / "queue.csv", index=False)
    print(len(Q), "query pages ->", LENS / "queue.csv", Q.cls.value_counts().to_dict(), "generated", int(Q.generated.sum()))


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


STEP = r"""window.LENS=async(N)=>{const sl=ms=>fetch('http://127.0.0.1:%d/sleep?ms='+ms,{signal:AbortSignal.timeout(ms+20000)});
const parse=h=>{const s=new Set();for(const m of h.matchAll(/\["(https?:\/\/[^"]+?)",(\d+),(\d+)\]/gi))if(!/gstatic|google\./.test(m[1]))s.add(m[1]+'|'+m[3]+'x'+m[2]);return [...s]};
const save=async(g,d)=>await (await fetch('http://127.0.0.1:%d/save?g='+g+'&d='+encodeURIComponent(JSON.stringify(d)),{signal:AbortSignal.timeout(20000)})).json();
let j=await save('',[]),n=0,E=0;window.LENSERR=null;
try{while(j.g&&n<N){const bin=Uint8Array.from(atob(j.b),c=>c.charCodeAt(0));
 document.querySelectorAll('iframe[name=lensf],form[target=lensf]').forEach(e=>e.remove());
 const f=document.createElement('iframe');f.name='lensf';f.style.cssText='position:fixed;width:300px;height:300px;left:-999px';document.body.appendChild(f);
 const form=document.createElement('form');form.method='POST';form.enctype='multipart/form-data';form.target='lensf';form.action='https://lens.google.com/v3/upload?hl=en&re=df&st='+Date.now()+'&ep=gsbubb&vpw=860&vph=930';
 const inp=document.createElement('input');inp.type='file';inp.name='encoded_image';const dt=new DataTransfer();dt.items.add(new File([bin],'q.jpg',{type:'image/jpeg'}));inp.files=dt.files;form.appendChild(inp);
 const h=document.createElement('input');h.type='hidden';h.name='processed_image_dimensions';h.value='768,1024';form.appendChild(h);document.body.appendChild(form);form.submit();
 let loc='';for(let i=0;i<150&&!/vsrid=/.test(loc);i++){await sl(100);try{loc=f.contentWindow.location.href}catch(e){}}
 if(/\/sorry\//.test(loc)){window.LENSERR='CAPTCHA';break}
 let d=[];if(/vsrid=/.test(loc)){const u=new URL(loc);u.searchParams.set('udm','44');for(let i=0;i<3&&!d.length;i++){d=parse(await (await fetch(u.href,{signal:AbortSignal.timeout(20000)})).text());if(!d.length)await sl(1500)}}
 if(!d.length&&++E>=3){window.LENSERR='3 empty results in a row';break}if(d.length)E=0;
 window.LENSN=++n;j=await save(j.g,d);await sl(6000);if(n%%12===0)await sl(15000)}}catch(e){window.LENSERR='error: '+e}
window.LENSDONE=!j.g}""" % (PORT, PORT)

AGENT = """Google Lens uploads and matches of every query, in one page script (no agent): the image is posted to lens.google.com from a hidden iframe, the vsrid of its address gives the visual matches (fetch, udm=44), at once; about 9 s per query (paced: Google blocks 2 s and slows 5 s after ~200 queries).
In the in-app browser (mcp__Claude_Browser__*): navigate to https://www.google.com/?hl=en (on a consent banner click "Reject all" only), then
  javascript_tool:  %s ; window.P=LENS(1e9)      (the call times out after 45 s, the script goes on; window.LENSN counts, window.LENSDONE is true at the end, window.LENSERR names a stop: CAPTCHA or empty results)
On a CAPTCHA page or 3 empty results in a row it stops (LENSERR); solve the CAPTCHA by hand. The page must stay on google.com, a reload ends the script: run the line again. Stats: LENS/stats.txt."""


def serve():
    def queue():  # read again at every request: seeds can be appended while the server runs
        return pd.read_csv(LENS / "queue.csv").name.tolist()

    out = {}  # query -> time handed out: tabs working in parallel get different queries

    n, at = collections.Counter(), [0]  # saves counted so far; bytes of save.jsonl read

    def done():  # an empty result (an error page) is tried once more; only the new lines are read
        f = LENS / "save.jsonl"
        if f.exists():
            with open(f, "rb") as fh:
                fh.seek(at[0])
                for l in fh.read().splitlines(keepends=True):
                    if l.endswith(b"\n"):
                        r = json.loads(l)
                        n[r["g"]] += 1 if r["d"] else 0.5
                        at[0] += len(l)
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
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            if u.path == "/sleep":  # the page waits here: timers of a hidden browser pane are throttled to one tick a minute, requests are not
                time.sleep(int(q["ms"][0]) / 1000)
                self.send_response(200)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                return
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


def first_images(jobs, io, have):
    """(query, url) in match order -> [(sha12, query, url, jpeg)], at most PER_SEED new images per query; a failed url gives way to the next."""
    left, kept = collections.defaultdict(list), collections.defaultdict(list)
    for g, u in jobs:
        left[g].append(u)
    have = set(have)
    while True:
        batch = [(g, u) for g, us in left.items() for u in us[: PER_SEED - len(kept[g])]]
        if not batch:
            return [x for v in kept.values() for x in v]
        for g, u in batch:
            left[g].remove(u)
        for g, u, b in io.map(fetch, batch):
            k = hashlib.sha256(b).hexdigest()[:12] if b else None
            if b and f"{k}.jpg" not in have and len(kept[g]) < PER_SEED:
                have.add(f"{k}.jpg")
                kept[g].append((k, g, u, b))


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

    from ..paths import HWDET_WEIGHTS

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    m = YOLO(str(HWDET_WEIGHTS))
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


def worker():
    from ..ingest.select import hw_class

    for c in CLS:
        (LENS / "got" / c).mkdir(parents=True, exist_ok=True)
    log = LENS / "got.csv"
    L0 = pd.read_csv(log) if log.exists() else pd.DataFrame(columns=["query", "url"])
    seen, q = set(L0.url), set(L0["query"])
    S = [json.loads(l) for l in open(LENS / "save.jsonl")] if (LENS / "save.jsonl").exists() else []
    pos = 1 + max(
        (i for i, r in enumerate(S) if r["g"] in q), default=-1
    )  # after the last query already downloaded: earlier failures are not retried
    pending = []  # (images, detect futures) of the rounds being sorted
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
            jobs = list({u: (g, u) for g, u in reversed(jobs) if u not in seen}.values())[::-1]  # one job per url, match order
            seen |= {u for _, u in jobs}
            have = {p.name for c in CLS for p in (LENS / "got" / c).glob("*.jpg")} | {f"{x[0]}.jpg" for g, _ in pending for x in g}
            got = first_images(jobs, io, have)
            if got:  # sorted by the box counts in the cpu processes while the next images download
                parts = [p for p in np.array_split(np.arange(len(got)), 2) if len(p)]
                pending.append((got, [cpu.submit(detect, [got[i][3] for i in p]) for p in parts]))
            while pending and (len(pending) > 2 or all(f.done() for f in pending[0][1])):  # at most 3 rounds of images wait in memory
                got, fs = pending.pop(0)
                box = [x for f in fs for x in f.result()]
                rows = []
                for (k, g, u, b), (h, t) in zip(got, box):
                    c = CLS[int(hw_class(np.array([h]), np.array([t]))[0])]
                    (LENS / "got" / c / f"{k}.jpg").write_bytes(b)
                    rows.append(
                        {"query": g, "url": u, "file": f"{c}/{k}.jpg", "cls": c, "hw": h, "text": t, "t": time.time()}
                    )
                pd.DataFrame(rows).to_csv(log, mode="a", header=not log.exists(), index=False)
            if new or got or pending:
                L = pd.read_csv(log) if log.exists() else pd.DataFrame(columns=["query", "cls"])
                el = (S[-1]["t"] - S[0]["t"]) / 60 if len(S) > 1 else 0
                n = L.cls.value_counts().to_dict()
                (LENS / "stats.txt").write_text(
                    f"queries {len(S)} in {el:.0f} min; downloaded {len(L)}: {n}; per query {len(L) / max(len(S), 1):.1f}, "
                    f"per min hw {n.get('hw', 0) / max(el, 1e-9):.1f} filled {n.get('filled', 0) / max(el, 1e-9):.1f}\n"
                )
            time.sleep(0 if len(new) == 40 else 5 if pending else 20)


def agent():
    print(AGENT % STEP.replace(chr(10), " "))
