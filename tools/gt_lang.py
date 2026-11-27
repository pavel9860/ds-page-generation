"""Language labels of digital-born PDFs checked by Google Translate's own language detection (sl=auto): the text of 2 pages per document, read by the
full PDF reader (rare.page_blocks: legacy fonts decoded), sent to Google, the detected source language is the document's `gt`. Rare languages that the
corpus labelled `en` (or another big language) show up as a different `gt`.

  python tools/gt_lang.py run --scope selected|rest [--limit N] [--workers 12]   # table `lang_gt` of manifest.sqlite (resumes by doc)
  python tools/gt_lang.py apply [--scope selected|rest]                           # plan.lang / selection.lang := gt where it differs (lang_source 'google')
  python tools/gt_lang.py report                                                  # old -> gt counts
scope selected: the pdf pages of `selection` (not scans, not generated), the 2 first picked pages of each doc. rest: the other pdf docs of `plan`, the
first 2 pages with text."""

import argparse
import sqlite3
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dspages.hand import corpus, rare  # noqa: E402
from dspages.ingest.paths import MANIFEST_DB  # noqa: E402

PAGES, EXTRA, CHARS, MIN_CHARS, SCAN_PAGES = 2, 3, 2500, 40, 12
SKIP = "('handwritten', 'sheet_music')"  # no language labelling for these
ISO = {"zh-CN": "zh", "zh-TW": "zh", "iw": "he", "jw": "jv", "fil": "tl"}  # Google's codes in the corpus code space


DETECTED = """const t=[...document.querySelectorAll('[role=tab][aria-selected=true]')].map(e=>e.innerText).find(x=>x.includes(' - Detected')); return t?t.split(' - Detected')[0]:'';"""
NAMES = """const m={}; for(const e of document.querySelectorAll('[data-language-code]')){const n=e.innerText.split('\\n')[0].replace(/^(checkhistory|check|history)/,'').trim(); if(n&&e.dataset.languageCode!='auto') m[n]=e.dataset.languageCode;} return m;"""


def detect(text):
    """Google Translate's detected source language of the text: the web page in the headless Chrome of this process (seed_texts._google loads it, sl=auto,
    tl=en); the text is set and the page's 'German - Detected' tab read back as a code as soon as it shows (no wait for the translation to settle).
    Fails loud when Google gives no detection (an error page, blocked)."""
    import time

    import gt_run as R
    import seed_texts as ST  # puts tools/multilang/translation on the path

    if "d" not in ST._driver and not ST._google("Hello.", "en", "auto"):
        raise RuntimeError("Google Translate gave no answer: blocked or down")
    d = ST._driver["d"]
    name = ""
    for _ in range(2):  # no detection: the page is loaded again, one more try
        d.execute_script(R.SET, "")
        t0 = time.time()
        while d.execute_script(DETECTED) and time.time() - t0 < 5:  # the last text's detection gone
            time.sleep(0.05)
        d.execute_script(R.SET, text)
        t0 = time.time()
        while not name and time.time() - t0 < 20:
            time.sleep(0.05)
            name = d.execute_script(DETECTED)
        if name:
            break
        d.get("https://translate.google.com/?sl=auto&tl=en&op=translate")
        time.sleep(3)
    if "names" not in ST._driver:
        ST._driver["names"] = d.execute_script(NAMES)
    if name not in ST._driver["names"]:
        raise RuntimeError(f"detected language not read ({name!r}): blocked or down")
    g = ST._driver["names"][name]
    return ISO.get(g, g)


def page_text(path, page, lang):
    bl, _ = rare.page_blocks(path, page, lang)
    return " ".join(" ".join(b[1] for b in bl).split())[:CHARS] if bl else ""


def one(job):
    """(doc, old, [(page, chars, gt)]) of a document: the pages in order until PAGES of them have text."""
    doc, rel, old, pages = job
    path = str(corpus.resolve(rel))
    got = []
    for p in pages:
        try:
            t = page_text(path, p, old)
        except LookupError:  # text drawn as paths, no readable layer: not digital text
            continue
        except Exception as e:
            raise RuntimeError(f"{doc} {rel} p{p}: {e!r}") from e
        if len(t) >= MIN_CHARS:
            try:
                got.append((p, len(t), detect(t)))
            except Exception as e:
                raise RuntimeError(f"{doc} {rel} p{p}: {e!r}") from e
        if len(got) == PAGES and len({g for _, _, g in got}) == 1:
            break
        if len(got) == PAGES + EXTRA:  # the first 2 pages disagree: 3 more
            break
    return doc, rel, old, got


def con():
    c = sqlite3.connect(MANIFEST_DB, timeout=60)
    c.execute(
        "create table if not exists lang_gt (doc text primary key, path text, old text, gt text, pages text, chars int, scope text)"
    )
    return c


def jobs(c, scope, limit):
    done = {d for (d,) in c.execute("select doc from lang_gt")}
    if scope == "selected":
        rows = c.execute(
            "select h, path, lang, page from selection where path like 'pdf/%' and scan = 0 and generated = 0 and type not in SKIP order by pick".replace("SKIP", SKIP)
        ).fetchall()
        by = {}
        for h, p, l, pg in rows:
            by.setdefault(h, (p, l, []))[2].append(pg)
        n = dict(c.execute("select doc, pages from plan"))
        out = [
            (h, p, l, (pg + [x for x in range(n[h]) if x not in pg])[:SCAN_PAGES])
            for h, (p, l, pg) in by.items()
            if h not in done
        ]
    else:
        sel = {h for (h,) in c.execute("select distinct h from selection")}
        out = [
            (d, p, l, list(range(min(n, SCAN_PAGES))))
            for d, p, l, n in c.execute("select doc, new_path, lang, pages from plan where ext = '.pdf' and type not in " + SKIP)
            if d not in done and d not in sel
        ]
    return out[:limit] if limit else out


def run(scope, limit, workers):
    c = con()
    todo = jobs(c, scope, limit)
    print(len(todo), "docs", flush=True)
    n, t0 = 0, time.time()
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(one, j) for j in todo]
        try:
            for f in as_completed(futs):
                doc, rel, old, got = f.result()  # a failed doc stops the run, named
                gt = Counter()
                for _, ch, g in got:
                    gt[g] += ch
                c.execute(
                    "insert or replace into lang_gt values (?,?,?,?,?,?,?)",
                    (
                        doc,
                        rel,
                        old,
                        gt.most_common(1)[0][0] if gt else None,
                        ",".join(f"{p}:{g}" for p, _, g in got),
                        sum(ch for _, ch, _ in got),
                        scope,
                    ),
                )
                n += 1
                if n % 25 == 0:
                    c.commit()
                    print(f"{n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
        except BaseException:
            for f in futs:
                f.cancel()
            raise
        finally:
            c.commit()
    print("done", n)


def verdict(pages):
    """The language when it stands on at least 3 pages, or on both pages of a 2-page read; else None."""
    g = Counter(x.split(":")[1] for x in pages.split(",") if x)
    if not g:
        return None
    top, n = g.most_common(1)[0]
    return top if n >= 3 or (n == 2 and sum(g.values()) == 2) else None


def apply(scope):
    """status: relabelled (verdict is a language the corpus has), unsure (verdict is an exotic code: lang := 'unsure', the code stays in `pages`),
    uncertain (no verdict: label kept), same (verdict = label)."""
    c = con()
    if "status" not in [r[1] for r in c.execute("pragma table_info(lang_gt)")]:
        c.execute("alter table lang_gt add column status text")
    codes = {l for l, n in c.execute("select lang, count(*) from plan group by 1") if n >= 20} - {"mul", "unknown"}
    q = "select doc, old, pages, path from lang_gt" + (" where scope = ?" if scope else "")
    n = Counter()
    for d, o, pg, path in c.execute(q, (scope,) if scope else ()).fetchall():
        if path.split("/")[1] in ("handwritten", "sheet_music"):
            continue
        v = verdict(pg)
        st, new = ("uncertain", o) if not v and pg else ("same", o) if v == o else ("relabelled", v) if v in codes else ("unsure", "unsure")
        if v is None and not pg:
            st = "no_text"
        c.execute("update lang_gt set status = ? where doc = ?", (st, d))
        if new != o:
            c.execute("update plan set lang = ?, lang_source = 'google' where doc = ?", (new, d))
            c.execute("update selection set lang = ? where h = ?", (new, d))
        n[st] += 1
    c.commit()
    print(dict(n))


def report():
    c = con()
    rows = [(o, verdict(pg), pg, ch) for o, pg, ch in c.execute("select old, pages, chars from lang_gt")]
    print(len(rows), "docs;", sum(not r[2] for r in rows), "no text;", sum(r[1] is None and bool(r[2]) for r in rows), "no verdict")
    for r in Counter((o, v) for o, v, _, _ in rows if v and v != o).most_common(40):
        print(r)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["run", "apply", "report"])
    a.add_argument("--scope", choices=["selected", "rest"])
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--workers", type=int, default=12)
    a = a.parse_args()
    if a.cmd == "run":
        run(a.scope, a.limit, a.workers)
    elif a.cmd == "apply":
        apply(a.scope)
    else:
        report()
