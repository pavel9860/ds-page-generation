"""python -m dspages.ingest <step> [RUN]

exclude SNAPSHOT_GOT_CSV DIR...   images of the snapshot that are in none of the DIRs (dropped by hand) are never ingested
register [DIR...]                 new documents (acquired pdf, Lens images, images of loose DIRs) -> ids above the largest
register-gaps [--images] [DIR...]          corpus files without detections (plan documents, files of DIRs under Layouts), placed where they are
register-files DIR...             only the pdfs and images of the DIRs under Layouts; place sorts them
select                            pages per document (budget, most different first); text-layer language of the pdfs
shards RUN                        768 x 1024 JPEG shards WORK/npz/RUN
push RUN [LIMIT] | wait RUN | fetch RUN   Kaggle: dataset, GPU kernel (embedding, hw / text boxes, fill / pic), outputs
merge RUN                         outputs -> emb_out, hw_det, scan_pct; then the embedding language of the rest; lang_res / src_urls
dedup                             one document id and one plan row per file
drop-candidates DIR               corpus pages of the candidate jpgs deleted by hand from DIR (queue.csv) -> out of emb_out, hw_det, scan_pct
classify-train                    document type model (held-out accuracy on the hand labels)
place                             merged documents -> <pdf|jpg>/<type> (named <hash>_<lang>.<ext>), plan + manifest follow
run RUN                           on this machine: select, shards, embedding, hw / text boxes, fill / pic, merge, place
check-lang                        held-out accuracy of the embedding language vote
status"""

import fcntl
import sys

from . import classify, drop, kaggle, lang, local, merge, pages, place, registry
from .paths import WORK
from .registry import db


def status():
    c = db()
    for q in (
        "select kind, state, count(*), sum(picked) from docs group by 1, 2",
        "select lang_src, count(*) from docs group by 1",
        "select count(*), count(shard) from pages",
        "select count(*) from excluded",
    ):
        print(q.split("from")[1].strip().split(" group")[0], c.execute(q).fetchall())


def select():
    print("docs, pages", pages.select())
    print("text language", lang.text_langs())


def finish_merge(run):
    print(merge.merge(run))
    print("embedding language", lang.embed_langs())
    print("lang_res / src_urls rows", merge.finish(run))


def run(name):
    """All stages on this machine, one run at a time; run it again after a stop: every stage goes on from what is done."""
    lock = open(WORK / "run.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("another ingest run is active")
    select()
    print(pages.build(name))
    local.run(name)
    q = "select count(*) from docs d join pages p using (doc) where p.shard like ? and d.state in ('picked', 'embedded')"
    if db().execute(q, (f"pages_{name}_%",)).fetchone()[0]:
        finish_merge(name)
    print(place.place())


def main(argv):
    cmd, args = argv[0], argv[1:]
    if cmd == "exclude":
        print("excluded", registry.exclude_dropped(args[0], args[1:]))
    elif cmd == "register":
        print("registered", registry.register(args))
    elif cmd == "register-gaps":
        print("registered", registry.register_gaps([a for a in args if a != "--images"], "--images" not in args))
    elif cmd == "register-files":
        print("registered", registry.register(args, acquired=False))
    elif cmd == "select":
        select()
    elif cmd == "shards":
        print(pages.build(args[0]))
    elif cmd == "classify-train":
        print("held-out accuracy", classify.train())
    elif cmd == "run":
        run(args[0])
    elif cmd == "push":
        kaggle.push(args[0], int(args[1]) if len(args) > 1 else 0)
    elif cmd == "wait":
        sys.exit(0 if kaggle.wait(args[0]) else 1)
    elif cmd == "fetch":
        sys.exit(0 if kaggle.fetch(args[0]) else 1)
    elif cmd == "merge":
        finish_merge(args[0])
    elif cmd == "place":
        print(place.place())
    elif cmd == "dedup":
        print(drop.dedup_ids())
    elif cmd == "drop-candidates":
        print(drop.drop_pages(drop.candidate_pages(args[0])))
    elif cmd == "check-lang":
        lang.check_knn()
    elif cmd == "status":
        status()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
