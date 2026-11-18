"""The Kaggle script of one ingest run (2 x T4, internet on): two GPU stages over the shards pages_*.npz of the attached datasets, outputs in /kaggle/working:
  1. SigLIP 2 embedding (corpus_collecting pagetype/embed_kaggle.py, both GPUs)      -> embeddings.npy, ids.npy
  2. handwriting / print boxes (yolo26s, fp16, imgsz 1024, conf floor 0.25), one process per GPU -> hw/<shard>.npz (ids, offsets, cls 0 hw / 1 print, conf, failed)
Fill / pic is CPU work: it runs as its own CPU kernel (dspages.fillpic kernel.py, `kaggle.push`), never on the GPU session.
`kaggle.push` fills EMBED_SRC and BOXES_SRC (the sources of the embedding script and of boxes.py) in front of this file."""

import os
import subprocess
import sys

W = "/kaggle/working"
open(f"{W}/embed_kaggle.py", "w").write(EMBED_SRC)  # noqa: F821
subprocess.run([sys.executable, "-u", f"{W}/embed_kaggle.py", "/kaggle/input", W], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.175"], check=True)

os.makedirs(f"{W}/hw", exist_ok=True)
open(f"{W}/det.py", "w").write(BOXES_SRC)  # noqa: F821
ps = [subprocess.Popen([sys.executable, "-u", f"{W}/det.py", str(g), "2"]) for g in range(2)]
assert all(p.wait() == 0 for p in ps)
print("DONE", flush=True)
