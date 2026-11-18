"""The three page stages of a run on this machine, CPU or GPU: the same outputs in WORK/out/<run> as the Kaggle kernels (kaggle.fetch), so `merge` takes either.
Resumable: a stage skips the shards that have their result."""

import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..fillpic import Detector, shards
from ..fillpic.paths import MODEL
from . import boxes, kaggle
from .config import EMBED_BATCH, LOG_PAGES
from .paths import HWDET_WEIGHTS, WORK

_DET = None


def embed(run):
    """SigLIP 2 embedding: the script of the Kaggle kernel, on the local device."""
    out = WORK / "out" / run
    if (out / "embeddings.npy").exists() and not (out / "_chunks").exists():
        return
    threads = str(os.cpu_count())  # dspages.fillpic limits the process it is imported in to one thread
    env = {**os.environ, "DECODE": "cpu", "EMBED_BATCH": str(EMBED_BATCH), "CHECKPOINT_PAGES": str(LOG_PAGES), "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads}
    subprocess.run([sys.executable, "-u", str(kaggle.EMBED), str(WORK / "npz" / run), str(out)], check=True, env=env)


def detect(run):
    """Text / handwriting boxes of every shard."""
    import torch
    from ultralytics import YOLO

    out = WORK / "out" / run / "hw"
    todo = [s for s in kaggle.shard_files(run) if not (out / s.name).exists()]
    if todo:
        torch.set_num_threads(os.cpu_count())
        model, device = YOLO(str(HWDET_WEIGHTS)), 0 if torch.cuda.is_available() else "cpu"
        for s in todo:
            print(s.name, "pages, boxes, failed:", boxes.detect_shard(model, s, out, device, batch=LOG_PAGES, log=True), flush=True)


def _init():
    global _DET
    _DET = Detector.load(str(MODEL))


def _fill(args):
    """Fill / pic / window of the pages of a shard (NaN: the JPEG does not decode)."""
    path, out = args
    ids, off, jpeg = shards.read(path)
    fill, pic, win = np.full(len(ids), np.nan, np.float32), np.full(len(ids), np.nan, np.float32), np.full((len(ids), 4), np.nan, np.float32)
    done = 0
    for i in range(len(ids)):
        if (page := shards.decode(jpeg, off, i)) is not None:
            r = _DET.predict([page])[0]
            win[i], fill[i], pic[i] = r.window, r.fill, r.pic_mean
            done += 1
        if (i + 1) % LOG_PAGES == 0:
            print(f"{Path(path).name} fill / pic: {i + 1}/{len(ids)} pages", flush=True)
    shards.write_result(out, ids, fill, pic, win)
    return Path(path).name, done


def fill_pic(run):
    """Fill / pic of every shard, one process per shard."""
    root = WORK / "out" / run
    todo = [(str(s), root / shards.result_name(str(s))) for s in kaggle.shard_files(run)]
    todo = [t for t in todo if not t[1].exists()]
    if todo:
        with ProcessPoolExecutor(min(os.cpu_count(), len(todo)), initializer=_init) as pool:
            for name, n in pool.map(_fill, todo):
                print(name, n, "pages with fill / pic", flush=True)


def run(name):
    """All stages; raises when a shard has no complete result."""
    embed(name)
    detect(name)
    fill_pic(name)
    miss = kaggle.missing(name)
    assert not miss, f"{name}: no complete result for {miss}"
