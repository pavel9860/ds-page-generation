"""Handwriting / print boxes of page shards (dspages.fillpic.shards format). Standalone on purpose: the Kaggle kernel runs this file as it is (numpy, Pillow,
ultralytics only). One output per shard: <out>/<shard>.npz (ids (n, 2), offsets, cls 0 hw / 1 print, conf 0-255, failed (m, 2)).
python boxes.py GPU GPUS   the shards of /kaggle/input dealt out over GPUS processes"""

import glob
import io
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

BATCH, IMGSZ, CONF = 32, 1024, 0.25


def detect_shard(model, shard, out, device=0, batch=BATCH, limit=0, log=False):
    """Boxes of one shard -> out/<shard name> (written whole or not at all); a page that does not decode goes to `failed`. -> (pages, boxes, failed)."""
    z = np.load(shard)
    ids, off, jpg = z["ids"], z["offsets"], z["jpeg"]
    ids = ids[:limit] if limit else ids
    fp16 = {} if device == "cpu" else {"quantize": 16}
    out_ids, offs, cls, conf, failed = [], [0], [], [], []
    for a in range(0, len(ids), batch):
        imgs, keep = [], []
        for i in range(a, min(a + batch, len(ids))):
            try:
                imgs.append(np.asarray(Image.open(io.BytesIO(jpg[off[i] : off[i + 1]].tobytes())).convert("RGB"))[:, :, ::-1])
                keep.append(i)
            except Exception:
                failed.append(ids[i])
        if not imgs:
            continue
        for i, r in zip(keep, model.predict(imgs, imgsz=IMGSZ, conf=CONF, device=device, verbose=False, batch=batch, **fp16)):
            out_ids.append(ids[i])
            cls += r.boxes.cls.int().tolist()
            conf += (r.boxes.conf * 255).round().int().tolist()
            offs.append(len(cls))
        if log:
            print(f"{Path(shard).name} boxes: {min(a + batch, len(ids))}/{len(ids)} pages", flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    tmp = Path(out) / f"tmp_{Path(shard).name}"
    np.savez(
        tmp,
        ids=np.array(out_ids, np.int32).reshape(-1, 2),
        offsets=np.array(offs, np.int64),
        cls=np.array(cls, np.uint8),
        conf=np.array(conf, np.uint8),
        failed=np.array(failed, np.int32).reshape(-1, 2),
    )
    os.replace(tmp, Path(out) / Path(shard).name)
    return len(out_ids), len(cls), len(failed)


if __name__ == "__main__":
    from ultralytics import YOLO

    gpu, n = int(sys.argv[1]), int(sys.argv[2])
    m = YOLO(glob.glob("/kaggle/input/**/yolo26s-ds3k3250v3.pt", recursive=True)[0])
    for s in sorted(glob.glob("/kaggle/input/**/pages_*.npz", recursive=True))[gpu::n]:
        print(f"gpu{gpu} {Path(s).name}:", detect_shard(m, s, "/kaggle/working/hw", gpu, limit=int(os.environ.get("LIMIT", 0))), flush=True)
