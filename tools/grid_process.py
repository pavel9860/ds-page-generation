"""Page masks (SAM 3) of the real grid photos on a Kaggle kernel.

    python tools/grid_process.py run     # the photos without a mask: zip, upload, kernel, wait, masks into sam_out/
    python tools/grid_process.py data|push|status|fetch   # the same steps one by one
"""

import argparse
import json
import shutil
import time
import zipfile
from pathlib import Path

from grid_sam import MASKS, OUT, PHOTOS, SCRIPT

from dspages.kaggle_api import USER, api, dataset_dir, kernel_output, kernel_status, publish

TMP = Path.home() / ".cache" / "grid_process"  # the zip is ~4 GB; /tmp is a small tmpfs
DATA, KERNEL = "grid-photos-new", "grid-sam"


def data():
    """the photos without a mask as one stored zip: the only content of the dataset"""
    fs = [f for f in sorted(PHOTOS.glob("*.jpg")) if not (MASKS / f"{f.stem}.png").exists()]
    d = dataset_dir(TMP, DATA)
    with zipfile.ZipFile(d / "photos.zip", "w", zipfile.ZIP_STORED) as z:
        for f in fs:
            z.write(f, f.name)
    print(len(fs), "photos", flush=True)
    publish(d, f"{len(fs)} photos", "zip")
    return len(fs)


def push():
    d = TMP / KERNEL
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "kernel.py").write_text(SCRIPT.format(min_area=0.45))
    meta = dict(id=f"{USER}/{KERNEL}", title=KERNEL, code_file="kernel.py", language="python", kernel_type="script", is_private=True, enable_gpu=True,
                enable_tpu=False, enable_internet=True, keywords=[], kernel_sources=[], dataset_sources=[f"{USER}/{DATA}"], competition_sources=[],
                model_sources=["pavel9860/sam3/pytorch/default/1"], machine_shape="NvidiaTeslaT4")
    (d / "kernel-metadata.json").write_text(json.dumps(meta))
    print(api().kernels_push(str(d)), flush=True)


def wait():
    while True:
        status = kernel_status(f"{USER}/{KERNEL}")
        if "COMPLETE" in status:
            return
        if "ERROR" in status or "CANCEL" in status:
            raise SystemExit(f"kernel {KERNEL}: {status}")
        time.sleep(60)


def fetch(n=None):
    """the kernel's masks into sam_out/masks, its manifest rows after the old ones; n = the expected number of masks"""
    tmp = kernel_output(f"{USER}/{KERNEL}")
    got = list(tmp.rglob("*.png"))
    assert n is None or len(got) == n, (len(got), n)
    MASKS.mkdir(parents=True, exist_ok=True)
    for f in got:
        shutil.move(str(f), MASKS / f.name)
    new, old = tmp / "manifest.csv", OUT / "manifest.csv"
    rows = new.read_text().splitlines()
    old.write_text((old.read_text().rstrip("\n") + "\n" + "\n".join(rows[1:]) + "\n") if old.exists() else new.read_text())
    shutil.rmtree(tmp)
    print(len(got), "new masks,", len(list(MASKS.glob("*.png"))), "in", MASKS, flush=True)


def run():
    n = data()
    push()
    wait()
    fetch(n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "push", "status", "fetch", "run"])
    a = ap.parse_args()
    {"data": data, "push": push, "fetch": fetch, "run": run, "status": lambda: print(kernel_status(f"{USER}/{KERNEL}"))}[a.cmd]()
