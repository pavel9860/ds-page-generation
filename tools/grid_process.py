"""The v2.0 real grid photos through the chain on Kaggle kernels: `sam` (GPU: page masks), `detect` (GPU: crossing detection, the 2x stretch
where crossings are missing), `maps` (CPU: the lattice maps of its detections) and `train` (GPU: the detector fine-tuned on the real crops).

    python tools/grid_process.py data|masks|crops|code      # the datasets grid-photos-new (gray, photos without a mask), grid-masks-new,
                                                            # grid-crops-real, grid-detect-code (checkpoint, detector, map and train code)
    python tools/grid_process.py push sam|detect|maps|train # `maps` takes the output of `detect`
    python tools/grid_process.py status|fetch sam|detect|maps|train   # fetch: masks, dots, maps into processing/; train: the output folder
    python tools/grid_process.py run      # all stages for the photos without a mask, unattended: data, sam, masks, code, detect, maps, gray copies
Then locally: `build_real_crops.py` (crops of all maps).
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
from grid_sam import MASKS, PHOTOS, PROC, SCRIPT, gray

from dspages.kaggle_api import USER, api, dataset_dir, kernel_output, kernel_status, publish

ROOT = PROC.parent
DOTS, MAPS = PROC / "dots", PROC / "maps"
CKPT = ROOT / "tests" / "grid_train_real" / "best.pt"
SRC = Path("/run/media/p/D/BUISNESS/nn_cross_detection/src")
CODE = {"tools": ["real_detect.py", "stretch_eval.py", "stretch_options.py", "grid_pipeline.py"], "train": ["model.py", "losses.py", "targets.py", "decode.py", "infer.py", "data.py", "optim.py", "train_grid.py"], "maps3d": ["build_maps.py", "index3d_pipeline.py"]}
TMP = Path.home() / ".cache" / "grid_process"  # the staging needs ~4 GB (the crops and their zips); /tmp is a small tmpfs

FIND = '''
import glob, shutil, subprocess, sys
from pathlib import Path

def find(pattern):
    got = glob.glob(pattern, recursive=True)
    assert len(got) == 1, (pattern, got)
    return got[0]
'''
DETECT = FIND + '''
detect, ckpt = find("/kaggle/input/**/tools/real_detect.py"), find("/kaggle/input/**/best.pt")
G = Path("/kaggle/working/gray")
G.mkdir()
masks = {Path(p).stem: p for p in glob.glob("/kaggle/input/**/IMG_*.png", recursive=True)}
for f in sorted(glob.glob("/kaggle/input/**/IMG_*.jpg", recursive=True)):
    if Path(f).stem in masks:
        shutil.copy(f, G / Path(f).name)
        shutil.copy(masks[Path(f).stem], G / (Path(f).stem + "_mask.png"))
print(len(list(G.glob("*.jpg"))), "photos with a mask", flush=True)
subprocess.run([sys.executable, "-u", detect, ckpt, "/kaggle/working/dots", str(G)], check=True)
shutil.rmtree(G)
'''
MAPS_KERNEL = FIND + '''
maps, photo = find("/kaggle/input/**/maps3d/build_maps.py"), glob.glob("/kaggle/input/**/IMG_*.jpg", recursive=True)[0]
dots = str(Path(find("/kaggle/input/**/dots/manifest.csv")).parent)
subprocess.run([sys.executable, "-u", maps, dots, str(Path(photo).parent), "/kaggle/working/maps", "--workers", "4", "--write-missing", "300"], check=True)
'''
TRAIN = FIND + '''
src, ckpt = str(Path(find("/kaggle/input/**/train/train_grid.py")).parent), find("/kaggle/input/**/best.pt")
data = str(Path(find("/kaggle/input/**/index.csv")).parent)
subprocess.run([sys.executable, "-u", f"{src}/train_grid.py", "/kaggle/working/real", data, "--init", ckpt, "--hires_offset", "--bs", "16", "--hours", "{hours}"],
               check=True, env=dict(__import__("os").environ, PYTHONPATH=src, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"))
'''


def data():
    d = dataset_dir(TMP, "grid-photos-new")
    fs = [f for f in sorted(PHOTOS.glob("*.jpg")) if not (MASKS / f"{f.stem}.png").exists()]
    for f in fs:
        cv2.imwrite(str(d / f.name), cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(len(fs), "photos", sum(p.stat().st_size for p in d.glob("*.jpg")) // 2**20, "MB", flush=True)
    publish(d, f"{len(fs)} photos")


def masks():
    d = dataset_dir(TMP, "grid-masks-new")
    for f in sorted(MASKS.glob("IMG_*.png")):
        if not (DOTS / "csv" / f"{f.stem}.csv").exists():
            shutil.copy(f, d / f.name)
    print(len(list(d.glob("*.png"))), "masks", flush=True)
    publish(d, "masks")


def crops():
    d = dataset_dir(TMP, "grid-crops-real")
    shutil.copytree(PROC / "crops", d, dirs_exist_ok=True)
    publish(d, "real crops", "zip")


def code():
    d = dataset_dir(TMP, "grid-detect-code")
    shutil.copy(CKPT, d / "best.pt")
    for sub, names in CODE.items():
        (d / sub).mkdir()
        for n in names:
            shutil.copy(SRC / sub / n, d / sub / n)
    shutil.copy(SRC.parent / "archive" / "grid3d" / "robust_isometric_fit.py", d / "maps3d")  # imported by index3d_pipeline
    publish(d, "detector and map code, checkpoint", "zip")


def push(which, hours=6.0):
    d = TMP / f"grid-{which}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    gpu = which != "maps"
    sources = dict(sam=["grid-photos-new"], detect=["grid-photos-new", "grid-masks-new", "grid-detect-code"], maps=["grid-photos-new", "grid-detect-code"], train=["grid-crops-real", "grid-detect-code"])[which]
    (d / "kernel.py").write_text({"sam": SCRIPT.format(min_area=0.45), "detect": DETECT, "maps": MAPS_KERNEL, "train": TRAIN.replace("{hours}", str(hours))}[which])
    meta = dict(id=f"{USER}/grid-{which}", title=f"grid-{which}", code_file="kernel.py", language="python", kernel_type="script", is_private=True,
                enable_gpu=gpu, enable_tpu=False, enable_internet=which == "sam", keywords=[], kernel_sources=[f"{USER}/grid-detect"] * (which == "maps"),
                dataset_sources=[f"{USER}/{n}" for n in sources], competition_sources=[], model_sources=["pavel9860/sam3/pytorch/default/1"] * (which == "sam"))
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (d / "kernel-metadata.json").write_text(json.dumps(meta))
    print(api().kernels_push(str(d)), flush=True)


def merge(new, old):
    """csv rows of the new file after the old file's, the header once"""
    return old.read_text().rstrip("\n") + "\n" + "\n".join(new.read_text().splitlines()[1:]) + "\n" if old.exists() else new.read_text()


def fetch(which):
    tmp = kernel_output(f"{USER}/grid-{which}")
    for sub, dst, table in (("masks", MASKS, "manifest.csv"), ("dots", DOTS, "manifest.csv"), ("maps", MAPS, "maps.csv")):
        if not (tmp / sub).exists():
            continue
        dst.mkdir(exist_ok=True)
        if (tmp / sub / table).exists():
            (dst / table).write_text(merge(tmp / sub / table, dst / table))
            (tmp / sub / table).unlink()
        for f in (tmp / sub).rglob("*.*"):
            target = dst / f.relative_to(tmp / sub)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), target)
    if (tmp / "real").exists():  # the train stage: best.pt, last.pt, logs
        shutil.move(str(tmp / "real"), ROOT / "tests" / "grid_train_real")
    if (tmp / "manifest.csv").exists():  # the SAM stage's manifest
        (MASKS / "manifest.csv").write_text(merge(tmp / "manifest.csv", MASKS / "manifest.csv"))
    shutil.rmtree(tmp)
    print(len(list(MASKS.glob("*.png"))), "masks,", len(list((DOTS / "csv").glob("*.csv"))), "detections,", len(list((MAPS / "csv").glob("*.csv"))), "maps")


def wait_dataset(name):
    while "ready" not in str(api().dataset_status(f"{USER}/{name}")).lower():
        time.sleep(20)


def wait_kernel(which):
    while True:
        status = kernel_status(f"{USER}/grid-{which}")
        if "COMPLETE" in status:
            return
        if "ERROR" in status or "CANCEL" in status:
            raise SystemExit(f"kernel grid-{which}: {status}")
        time.sleep(60)


def run():
    """the whole chain for the photos without a mask: upload, SAM, detection, maps, gray copies; stops naming the stage that failed"""
    data()
    wait_dataset("grid-photos-new")
    for which in ("sam", "detect", "maps"):
        if which == "detect":
            masks()
            code()
            wait_dataset("grid-masks-new")
            wait_dataset("grid-detect-code")
        push(which)
        wait_kernel(which)
        fetch(which)
    gray()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "masks", "crops", "code", "push", "status", "fetch", "run"])
    ap.add_argument("which", nargs="?", choices=["sam", "detect", "maps", "train"])
    a = ap.parse_args()
    if a.cmd == "run":
        run()
    elif a.cmd in ("data", "masks", "crops", "code"):
        {"data": data, "masks": masks, "crops": crops, "code": code}[a.cmd]()
    else:
        {"push": push, "fetch": fetch, "status": lambda w: print(kernel_status(f"{USER}/grid-{w}"))}[a.cmd](a.which)
