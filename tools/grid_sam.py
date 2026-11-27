"""SAM 3 page masks of the real grid photos, on a Kaggle GPU kernel.

    python tools/grid_sam.py photos     # small copies of the photos (jpg only) -> private dataset grid-photos-v2
    python tools/grid_sam.py push       # kernel grid-sam: SAM 3.0 (dataset sam3-pt), the recipe of nn_cross_detection/SAM3.0
    python tools/grid_sam.py status
    python tools/grid_sam.py fetch      # masks + manifest -> processing/masks/
Recipe (segment_grid_sam31.ipynb): text "page with grid" + a positive point at the centre, the best-scored mask, largest
component with holes filled, dilated 10 px; a mask under MIN_AREA of the image is redone with 2 then 3 points along the long
axis and the largest result kept. Masks are PNG (255 = page) at the size of the small copy: processing/masks/<stem>.png, manifest.csv.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import cv2

from dspages.kaggle_api import api

USER = "pavel9860"
PHOTOS = Path("/run/media/p/D/ML_DS/UVTM/GridPages_v2.0/grid_photos")
ROOT = Path("/run/media/p/D/ML_DS/UVTM/GridPages_v2.0")
PROC = ROOT / "processing"  # the data of the processing stages: masks, gray, dots, maps, crops
MASKS, GRAY, LOG = PROC / "masks", PROC / "gray", ROOT / "tests" / "grid-sam.log"
LONG = 1536  # long side of the copies (SAM works at ~1000 px)

SCRIPT = '''import csv, glob, os, subprocess, sys, time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

REPO = "/kaggle/working/sam3_repo"
def run(c):
    print("+", " ".join(c), flush=True)
    subprocess.run(c, check=True)
have = glob.glob("/kaggle/input/**/sam3/model_builder.py", recursive=True)  # the code in an attached dataset, else GitHub
if have:
    REPO = str(Path(have[0]).parents[1])
    print("sam3 code from", REPO, flush=True)
else:
    run(["git", "clone", "-q", "https://github.com/facebookresearch/sam3.git", REPO])
run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "ftfy==6.1.1", "iopath>=0.1.10", "portalocker"])
if not have:
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", REPO])
run([sys.executable, "-m", "pip", "install", "-q", "opencv-python-headless"])
sys.path.insert(0, REPO)
import torch
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

ckpt = glob.glob("/kaggle/input/**/sam3.pt", recursive=True)
photos = sorted(glob.glob("/kaggle/input/**/*.jpg", recursive=True))
assert len(ckpt) == 1 and photos, (ckpt, len(photos))
print(ckpt[0], len(photos), "photos", flush=True)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
model = build_sam3_image_model(checkpoint_path=ckpt[0], load_from_HF=False, device="cuda")
proc = Sam3Processor(model, confidence_threshold=0.5)
PROMPT, BORDER, MIN_AREA = "page with grid", 10, {min_area}

def add_point(state, xy):
    if "language_features" not in state["backbone_out"]:
        state["backbone_out"].update(proc.model.backbone.forward_text(["visual"], device=proc.device))
    if "geometric_prompt" not in state:
        state["geometric_prompt"] = proc.model._get_dummy_prompt()
    pt = torch.tensor(xy, device=proc.device, dtype=torch.float32).view(1, 1, 2)
    state["geometric_prompt"].append_points(pt, torch.tensor([True], device=proc.device).view(1, 1))
    return proc._forward_grounding(state)

def points(w, h, fracs):
    return [[f, 0.5] if w >= h else [0.5, f] for f in fracs]

def segment(img, pts):
    state = proc.set_image(img)
    proc.reset_all_prompts(state)
    state = proc.set_text_prompt(prompt=PROMPT, state=state)
    for p in pts:
        state = add_point(state, p)
    if "masks" not in state or state["masks"].shape[0] == 0:
        return None, 0.0
    m = state["masks"].detach().float().cpu().numpy()[:, 0] > 0.5
    s = state["scores"].detach().float().cpu().numpy()
    k = int(np.argmax(s))
    lab, n = ndimage.label(m[k], structure=np.ones((3, 3)))
    if n == 0:
        return None, 0.0
    big = lab == (np.argmax(ndimage.sum(m[k], lab, np.arange(1, n + 1))) + 1)
    big = ndimage.binary_fill_holes(big)
    big = cv2.dilate(big.astype(np.uint8), np.ones((2 * BORDER + 1,) * 2, np.uint8)).astype(bool)
    return big, float(s[k])

out = Path("/kaggle/working/masks")
out.mkdir(parents=True, exist_ok=True)
rows, t0 = [], time.time()
for i, f in enumerate(photos):
    img = Image.open(f).convert("RGB")
    img.thumbnail((1536, 1536))  # SAM works at ~1000 px
    w, h = img.size
    tries = [("1pt", [[0.5, 0.5]]), ("2pt", points(w, h, (0.4, 0.6))), ("3pt", points(w, h, (0.3, 0.5, 0.7)))]
    best = (None, 0.0, 0.0, "none")
    for name, pts in tries:
        m, sc = segment(img, pts)
        a = 0.0 if m is None else float(m.mean())
        if a > best[2]:
            best = (m, sc, a, name)
        if a >= MIN_AREA:
            break
    m, sc, a, name = best
    if m is not None:
        cv2.imwrite(str(out / (Path(f).stem + ".png")), m.astype(np.uint8) * 255)
    rows.append((Path(f).name, w, h, sc, a, name))
    if (i + 1) % 25 == 0:
        print(f"{{i + 1}}/{{len(photos)}} {{time.time() - t0:.0f}}s", flush=True)
with open("/kaggle/working/manifest.csv", "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["file", "w", "h", "score", "area", "points"])
    wr.writerows(rows)
print("DONE", sum(r[4] > 0 for r in rows), "of", len(rows), "masked", flush=True)
'''


def photos():
    d = Path(tempfile.gettempdir()) / "grid_sam" / "grid-photos-v2"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    fs = [f for f in sorted(PHOTOS.glob("*.jpg")) if not (MASKS / f"{f.stem}.png").exists()]  # the photos without a mask yet
    for f in fs:
        im = cv2.imread(str(f))
        s = LONG / max(im.shape[:2])
        cv2.imwrite(str(d / f.name), cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
    (d / "dataset-metadata.json").write_text(json.dumps({"title": "grid-photos-v2", "id": f"{USER}/grid-photos-v2", "licenses": [{"name": "CC0-1.0"}]}))
    print(len(fs), "photos", sum(p.stat().st_size for p in d.glob("*.jpg")) // 2**20, "MB", flush=True)
    print(api().dataset_create_version(str(d), f"{len(fs)} photos without a mask", quiet=True), flush=True)


def gray():
    """processing/gray: the photos that have a mask, as full-size gray JPEGs (quality 92) with their mask (<stem>_mask.png); only the new ones."""
    GRAY.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(PHOTOS.glob("*.jpg")):
        if (MASKS / f"{f.stem}.png").exists() and not (GRAY / f.name).exists():
            cv2.imwrite(str(GRAY / f.name), cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), [cv2.IMWRITE_JPEG_QUALITY, 92])
            shutil.copy(MASKS / f"{f.stem}.png", GRAY / f"{f.stem}_mask.png")
            n += 1
    print(n, "new,", len(list(GRAY.glob("*.jpg"))), "photos in", GRAY)


def push(min_area):
    d = Path(tempfile.gettempdir()) / "grid_sam" / "grid-sam"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "kernel.py").write_text(SCRIPT.format(min_area=min_area))
    (d / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{USER}/grid-sam",
                "title": "grid-sam",
                "code_file": "kernel.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_tpu": False,
                "enable_internet": True,
                "machine_shape": "NvidiaTeslaT4",
                "keywords": [],
                "dataset_sources": [f"{USER}/grid-photos-v2", f"{USER}/sam3-pt"],
                "kernel_sources": [],
                "competition_sources": [],
                "model_sources": [],
            }
        )
    )
    print(api().kernels_push(str(d)), flush=True)


def fetch():
    """The kernel's output into a temporary folder; the masks go to processing/masks/, the log to tests/."""
    tmp = Path(tempfile.mkdtemp())
    api().kernels_output(f"{USER}/grid-sam", path=str(tmp), force=True, quiet=True)
    MASKS.mkdir(exist_ok=True)
    for f in (tmp / "masks").glob("*.png"):
        shutil.move(str(f), MASKS / f.name)
    new = (tmp / "manifest.csv").read_text().splitlines()
    old = (MASKS / "manifest.csv").read_text().splitlines() if (MASKS / "manifest.csv").exists() else new[:1]
    (MASKS / "manifest.csv").write_text("\n".join(old + [r for r in new[1:] if r.split(",")[0] not in {o.split(",")[0] for o in old}]) + "\n")
    if (tmp / "grid-sam.log").exists():
        shutil.move(str(tmp / "grid-sam.log"), LOG)
    shutil.rmtree(tmp)
    print(len(list(MASKS.glob("*.png"))), "masks ->", MASKS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["photos", "gray", "push", "status", "fetch"])
    ap.add_argument("--min-area", type=float, default=0.45, help="a mask under this share of the image is redone with 2, then 3 points")
    a = ap.parse_args()
    if a.cmd == "photos":
        photos()
    elif a.cmd == "gray":
        gray()
    elif a.cmd == "push":
        push(a.min_area)
    elif a.cmd == "fetch":
        fetch()
    else:
        print(api().kernels_status(f"{USER}/grid-sam").status)
