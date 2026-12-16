"""The real grid photos to 3D maps: page masks (SAM 3, Kaggle GPU) -> crossings (GridCornerNet, Kaggle GPU) -> lattice index
(build_maps.py) -> line pattern off + 3D solve (alias_correct.py), the last two here on the CPU.

    python tools/grid_process.py all [--set v3 v2]          # every stage of each set in turn; each does only what is not done yet
    python tools/grid_process.py sam|detect|maps|status [--set ...]
    python tools/grid_process.py clean                       # deletes every other grid- kernel and dataset on Kaggle

<root>/sam_out/masks/<stem>.png, manifest.csv (area: page share of the frame; v2's earlier masks: points "old");
One kernel and one dataset per stage, for every set (so the sets run in turn): grid-sam on grid-photos, grid-detect on
grid-detect-photos + grid-detect-code. ~/.cache/grid_process/<dataset>/todo.txt: what each dataset holds.
<root>/dots/csv/<stem>.csv (x, y, conf), manifest.csv; <root>/maps_raw/ (build_maps.py); <root>/maps3d/ (alias_correct.py: the
maps already solved stay, with the set's offsets.npz and pitch.json; the sets in OWN get each map's own line pattern taken off).
<root>/marks.json {stem: [[x, y], ...] fractions}: manual SAM points; a marked photo is masked again once, and indexed again.
A photo with a mask and no dots is detected; the photos already up in the SAM dataset are read from it, the rest go up in a
dataset of their own with every mask. Detection is plain (no 2x stretch): with the 2026-12-09
model the plain pass finds every crossing and the 2x pass adds ~2000 false ones that break the indexing.
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from grid_sam import SCRIPT

from dspages.kaggle_api import USER, api, dataset_dir, kernel_output, kernel_states, kernel_status, publish

TMP = Path.home() / ".cache" / "grid_process"  # the zips are up to ~20 GB; /tmp is a small tmpfs
NN = Path("/run/media/p/D/BUISNESS/nn_cross_detection")
MODEL = Path("/run/media/p/D/ML_DS/UVTM/Resusts/crossing_detection_models/phase_20261209_1742/best.pt")
UVTM = Path("/run/media/p/D/ML_DS/UVTM")
SETS = {v: UVTM / "GridPages" / f"GridPages_{v}.0" for v in ("v2", "v3")}  # v2: the print with the 4.1-line pattern, v3: scans_ricoh's (5.54)
SAM_K, DET_K, PHOTOS_DS, DET_DS = "grid-sam", "grid-detect", "grid-photos", "grid-detect-photos"
CODE = "grid-detect-code"
OWN = {"v3"}  # sets of several prints / setups: each map's own line pattern taken off, not the shared one (alias_correct --own)
MIN_AREA = 0.5  # a page under this share of the frame gets no map
WORKERS = 4

DETECT = '''import glob, os, shutil, subprocess, sys
from pathlib import Path

import torch

def find(p):
    got = glob.glob(p, recursive=True)
    assert len(got) == 1, (p, got)
    return got[0]

detect, ckpt = find("/kaggle/input/**/tools/real_detect.py"), find("/kaggle/input/**/best.pt")
photos = {Path(p).stem: p for p in glob.glob("/kaggle/input/**/IMG_*.jpg", recursive=True)}
masks = {Path(p).stem: p for p in glob.glob("/kaggle/input/**/IMG_*.png", recursive=True)}
want = open(find("/kaggle/input/**/grid-detect-photos/todo.txt")).read().split()  # grid-photos has one too
todo = sorted(s for s in want if s in photos and s in masks)
print(len(want), "wanted,", len(todo), "with a photo and a mask", flush=True)
n = max(torch.cuda.device_count(), 1)
procs = []
for g in range(n):  # one process per GPU over its share of the photos
    G = Path(f"/tmp/in{g}")
    G.mkdir(parents=True)
    for s in todo[g::n]:
        os.symlink(photos[s], G / f"{s}.jpg")
        os.symlink(masks[s], G / f"{s}_mask.png")
    procs.append(subprocess.Popen([sys.executable, "-u", detect, ckpt, f"/tmp/dots{g}", str(G), "--option", "plain"],
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))))
assert all(p.wait() == 0 for p in procs)
D = Path("/kaggle/working/dots")
(D / "csv").mkdir(parents=True)
rows = []
for g in range(n):
    for f in Path(f"/tmp/dots{g}/csv").glob("*.csv"):
        shutil.move(f, D / "csv" / f.name)
    rows += open(f"/tmp/dots{g}/manifest.csv").read().splitlines()[1:]
open(D / "manifest.csv", "w").write("stem,size,plain,final,option,seconds\\n" + "\\n".join(rows) + "\\n")
print("DONE", len(rows), "photos", flush=True)
'''


class Set:
    def __init__(self, name):
        self.name = name
        self.root = SETS[name]
        self.photos, self.sam = self.root / "grid_photos", self.root / "sam_out"
        self.masks, self.dots = self.sam / "masks", self.root / "dots"

    def sam_rows(self):
        f = self.sam / "manifest.csv"
        return {Path(r["file"]).stem: float(r["area"]) for r in csv.DictReader(open(f))} if f.exists() else {}


    def stems(self, d, ext):
        return {f.stem for f in d.glob(f"*.{ext}")} if d.exists() else set()


# ---- Kaggle -----------------------------------------------------------------------------------------------------------
def version(x):
    """the dataset's current version number, 0 when it does not exist"""
    got = [d for d in api().dataset_list(user=USER, search=x) if d.ref == f"{USER}/{x}"]
    return got[0].current_version_number if got else 0


def ready(datasets, fresh=None, hours=3):
    """waits until Kaggle has processed the datasets, those in `fresh` past the version they had before the upload (a kernel
    pushed before that runs on the old version, or without the dataset)"""
    fresh = fresh or {}
    for _ in range(hours * 60):
        states = {}
        for x in datasets:
            try:
                states[x] = str(api().dataset_status(f"{USER}/{x}")).lower()
                if x in fresh and version(x) <= fresh[x]:
                    states[x] = "old version"
            except Exception as e:  # 403 while a new dataset is still being made
                states[x] = str(e)[:40]
        if all("ready" in v for v in states.values()):
            return
        time.sleep(60)
    raise SystemExit(f"datasets not ready after {hours} h: {states}")


def push(name, script, datasets, fresh=None, kernels=(), gpu=True, models=()):
    """-> the run id the kernel prints first: wait() takes only the output of this run"""
    ready(datasets, fresh)
    run = time.strftime("%Y%m%d_%H%M%S")
    d = TMP / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "kernel.py").write_text(f'print("RUN {run}", flush=True)\n' + script)
    meta = dict(id=f"{USER}/{name}", title=name, code_file="kernel.py", language="python", kernel_type="script", is_private=True,
                enable_gpu=gpu, enable_tpu=False, enable_internet=True, keywords=[], kernel_sources=list(kernels),
                dataset_sources=[f"{USER}/{x}" for x in datasets], competition_sources=[], model_sources=list(models),
                machine_shape="NvidiaTeslaT4")
    (d / "kernel-metadata.json").write_text(json.dumps(meta))
    print(api().kernels_push(str(d)), flush=True)
    return run


def wait(name, run=None, hours=12):
    """-> the kernel's output (a temporary folder) once it has ended; an output without RUN <run> in its log is an earlier
    version's (the new one is not running yet) and is waited past"""
    for _ in range(hours * 60):
        status = kernel_status(f"{USER}/{name}")
        if any(x in status for x in ("COMPLETE", "ERROR", "CANCEL")):
            tmp = kernel_output(f"{USER}/{name}")
            if run is None or any(f"RUN {run}" in f.read_text(errors="ignore") for f in tmp.glob("*.log")):
                if "COMPLETE" in status:
                    return tmp
                raise SystemExit(f"kernel {name}: {status}, output in {tmp}")
            shutil.rmtree(tmp)
        time.sleep(60)
    raise SystemExit(f"kernel {name}: still running after {hours} h")


def append_manifest(new, old):
    rows = Path(new).read_text().splitlines()
    old.write_text((old.read_text().rstrip("\n") + "\n" + "\n".join(rows[1:]) + "\n") if old.exists() else Path(new).read_text())


def staged(name):
    """what the dataset holds: its todo.txt of the last upload"""
    f = TMP / name / "todo.txt"
    return f.read_text().split() if f.exists() else []


def zip_dataset(name, files, note, extra=None):
    """-> {name: the version before this upload}"""
    v = version(name)
    d = dataset_dir(TMP, name)
    with zipfile.ZipFile(d / "photos.zip", "w", zipfile.ZIP_STORED) as z:
        for f, arc in files:
            z.write(f, arc)
    if extra:
        (d / extra[0]).write_text(extra[1])
    publish(d, note, "zip")
    (d / "photos.zip").unlink()  # up now; todo.txt stays to tell a restart this dataset is up already
    return {name: v}


# ---- stages -----------------------------------------------------------------------------------------------------------
def sam(s):
    """masks of the photos without one"""
    marks = json.loads((s.root / "marks.json").read_text()) if (s.root / "marks.json").exists() else {}
    manual = {Path(r["file"]).stem for r in csv.DictReader(open(s.sam / "manifest.csv")) if r["points"] == "manual"} if (s.sam / "manifest.csv").exists() else set()
    todo = sorted((s.stems(s.photos, "jpg") - s.stems(s.masks, "png") - set(s.sam_rows())  # a photo SAM found no page on is not redone
                   | set(marks) - manual) & s.stems(s.photos, "jpg"))  # a marked photo is redone once with its manual points
    print(s.name, "sam:", len(todo), "photos without a mask", flush=True)
    if not todo:
        return
    fresh, run = {}, None
    if staged(PHOTOS_DS) != todo:  # else these photos are up already
        fresh = zip_dataset(PHOTOS_DS, [(s.photos / f"{t}.jpg", f"{t}.jpg") for t in todo], f"{s.name}: {len(todo)} photos", ("todo.txt", "\n".join(todo) + "\n"))
    if not any(x in kernel_states([f"{USER}/{SAM_K}"]).get(f"{USER}/{SAM_K}", "") for x in ("running", "queued")):  # a restart
        run = push(SAM_K, SCRIPT.format(min_area=0.45, marks={k: marks[k] for k in todo if k in marks}), [PHOTOS_DS], fresh, models=["pavel9860/sam3/pytorch/default/1"])
    tmp = wait(SAM_K, run)
    s.masks.mkdir(parents=True, exist_ok=True)
    got = [f for f in tmp.rglob("masks/*.png") if f.stem in todo]  # not the sam3 code's own pictures, nor an older run's other photos
    for f in got:
        shutil.move(str(f), s.masks / f.name)
    rows = next(tmp.rglob("manifest.csv")).read_text().splitlines()
    (tmp / "todo.csv").write_text("\n".join([rows[0]] + [r for r in rows[1:] if Path(r.split(",")[0]).stem in todo]) + "\n")
    append_manifest(tmp / "todo.csv", s.sam / "manifest.csv")
    f = s.root / "maps_raw" / "maps.csv"  # a new mask: its photo is indexed again
    if f.exists():
        f.write_text("".join(r for r in f.read_text().splitlines(True) if r.split(",")[0] not in {g.stem for g in got}))
    shutil.rmtree(tmp)
    print(s.name, "sam:", len(got), "masks of", len(todo), flush=True)


def code():
    """the detector's code and the model: tools/, train/, best.pt -> {CODE: the version before}"""
    v = version(CODE)
    d = dataset_dir(TMP, CODE)
    for sub in ("tools", "train"):
        shutil.copytree(NN / "src" / sub, d / sub, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(MODEL, d / "best.pt")
    publish(d, f"model {MODEL.parent.name}", "zip")
    return {CODE: v}


def detect(s, limit=0):
    """crossings of the photos with a mask and no dots"""
    todo = sorted(s.stems(s.masks, "png") & s.stems(s.photos, "jpg") - s.stems(s.dots / "csv", "csv"))[: limit or None]
    print(s.name, "detect:", len(todo), "photos", flush=True)
    if not todo:
        return
    on = set(staged(PHOTOS_DS))
    up = [t for t in todo if t not in on]
    files = [(s.photos / f"{t}.jpg", f"{t}.jpg") for t in up] + [(s.masks / f"{t}.png", f"{t}.png") for t in todo]  # every mask: small
    fresh = {}
    if staged(DET_DS) != todo:  # else this dataset is up already
        fresh = zip_dataset(DET_DS, files, f"{s.name}: {len(up)} photos + {len(todo)} masks", ("todo.txt", "\n".join(todo) + "\n"))
    ds = [CODE, DET_DS] + ([PHOTOS_DS] if set(todo) & on else [])
    tmp = wait(DET_K, push(DET_K, DETECT, ds, fresh | code()))
    (s.dots / "csv").mkdir(parents=True, exist_ok=True)
    got = list(tmp.rglob("csv/*.csv"))
    for f in got:
        shutil.move(str(f), s.dots / "csv" / f.name)
    append_manifest(next(tmp.rglob("dots/manifest.csv")), s.dots / "manifest.csv")
    shutil.rmtree(tmp)
    print(s.name, "detect:", len(got), "of", len(todo), flush=True)


def pitch_short(maps, photos, n=20):
    """mm between the columns: the square (2.00699) or the fit print (1.98021), whichever the maps' 3D edges match better"""
    sys.path.insert(0, str(NN / "src" / "tools"))
    import alias_correct as ac
    import numpy as np

    err = {1.0: [], 1.98021 / 2.00699: []}
    for f in sorted((maps / "csv").glob("*.csv"))[:: max(1, len(list((maps / "csv").glob("*.csv"))) // n)][:n]:
        m = ac.read_map(f, photos)
        if ac.lattice(m) is None:
            continue
        for r in err:
            err[r].append(ac.solve(m["xy"], m["conf"], m["rc"], [np.arange(ac.SHAPE[0]) * r, np.arange(ac.SHAPE[1]) * 1.0])[1])
    med = {r: float(np.median(v)) for r, v in err.items()}
    print("pitch probe, median edge error:", {round(r * ac.PITCH_MM, 5): round(v * 100, 3) for r, v in med.items()}, flush=True)
    return min(med, key=med.get) * ac.PITCH_MM


def maps(s):
    """lattice index (build_maps.py), pages under MIN_AREA dropped, then the line pattern off + 3D (alias_correct.py)"""
    py, raw, out = sys.executable, s.root / "maps_raw", s.root / "maps3d"
    env = dict(__import__("os").environ, OMP_NUM_THREADS="1")
    subprocess.run([py, "-u", NN / "src/maps3d/build_maps.py", s.dots, s.photos, raw, "--masks", s.masks, "--max-missing", "100", "--workers", str(WORKERS)],
                   check=True, env=env)
    area = s.sam_rows()
    small = [f for f in (raw / "csv").glob("*.csv") if area.get(f.stem, 0) < MIN_AREA]
    for f in small:
        f.unlink()
    print(s.name, "maps:", len(small), "pages under", MIN_AREA, "of the frame dropped", flush=True)
    again = (out / "pitch.json").exists()  # the maps solved already stay (alias_correct.py): with their offsets and pitch
    pitch = json.loads((out / "pitch.json").read_text())["pitch_short_mm"] if again else pitch_short(raw, s.photos)
    subprocess.run([py, "-u", NN / "src/tools/alias_correct.py", raw, s.photos, out, "--pitch-short", f"{pitch:.5f}", "--workers", str(WORKERS)]
                   + ["--own"] * (s.name in OWN), check=True, env=env)
    (out / "pitch.json").write_text(json.dumps(dict(pitch_short_mm=pitch, pitch_long_mm=2.00699)))


def status(s):
    n = lambda d, e: len(s.stems(d, e))
    print(s.name, dict(photos=n(s.photos, "jpg"), masks=n(s.masks, "png"), dots=n(s.dots / "csv", "csv"),
                       maps_raw=n(s.root / "maps_raw" / "csv", "csv"), maps3d=n(s.root / "maps3d" / "csv", "csv"),
                       **kernel_states([f"{USER}/{SAM_K}", f"{USER}/{DET_K}"])))


def clean():
    """deletes every grid- kernel and dataset on Kaggle but the pipeline's own"""
    k, keep = api(), {SAM_K, DET_K, PHOTOS_DS, DET_DS, CODE}
    for x in k.kernels_list(mine=True, search="grid-", page_size=100):
        if x.ref.split("/")[1].startswith("grid-") and x.ref.split("/")[1] not in keep:
            k.kernels_delete(x.ref, no_confirm=True)
            print("deleted kernel", x.ref, flush=True)
    for x in k.dataset_list(mine=True, search="grid-"):
        if x.ref.split("/")[1].startswith("grid-") and x.ref.split("/")[1] not in keep:
            k.dataset_delete(USER, x.ref.split("/")[1], no_confirm=True)
            print("deleted dataset", x.ref, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["all", "sam", "detect", "maps", "status", "clean"])
    ap.add_argument("--set", nargs="+", default=["v3", "v2"], choices=list(SETS))
    ap.add_argument("--limit", type=int, default=0, help="detect: only the first N photos (a test)")
    a = ap.parse_args()
    if a.cmd == "clean":
        raise SystemExit(clean())
    stages = dict(sam=[sam], detect=[lambda s: detect(s, a.limit)], maps=[maps], status=[status], all=[sam, detect, maps])[a.cmd]
    for name in a.set:
        for f in stages:
            f(Set(name))
