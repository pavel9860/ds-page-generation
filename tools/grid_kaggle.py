"""The grid crops (tools/grid_crops.py) on Kaggle CPU kernels: the source as a dataset, one script kernel per seed.

    python tools/grid_kaggle.py package          # build the source zip (embedded in each kernel script)
    python tools/grid_kaggle.py push 1 2 [--n 50000]   # kernels grid-crops-<seed>, one run of 4 worker processes each
    python tools/grid_kaggle.py train [--hours 7.5]   # kernel grid-train: 2 x T4, one model option per GPU, on the crop kernels' outputs
    python tools/grid_kaggle.py status [seeds]   # state of the kernels (crops by seed; `train` by name)
Each kernel writes /kaggle/working/synth_<seed>/<split>/{images/*.jpg (quality 85), gt/*.csv}, meta/ and run.json.
"""

import argparse
import base64
import json
import shutil
import tempfile
from pathlib import Path

from dspages.kaggle_api import USER, api, kernel_status

KERNEL = "grid-crops-{}"
BUILD = Path(tempfile.gettempdir()) / "grid_kaggle" / "grid_src"  # staging, rebuilt by each command
ROOT = Path(__file__).resolve().parents[1]
TRAIN = Path("/run/media/p/D/BUISNESS/nn_cross_detection/src/train")
HW = Path("/run/media/p/D/BUISNESS/handwriting/src/hwsynth")
PIP = "pymupdf quadprog scikit-fem pypardiso regex"
JPEG = 85
WORKERS = 4  # a Kaggle CPU kernel: 4 cores

SCRIPT = '''import base64, io, os, subprocess, sys, zipfile

root = "/kaggle/working/src"
if __name__ == "__main__":  # the worker processes import this file again
    zipfile.ZipFile(io.BytesIO(base64.b64decode(SRC))).extractall(root)
sys.path.insert(0, root)
os.environ["PYTHONPATH"] = root
if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *{pip!r}.split()], check=True)
    import glob

    maps = os.path.dirname(glob.glob("/kaggle/input/**/manifest.csv", recursive=True)[0])  # the real 3D maps: csv/ and manifest.csv
    subprocess.run([sys.executable, "-m", "dspages.prep.realmaps", "--src", maps, "--out", "/kaggle/temp/maps3d", "--plain", "--workers", "{workers}"], check=True)
    sys.argv = ["grid_crops.py", "/kaggle/working/synth_{seed}", "--n", "{n}", "--seed", "{seed}", "--workers", "{workers}", "--jpeg", "{jpeg}", "--maps", "/kaggle/temp/maps3d", "--of", "2", "--border-frac", "0.3", "--hard-frac", "0.3"]
    import grid_crops

    grid_crops.main()
    print("DONE", flush=True)
'''


KEEP = {"cockle_gain.npz", "cockle_targets.json"}  # the data the grid path reads, next to the code


def _keep(d, names):
    return [n for n in names if n == "__pycache__" or (not (Path(d) / n).is_dir() and not n.endswith(".py") and n not in KEEP)]


def package():
    """BUILD/src.zip: the code of dspages and hwsynth (no fonts, tables or models) and grid_crops.py, small enough to sit
    inside the kernel script."""
    shutil.rmtree(BUILD, ignore_errors=True)
    BUILD.mkdir(parents=True)
    tree = BUILD / "tree"
    shutil.copytree(ROOT / "src" / "dspages", tree / "dspages", ignore=_keep)
    shutil.copytree(HW, tree / "hwsynth", ignore=_keep)
    shutil.copy(ROOT / "tools" / "grid_crops.py", tree / "grid_crops.py")
    shutil.copy(TRAIN / "data.py", tree / "data.py")  # dihedral
    shutil.make_archive(str(BUILD / "src"), "zip", tree)
    print(f"{(BUILD / 'src.zip').stat().st_size / 1e6:.2f} MB", flush=True)


def push(seed, n):
    folder = BUILD.parent / KERNEL.format(seed)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    src = base64.b64encode((BUILD / "src.zip").read_bytes()).decode()
    (folder / "kernel.py").write_text(f"SRC = {src!r}\n" + SCRIPT.format(pip=PIP, seed=seed, n=n, workers=WORKERS, jpeg=JPEG))
    (folder / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{USER}/{KERNEL.format(seed)}",
                "title": KERNEL.format(seed),
                "code_file": "kernel.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": False,
                "enable_tpu": False,
                "enable_internet": True,
                "keywords": [],
                "dataset_sources": [f"{USER}/grid-maps3d"],
                "kernel_sources": [],
                "competition_sources": [],
                "model_sources": [],
            }
        )
    )
    print(api().kernels_push(str(folder)), flush=True)


TRAIN_SCRIPT = '''import base64, glob, io, os, subprocess, sys, time, zipfile

W, root = "/kaggle/working", "/kaggle/working/train_src"
zipfile.ZipFile(io.BytesIO(base64.b64decode(SRC))).extractall(root)
data = sorted(glob.glob("/kaggle/input/notebooks/*/grid-crops-*/_output_.zip"))  # read in place, never unpacked
assert len(data) == 2, f"expected the 2 crop kernel outputs, found {{data}}"
print("data:", data, flush=True)
jobs = {{  # one model option per GPU
    "detector_hires": ["train_grid.py", f"{{W}}/detector_hires", *data, "--hours", "{hours}", "--hires_offset", "--bs", "16"],
    "refine": ["refine.py", f"{{W}}/refine", *data, "--hours", "{hours}"],
}}
procs = {{}}
for gpu, (name, argv) in enumerate(jobs.items()):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=root, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    procs[name] = subprocess.Popen([sys.executable, "-u", f"{{root}}/{{argv[0]}}", *argv[1:]], env=env, stdout=open(f"{{W}}/{{name}}.log", "w"), stderr=subprocess.STDOUT)
while any(p.poll() is None for p in procs.values()):
    time.sleep(600)
    for name in procs:
        print(name, open(f"{{W}}/{{name}}.log").read().strip().split("\\n")[-1], flush=True)
for name, p in procs.items():
    print(name, "exit", p.returncode, flush=True)
assert all(p.returncode == 0 for p in procs.values())
'''


def push_train(hours):
    folder = BUILD.parent / "grid-train"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    tree = BUILD.parent / "train_tree"
    shutil.rmtree(tree, ignore_errors=True)
    tree.mkdir()
    for f in ("model.py", "losses.py", "targets.py", "decode.py", "train_grid.py", "refine.py", "data.py", "optim.py", "infer.py"):
        shutil.copy(TRAIN / f, tree / f)
    shutil.make_archive(str(BUILD.parent / "train_src"), "zip", tree)
    src = base64.b64encode((BUILD.parent / "train_src.zip").read_bytes()).decode()
    (folder / "kernel.py").write_text(f"SRC = {src!r}\n" + TRAIN_SCRIPT.format(hours=hours))
    (folder / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{USER}/grid-train",
                "title": "grid-train",
                "code_file": "kernel.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_tpu": False,
                "enable_internet": False,
                "machine_shape": "NvidiaTeslaT4",
                "keywords": [],
                "dataset_sources": [],
                "kernel_sources": [f"{USER}/{KERNEL.format(s)}" for s in (1, 2)],
                "competition_sources": [],
                "model_sources": [],
            }
        )
    )
    print(api().kernels_push(str(folder)), flush=True)


def status(seeds):
    for s in seeds:
        print(KERNEL.format(s), kernel_status(f"{USER}/{KERNEL.format(s)}"))
    if not seeds:
        print("grid-train", kernel_status(f"{USER}/grid-train"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["package", "push", "train", "status"])
    ap.add_argument("--hours", type=float, default=7.5)
    ap.add_argument("seeds", nargs="*", type=int)
    ap.add_argument("--n", type=int, default=50000)
    a = ap.parse_args()
    if a.cmd == "package":
        package()
    elif a.cmd == "train":
        push_train(a.hours)
    elif a.cmd == "push":
        for s in a.seeds:
            push(s, a.n)
    else:
        status(a.seeds)
