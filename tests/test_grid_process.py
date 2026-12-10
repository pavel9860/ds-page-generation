"""tools/grid_process.py: the Kaggle kernel scripts it writes are valid Python; the SAM one takes the manual points."""
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import grid_process as gp  # noqa: E402


def test_kernel_scripts_compile():
    ast.parse(gp.DETECT)
    src = gp.SCRIPT.format(min_area=0.45, marks={"IMG_1": [[0.3, 0.5], [0.7, 0.5]]})
    ast.parse(src)
    assert "'IMG_1': [[0.3, 0.5], [0.7, 0.5]]" in src


def test_detect_reads_its_own_todo():
    """grid-photos has a todo.txt too: the detect kernel must read the one of its own dataset"""
    assert 'find("/kaggle/input/**/grid-detect-photos/todo.txt")' in gp.DETECT
