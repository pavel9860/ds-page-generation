#!/bin/bash
# DS V3.3, one run, resumable (LOG: the log dir; run as  nohup tools/ds_run.sh >> $LOG/ds.log 2>&1 &,  watched by tools/ds_watch.sh): maps (index + alias + 3D, solved maps kept) -> selection (once) -> usable real maps 256x360 -> manifest / plan -> retype -> shards, uploaded part by part
set -euo pipefail
cd /run/media/p/D/BUISNESS/pages_generation
PY=.venv/bin/python S=${LOG:-$HOME/.cache/ds_build}; mkdir -p $S
eval "$($PY -c 'import sys; sys.path.insert(0, "tools"); import build_ds as b; from dspages.config import UVTM; from dspages.prep import realmaps as r; print(f"G={UVTM}/GridPages W={b.WORK} M={r.OUT} C={r.SRC}")')"  # the paths of dspages.config (DS_VERSION)
if [ ! -f $M/qc.json ]; then  # the 256x360 maps built: the 3D maps are not touched again
while pgrep -f "grid_process.py maps" >/dev/null; do sleep 60; done  # a maps run started apart
echo "$(date) maps"; $PY -u tools/grid_process.py maps --set v2 v3 >> $S/pipeline.log 2>&1
fi
for v in v2 v3; do [ -f $G/GridPages_$v.0/maps3d/report.json ] || { echo "no 3D report for $v"; exit 1; }; done
$PY - <<'P' || { echo "$(date) selection"; OMP_NUM_THREADS=6 $PY -m dspages.ingest.select pick --n 158000 --table pages_selection; }
import sqlite3; from dspages.config import Paths
assert sqlite3.connect(f"file:{Paths().layouts}/info/manifest.sqlite?mode=ro", uri=True).execute("select count(*) from pages_selection").fetchone()[0] == 158000
P
[ -f $M/qc.json ] || { echo "$(date) real maps"; $PY -m dspages.prep.realmaps --sets $G/GridPages_v2.0 $G/GridPages_v3.0 --src $C --out $M --plain --workers 6; }
[ -f $W/plan.jsonl ] || { echo "$(date) manifest"; $PY -u tools/build_ds.py manifest --maps $M; rm -f $W/retyped; }
[ -f $W/retyped ] || { echo "$(date) retype"; $PY -u tools/build_ds.py retype && touch $W/retyped; }  # once per plan, also after a restart between the two
echo "$(date) build + upload"; $PY -u tools/build_ds.py build
echo "$(date) done"
