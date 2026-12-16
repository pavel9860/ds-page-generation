#!/bin/bash
# DS V3.3, one run, resumable (LOG: the log dir; run as  nohup tools/ds_run.sh >> $LOG/ds.log 2>&1 &,  watched by tools/ds_watch.sh): maps (index + alias + 3D, solved maps kept) -> selection (once) -> usable real maps 256x360 -> manifest / plan -> retype -> shards, uploaded part by part
set -euo pipefail
cd /run/media/p/D/BUISNESS/pages_generation
PY=.venv/bin/python G=/run/media/p/D/ML_DS/UVTM/GridPages S=${LOG:-$HOME/.cache/ds_build}; mkdir -p $S
W=/run/media/p/D/ML_DS/UVTM/uv_ds_150k_3.3.0
if [ ! -f $G/maps3d_v2v3/out_v33/qc.json ]; then  # the 256x360 maps built: the 3D maps are not touched again
while pgrep -f "grid_process.py maps" >/dev/null; do sleep 60; done  # a maps run started apart
echo "$(date) maps"; $PY -u tools/grid_process.py maps --set v2 v3 >> $S/pipeline.log 2>&1
fi
for v in v2 v3; do [ -f $G/GridPages_$v.0/maps3d/report.json ] || { echo "no 3D report for $v"; exit 1; }; done
$PY - <<'P' || { echo "$(date) selection"; OMP_NUM_THREADS=6 $PY -m dspages.ingest.select pick --n 158000 --table selection_v33; }
import sqlite3; from dspages.config import Paths
assert sqlite3.connect(f"file:{Paths().layouts}/info/manifest.sqlite?mode=ro", uri=True).execute("select count(*) from selection_v33").fetchone()[0] == 158000
P
[ -f $G/maps3d_v2v3/out_v33/qc.json ] || { echo "$(date) real maps"; $PY -m dspages.prep.realmaps --sets $G/GridPages_v2.0 $G/GridPages_v3.0 --src $G/maps3d_v2v3/src_v33 --out $G/maps3d_v2v3/out_v33 --plain --workers 6; }
[ -f $W/plan.jsonl ] || { echo "$(date) manifest"; $PY -u tools/build_ds.py manifest --maps $G/maps3d_v2v3/out_v33; rm -f $W/retyped; }
[ -f $W/retyped ] || { echo "$(date) retype"; $PY -u tools/build_ds.py retype && touch $W/retyped; }  # once per plan, also after a restart between the two
echo "$(date) build + upload"; $PY -u tools/build_ds.py build
echo "$(date) done"
