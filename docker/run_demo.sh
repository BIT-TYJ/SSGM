#!/bin/bash
# Headless SSGM demo: run SSGM.py on the scene-209 bag, then the analysis scripts.
set -o pipefail
source /opt/ros/noetic/setup.bash
BAG=${SSGM_BAG:-/data/scenenet0_209.bag}
OUT=${SSGM_OUT:-/out}
[ -s "$BAG" ] || /opt/ssgm/docker/fetch_data.sh "$(dirname "$BAG")" || { echo "[demo] RESULT: FAIL (no bag)"; exit 1; }
WORK=$(mktemp -d); cd "$WORK"
mkdir -p on_scenenet_209
# Upstream hard-codes the authors' bag path; patch a copy only.
sed "s#/media/tang/yujie2/dataset/train_0/train/scenenet0_209.bag#${BAG}#" /opt/ssgm/SSGM.py > SSGM.py
cp /opt/ssgm/analyze-scenenet-209.py .
echo "[demo] running SSGM.py (src frame 67) on $BAG"
start=$(date +%s)
python3 SSGM.py > ssgm_stdout.txt 2>&1 || { tail -20 ssgm_stdout.txt; echo "[demo] RESULT: FAIL (SSGM.py crashed)"; exit 1; }
echo "[demo] SSGM.py done in $(( $(date +%s) - start )) s; $(grep -c 'th frame' ssgm_stdout.txt) frame lines"
RES=$(ls on_scenenet_209/*ours.txt | head -1)
cp "$RES" result.txt
echo "[demo] queries written: $(grep -c 'frame query' result.txt)"
python3 analyze-scenenet-209.py | tee analyze.txt
python3 /opt/ssgm/docker/eval_pr.py result.txt | tee eval.txt
mkdir -p "$OUT" 2>/dev/null && cp result.txt ssgm_stdout.txt analyze.txt eval.txt "$OUT"/ 2>/dev/null
AREA=$(grep -o 'curve is: [0-9.]*' analyze.txt | awk '{print $3}')
if [ -n "$AREA" ] && python3 -c "import sys; sys.exit(0 if float('$AREA')>0.5 else 1)"; then
  echo "[demo] RESULT: PASS (P-R area $AREA)"
else
  echo "[demo] RESULT: FAIL (P-R area ${AREA:-n/a})"; exit 1
fi
