#!/usr/bin/env bash
# Train one task configuration from pretrained weights, then write + score val and test
# predictions for every checkpoint-selection rule that task has (see train.py).
#   bash streaming/run_single_task.sh DATA_ROOT OUT_DIR TASK [MODEL=mbert]
#   TASK = switch | duration | multi
set -euo pipefail
DATA=$1; OUT=$2; TASK=$3; M=${4:-mbert}
HERE=$(cd "$(dirname "$0")" && pwd)
RUN="$OUT/${M}_${TASK}"
mkdir -p "$RUN"
case $TASK in
  switch) RULES="switch" ;;
  duration) RULES="duration" ;;
  multi) RULES="joint switch duration" ;;
esac
python "$HERE/train.py" --data_root "$DATA" --model "$M" --task "$TASK" --out "$RUN" 2>&1 | tee "$RUN/train.log"
for R in $RULES; do
  for S in val test; do
    python "$HERE/predict.py" --data_root "$DATA" --run "$RUN" --split $S --select $R 2>&1 | tee "$RUN/eval_${S}_${R}.txt"
  done
done
echo "FINISHED $TASK"
