#!/bin/bash
# The checks of run.py for both installs, then timing processes in alternating order, each alone
# on the one claimed device.
# Usage: launch.sh <prepared directory> <output directory>
# The prepared directory holds venv/, reference/ and candidate/: one wheel unpacked twice, with
# the candidate's flash_attention.py laid over the second copy. It is prepared once before this
# runs and is not examined here. PROBE=1 runs the checks and one short timing pair.
L="$1"; OUT="$2"; PAIRS=${PAIRS:-6}; CORE=${CORE:-2}
H=$(dirname "$(readlink -f "$0")")/run.py
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$L/tmp"
mkdir -p "$OUT" "$TMPDIR"; cd "$OUT" || exit 2
date -u +"began %FT%TZ"
nvidia-smi --query-gpu=name,uuid,memory.used,memory.total --format=csv,noheader
run() {
  name=$1; arm=$2; shift 2; s=$(date +%s)
  PYTHONPATH="$L/$arm" timeout 1500 "$L/venv/bin/python" -u "$H" --name "$name" --out "$OUT" "$@" > "$OUT/$name.log" 2>&1
  code=$?
  echo "=== $name: exit $code after $(( $(date +%s) - s )) s"
  return $code
}
run check-reference reference --mode check || { echo "STOP: check-reference"; exit 3; }
run check-candidate candidate --mode check || { echo "STOP: check-candidate"; exit 3; }
run check-candidate-no-raw-stream candidate --mode check --no-raw-stream || { echo "STOP: no raw stream"; exit 3; }
if [ -n "$PROBE" ]; then PAIRS=1; EXTRA="--calls 20 --blocks 20 --warm 5"; fi
for pair in $(seq 1 "$PAIRS"); do
  if [ $((pair % 2)) = 1 ]; then order="reference candidate"; else order="candidate reference"; fi
  for arm in $order; do
    run "time$pair-$arm" "$arm" --mode time --core "$CORE" $EXTRA || { echo "STOP: time$pair-$arm"; exit 4; }
  done
done
date -u +"ended %FT%TZ"
echo LAUNCH-DONE
