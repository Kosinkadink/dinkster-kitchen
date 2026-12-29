#!/bin/bash
# The one-call timing of whole and partial at the rank shape with the calling thread spinning
# for 0, 20, 100 and 500 microseconds between the wait for the device and the call, for both
# installs in alternating order. Usage as launch.sh.
L="$1"; OUT="$2"; PAIRS=${PAIRS:-2}; CORE=${CORE:-2}
H=$(dirname "$(readlink -f "$0")")/run.py
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$L/tmp"
mkdir -p "$OUT" "$TMPDIR"; cd "$OUT" || exit 2
date -u +"began %FT%TZ"
nvidia-smi --query-gpu=name,uuid,memory.used,memory.total --format=csv,noheader
for pair in $(seq 1 "$PAIRS"); do
  if [ $((pair % 2)) = 1 ]; then order="reference candidate"; else order="candidate reference"; fi
  for arm in $order; do
    s=$(date +%s)
    PYTHONPATH="$L/$arm" timeout 900 "$L/venv/bin/python" -u "$H" --mode settle --name "settle$pair-$arm" --out "$OUT" --core "$CORE" --calls 100 --warm 10 > "$OUT/settle$pair-$arm.log" 2>&1
    code=$?
    echo "=== settle$pair-$arm: exit $code after $(( $(date +%s) - s )) s"
    [ $code = 0 ] || { echo "STOP: settle$pair-$arm"; exit 4; }
  done
done
date -u +"ended %FT%TZ"
echo LAUNCH-DONE
