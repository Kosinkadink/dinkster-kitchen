#!/bin/bash
# One environment with PyTorch; the traced adef777 wheel unpacked twice beside it, and the
# candidate's flash_attention.py laid over the second copy. Run once.
set -eu
L="$1"; export PIP_CACHE_DIR="$L/pipcache" PIP_DISABLE_PIP_VERSION_CHECK=1 TMPDIR="$L/tmp"
mkdir -p "$L/tmp"
python3.12 -m venv "$L/venv"
"$L/venv/bin/python" -m pip install -q torch==2.15.0 numpy packaging
W="$L/traced/dinkster_kitchen-0.2.45.post1-cp312-abi3-manylinux_2_39_x86_64.whl"
for arm in reference candidate; do "$L/venv/bin/python" -m pip install -q --no-deps --target "$L/$arm" "$W"; done
git -C "$L/kitchen" show e5c9a4289e281afed1641b1f7ea0ee1a1a54fa34:dinkster_kitchen/flash_attention.py > "$L/candidate/dinkster_kitchen/flash_attention.py"
"$L/venv/bin/python" -m pip freeze > "$L/setup-freeze.txt"
( cd "$L" && for arm in reference candidate; do find $arm -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum; done ) > "$L/setup-files.sha256"
echo SETUP-DONE
