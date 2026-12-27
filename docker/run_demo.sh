#!/usr/bin/env bash
# Headless demo: cartpole swing-up, cylinder push and LEAP cube rotation with CEM, against no control ("hold").
set -euo pipefail
out="${OUT_DIR:-$(mktemp -d)}"
python docker/closed_loop.py cartpole --optimizers cem hold --seeds 3 --seconds 10 --out "$out"
python docker/closed_loop.py cylinder_push --optimizers cem hold --seeds 3 --seconds 30 --out "$out"
python docker/closed_loop.py leap_cube --optimizers cem hold --seeds 1 --seconds 10 --out "$out"
python docker/evaluate.py "$out" --demo
