#!/usr/bin/env bash
# Reproduce the whole project, from the images to every number and figure in results/:
#
#     pip install -r requirements.txt     (Python 3.13)
#     bash reproduce.sh
#
# Each step skips work that is already done, so the script can be stopped and run again.
# How to get the data, and what each data file holds, is in data/README.md.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}

# 1. Render the 670 synthetic images (about 8 minutes). Skipped if data/images.json exists.
[ -f data/images.json ] || "$PYTHON" stimuli.py

# 2. Download Marigold on the first run, then record every U-Net layer for each sphere.
#    The slow step: about 1.5 hours on an Apple-silicon Mac.
"$PYTHON" extract.py

# 3. Train and test the probes: results/accuracy.csv, summary.json, predictions.npz.
"$PYTHON" probe.py

# 4. Draw the figures: results/*.png and results/slides/*.png.
"$PYTHON" plot.py
"$PYTHON" slides.py
