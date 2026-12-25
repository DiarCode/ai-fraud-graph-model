#!/usr/bin/env bash
# Reproduce the corrected experiments. Run from the revision directory.
set -euo pipefail

PY="uv run --with pandas --with numpy --with scikit-learn --with lightgbm --with networkx --with scipy --with torch --with matplotlib python3"

echo "[1/10] Elliptic structural features and coverage gate"
$PY elliptic_features.py

echo "[2/10] Corrected Elliptic utility (6 arms, 3 seeds)"
$PY exp1_elliptic_v2.py

echo "[3/10] Append-future gate on the corrected synthetic pipeline"
$PY test_append_future_v2.py

echo "[4/10] Corrected synthetic utility (5 arms, 3 seeds)"
$PY exp1_synthetic_v2.py

echo "[5/10] Leakage decomposition (4 arms, 3 seeds)"
$PY exp2_leakage_v2.py

echo "[6/10] Two-level seed and block bootstrap"
$PY bootstrap_v2.py

echo "[7/10] Label-free synthetic compatibility"
$PY exp2_compat_synthetic_v2.py

echo "[8/10] Point-in-time Elliptic compatibility and adaptation"
$PY exp2_exp3_elliptic_v2.py

echo "[9/10] Optional PaySim matured-degree sensitivity (not used in the paper; long)"
# $PY paysim_v2_sensitivity.py

echo "[10/10] Calibration and verification"
$PY exp4_calibration_v2.py
$PY verify_revision.py

echo "Done. Results in results/, figures in figures/."
