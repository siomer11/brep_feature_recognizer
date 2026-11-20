#!/usr/bin/env bash
# Run the audited official training/validation matrix. Locked tests are separate.
set -euo pipefail

cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-.runtime/env/bin/python}"
archive="${1:-data/downloads/data2.zip}"
run_root="${2:-outputs/official_runs}"
partition="${MF_INST_PARTITION:-data/MFInstseg_partition}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

"$python_bin" scripts/import_mfinstseg_archive.py "$archive" --output data/MFInstSeg --partition-dir "$partition"
"$python_bin" scripts/audit_mfinstseg.py --dataset-root data/MFInstSeg --partition-dir "$partition" \
  --output-dir "$run_root/audit" --train-parts 3000 --val-parts 500 --test-parts 1000 --parse-step
"$python_bin" scripts/run_experiments.py --manifest "$run_root/audit/manifest.json" \
  --output-dir "$run_root" --device cuda --execute --resume
"$python_bin" scripts/evaluate_selected_instances.py --matrix "$run_root/matrix.json" \
  --output-dir "$run_root/final" --device cuda --evaluate
