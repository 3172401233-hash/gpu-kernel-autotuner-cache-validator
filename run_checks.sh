#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python3 -m compileall -q gpu_autotune_validator tests
python3 -m unittest discover -s tests -v
python3 -m gpu_autotune_validator acceptance --strict --output artifacts/gpu-autotuner-report.json
