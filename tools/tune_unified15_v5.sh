#!/usr/bin/env bash
# Default run loads configs/selected/<city>.yaml and scores that frozen setting.
# Pass --train to start a new V5 search. There is intentionally no multi-GPU dispatcher.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-9]+$ ]]; then
  echo 'Expose exactly one physical GPU, e.g. CUDA_VISIBLE_DEVICES=2' >&2
  exit 2
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source_run="${V2_RUN:-results/unified15_tuned_v2/_shared/20270102-154453-3ed77d37}"
exec python -m surdpoi.factor_run "$source_run" --device cuda:0 "$@"
