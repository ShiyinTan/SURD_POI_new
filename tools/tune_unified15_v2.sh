#!/usr/bin/env bash
# Run the second search in its own results directory, leaving the first search intact.
set -euo pipefail
cd "$(dirname "$0")/.."
export SEARCH="$PWD/configs/unified_search_v2.yaml"
export OUT="${OUT:-$PWD/results/unified15_tuned_v2}"
exec bash tools/tune_unified15.sh "$@"
