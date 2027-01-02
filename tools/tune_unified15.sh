#!/usr/bin/env bash
# Run from the repository root. Use a single physical GPU in CUDA_VISIBLE_DEVICES.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:-$PWD/results/unified15_tuned}"
DATA="${DATA:-$PWD/replay_data}"
DEVICE="${DEVICE:-cuda:0}"
if (( $# > 1 )); then
    echo "Usage: bash tools/tune_unified15.sh [previous-run-directory]" >&2
    exit 2
fi
BASE="$(python - "${1:-}" <<'PY'
import json, sys
from pathlib import Path

def eligible(p):
    if not (p/'complete.json').is_file() or not (p/'unified.json').is_file():
        return False
    spec = json.loads((p/'unified.json').read_text())
    return ('search' not in spec and spec['recipe']['protocol'] == 'past'
            and len(spec['cities']) == 15 and spec['kernel_n']==665555
            and spec['test_n']==171568 and (p/'shared/kernel.pt').is_file())

root=Path('results/unified15_past/_shared')
paths=[Path(sys.argv[1])] if sys.argv[1] else root.glob('*')
runs=[p.resolve() for p in paths if eligible(p)]
if len(runs)!=1:
    raise SystemExit('Specify exactly one completed past run as argument. Matches: '+str(runs))
print(runs[0])
PY
)"
echo "Base run: $BASE"
if [[ "$DEVICE" == cuda:* ]]; then
    python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1, "Select one available GPU with CUDA_VISIBLE_DEVICES"'
fi
if [[ -n "${RESUME:-}" ]]; then
    RUN="$(realpath "$RESUME")"
    python - "$RUN" "$BASE" <<'PY'
import json,sys
from pathlib import Path
run=Path(sys.argv[1])
if not (run/'shared_source.json').is_file() or json.loads((run/'shared_source.json').read_text())['source'] != sys.argv[2]:
    raise SystemExit('Resume with the same base run')
PY
    OUT="$(dirname "$(dirname "$RUN")")"
    args=(--resume "$RUN")
else
    args=(--protocol past --search "${SEARCH:-configs/unified_search.yaml}" --reuse-shared "$BASE" --out "$OUT")
    python main.py unified "${args[@]}" --plan
fi
mkdir -p "$OUT"
LOG="$(mktemp "$OUT/train_XXXXXXXX.log")"
python -u main.py unified "${args[@]}" --device "$DEVICE" --data "$DATA" 2>&1 | tee "$LOG"
if [[ -z "${RESUME:-}" ]]; then
    RUN="$(sed -n 's/^[[:space:]]*Run[[:space:]]\+//p' "$LOG" | head -n 1)"
fi
[[ -n "$RUN" && -f "$RUN/complete.json" ]]
python audit_joint.py "$RUN" | tee "$RUN/audit.log"
python -m surdpoi.compare_search "$BASE" "$RUN"
echo "Comparison: $RUN/comparison.md"
echo "Validation: $RUN/search.csv"
echo "All runs: $OUT/summary.md"
