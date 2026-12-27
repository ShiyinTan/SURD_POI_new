#!/usr/bin/env bash
# Keep CPU and GPU environments independent on shared workstations.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-cuda}" in
  cuda) wheel=cu126 ;;
  cpu) wheel=cpu ;;
  *) echo 'Usage: bash setup.sh [cuda|cpu]' >&2; exit 2 ;;
esac
python_bin="${PYTHON_BIN:-python3.12}"
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3,12), "Use Python 3.12"'
command -v "${CXX:-c++}" >/dev/null || { echo 'Install a C++17 compiler first.' >&2; exit 1; }
envdir=".venv-paper-$wheel"
"$python_bin" -m venv "$envdir"
py="$envdir/bin/python"
"$py" -m pip install "torch==2.14.1+$wheel" --index-url "https://download.pytorch.org/whl/$wheel"
"$py" -m pip install -r requirements-ppt17.txt
"$py" -m pip check
"$py" - "$wheel" <<'PY'
import sys
import torch
from surdpoi.data.native import build
if sys.argv[1] != "cpu" and not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable. Check the NVIDIA driver and CUDA_VISIBLE_DEVICES.")
build()
from surdpoi.data._global_stream import Stream
print("PyTorch", torch.__version__, "·", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
PY
echo "Ready. Run source $envdir/bin/activate"
