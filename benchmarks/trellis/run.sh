#!/usr/bin/env bash
# Run a benchmark or pytest against one tree exported by prepare.py.
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
root=$(cd "${1:?Source tree required}" && pwd)
tool=${2:?Benchmark filename or pytest required}
shift 2
test -f "$root/convert.py"
export PYTHONPATH="$root:$root/tests"
export TORCH_EXTENSIONS_DIR="$root/.torch-extensions"
export ROCBLAS_USE_HIPBLASLT=0 ROCBLAS_USE_HIPBLASLT_BATCHED=0 ROCBLAS_DEFAULT_ATOMICS_MODE=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HIPBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=1
unset EXL3_QT_OPTIMIZED
cd "$root"
# Build before timing and guard against a wheel shadowing the local extension.
python - <<'PY'
from importlib.util import find_spec
from pathlib import Path
if find_spec("exllamav3_ext"):
    raise RuntimeError("Use an environment without an installed exllamav3_ext")
from exllamav3.ext import exllamav3_ext as ext
if not Path(ext.__file__).resolve().is_relative_to(Path(".torch-extensions").resolve()):
    raise RuntimeError(f"Unexpected extension {ext.__file__}")
PY
if [[ "$tool" == pytest ]]; then
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest "$@"
elif [[ "$tool" == convert.py ]]; then
    unset HIPBLAS_WORKSPACE_CONFIG CUBLAS_WORKSPACE_CONFIG ROCBLAS_USE_HIPBLASLT
    unset ROCBLAS_USE_HIPBLASLT_BATCHED ROCBLAS_DEFAULT_ATOMICS_MODE PYTHONHASHSEED
    python -u convert.py "$@"
else
    python "$kit/$tool" "$@"
fi
