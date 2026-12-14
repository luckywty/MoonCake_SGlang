#!/usr/bin/env bash
# Set up the worker toolchain without changing the caller's shell or frozen Python code.
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
venv="${MINISGL_VENV:-/root/.venv}"
export PATH="$venv/bin:$PATH"
export PYTHONPATH="$here/../../../python${PYTHONPATH:+:$PYTHONPATH}"
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1

if [[ -z "${CUDA_HOME:-}" && -x /usr/local/cuda/bin/nvcc ]]; then
    export CUDA_HOME=/usr/local/cuda
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
fi

for arg in "$@"; do
    if [[ "$arg" == --execute || "$arg" == --preflight-only ]]; then
        if ! ninja --version >/dev/null; then
            echo "无法运行 ninja，请检查 $venv/bin 和 PATH。尚未启动 Worker。" >&2
            exit 1
        fi
        break
    fi
done

exec "$venv/bin/python" "$here/run_matrix.py" "$@"
