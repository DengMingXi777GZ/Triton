#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root inside Ubuntu/WSL2. Override PYTHON_VERSION or
# TORCH_INDEX_URL when the local driver/hardware needs a different official build.
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
TORCH_VERSION="${TORCH_VERSION:-2.13.0}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is missing. Install it from https://docs.astral.sh/uv/ then rerun." >&2
  exit 1
fi

uv sync --locked --python "${PYTHON_VERSION}" --extra course --extra quality
uv pip install --python .venv/bin/python "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX_URL}"
source .venv/bin/activate

python scripts/doctor.py --require-gpu --smoke-test
python -m pytest tests labs/lab00_addressing/test_solution.py --impl solution -q

echo "Bootstrap complete. Activate later with: source .venv/bin/activate"
