#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${ROOT}/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

if [[ -x "${ROOT}/.venv/bin/ruff" ]]; then
  RUFF_CMD=("${ROOT}/.venv/bin/ruff")
elif command -v ruff >/dev/null 2>&1; then
  RUFF_CMD=("ruff")
elif command -v uvx >/dev/null 2>&1; then
  RUFF_CMD=("uvx" "ruff")
else
  echo "ERROR: ruff not found (.venv/bin/ruff, ruff, or uvx)" >&2
  exit 1
fi

echo "=== [1/7] Data Manifest Fail-Closed Read-Only Verification ==="
"$PYTHON" scripts/fetch_data.py --verify

echo "=== [2/7] Build Raw ARM64+NEON Kernel & 100% Matched C Baselines ==="
mkdir -p build dist
"$PYTHON" silicon/build_ecl_arm64.py dist/ecl_arm64
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -o build/ecl_c baselines/c/ecl_c.c -lm
clang -O3 -mcpu=native -Wall -Wextra -o build/ecl_c_simd baselines/c/ecl_c_simd.c -lm

echo "=== [3/7] Build Deterministic ECL1 Binary Input Tape (under build/) ==="
"$PYTHON" scripts/build_input.py build/ecl_input.bin

echo "=== [4/7] Mach-O Binary, Zero-Import & Codesign Gates ==="
BIN_SIZE="$(stat -f%z dist/ecl_arm64)"
echo "  dist/ecl_arm64 size: ${BIN_SIZE} B (limit: 65536 B)"
if (( BIN_SIZE > 65536 )); then
  echo "ERROR: dist/ecl_arm64 exceeds 65536 B!" >&2
  exit 1
fi
NM_OUT="$(nm -u dist/ecl_arm64)"
if [[ -n "$NM_OUT" ]]; then
  echo "ERROR: dist/ecl_arm64 has undefined imports: $NM_OUT" >&2
  exit 1
fi
echo "  nm -u: empty (rc=0, ZERO libc/libm imports)"
codesign -vvv dist/ecl_arm64

echo "=== [5/7] Re-Run Interleaved Benchmarks & Regenerate Charts ==="
"$PYTHON" scripts/benchmark.py
"$PYTHON" scripts/plot_benchmark.py

echo "=== [6/7] Ruff Lint & Full Pytest Hardening Suite ==="
"${RUFF_CMD[@]}" check scripts/ silicon/ baselines/python/ tests/
"$PYTHON" -m pytest -v tests/test_ecl_silicon.py

echo "=== [7/7] CI Local & Hygiene Check ==="
if [[ -d ".github/workflows" ]]; then
  echo "ERROR: .github/workflows must not exist!" >&2
  exit 1
fi
echo "ALL VERIFICATION GATES PASSED 100%."
