#!/usr/bin/env bash
# Locate a portable Python environment, then validate the HMC-QC zoo.  Use this
# instead of a bare `python` command on DSI, where Python is not on PATH and the
# compute-node system images do not all carry torch/pandas.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"

CANDIDATES=()
[ -n "${PY:-}" ] && CANDIDATES+=("${PY}")
[ -n "${CONDA_PREFIX:-}" ] && CANDIDATES+=("${CONDA_PREFIX}/bin/python")
for candidate in "${HOME}"/miniconda3/envs/*/bin/python \
                 "${HOME}"/anaconda3/envs/*/bin/python \
                 "${HOME}"/.conda/envs/*/bin/python \
                 "${HOME}"/mambaforge/envs/*/bin/python \
                 "${HOME}"/miniforge3/envs/*/bin/python; do
  [ -x "${candidate}" ] && CANDIDATES+=("${candidate}")
done
for candidate in "${HOME}"/miniconda3/bin/python \
                 "${HOME}"/anaconda3/bin/python; do
  [ -x "${candidate}" ] && CANDIDATES+=("${candidate}")
done
CANDIDATES+=(python3 python)

PYTHON_BIN=""
for candidate in "${CANDIDATES[@]}"; do
  command -v "${candidate}" >/dev/null 2>&1 || continue
  if "${candidate}" -c 'import torch, pandas' >/dev/null 2>&1; then
    PYTHON_BIN="${candidate}"
    break
  fi
done

if [ -z "${PYTHON_BIN}" ]; then
  echo "FATAL: no Python interpreter with torch+pandas was found." >&2
  echo "If your environment has a different location, rerun with:" >&2
  echo "  PY=/absolute/path/to/python bash experiments/preflight_hmc_qc_zoo.sh" >&2
  exit 1
fi

echo "python: ${PYTHON_BIN}  ($("${PYTHON_BIN}" --version 2>&1))"
ARGS=(--validate)
[ "${CHECK_DATA_TREE:-1}" = "1" ] && ARGS+=(--check-data-tree)
exec "${PYTHON_BIN}" experiments/build_hmc_qc_zoo.py "${ARGS[@]}"
