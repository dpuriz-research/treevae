#!/usr/bin/env bash
# Find a python that actually has this project's dependencies, and exec it.
#
# WHY THIS EXISTS: on DSI there may be no `python` on PATH at all (the login
# node), and the COMPUTE node images differ from each other -- `python3` has
# torch on some and not others, which once killed half an array instantly.
# gold.sbatch carries this same search inline for that reason; this is the same
# order, usable from the shell so you never have to hardcode an env path.
#
# Usage:
#   ./experiments/py.sh experiments/preflight_sec331.py
#   ./experiments/py.sh experiments/sec331_scoreboard.py --promote
#   ./experiments/py.sh -c 'import torch; print(torch.__version__)'
#   ./experiments/py.sh --which          # just print the interpreter it found
#
# REQUIRE=... overrides what must be importable (default "torch, pandas"):
#   REQUIRE='torch, pandas, sklearn' ./experiments/py.sh experiments/sec331_scoreboard.py
set -euo pipefail

REQUIRE="${REQUIRE:-torch, pandas}"

CANDIDATES=()
[ -n "${PY:-}" ] && CANDIDATES+=("${PY}")
[ -n "${CONDA_PREFIX:-}" ] && CANDIDATES+=("${CONDA_PREFIX}/bin/python")
for env_glob in "${HOME}"/miniconda3/envs/*/bin/python \
                "${HOME}"/anaconda3/envs/*/bin/python \
                "${HOME}"/.conda/envs/*/bin/python \
                "${HOME}"/mambaforge/envs/*/bin/python \
                "${HOME}"/miniforge3/envs/*/bin/python \
                "${HOME}"/Applications/miniconda3/envs/*/bin/python \
                "${HOME}"/Applications/anaconda3/envs/*/bin/python; do
  [ -x "${env_glob}" ] && CANDIDATES+=("${env_glob}")
done
for base in "${HOME}"/miniconda3/bin/python "${HOME}"/anaconda3/bin/python; do
  [ -x "${base}" ] && CANDIDATES+=("${base}")
done
CANDIDATES+=(python3 python)

# TWO-STAGE PROBE. The obvious `python -c "import torch"` test costs a REAL
# torch import per candidate -- 2s warm, and commonly 30-120s on a cold NFS
# $HOME -- paid once for every candidate that does NOT work before reaching one
# that does. With a few conda envs under $HOME that is minutes of invisible
# startup before the script prints anything. importlib.util.find_spec LOCATES a
# module without executing it (0.01s), so stage 1 rejects cheaply; stage 2 then
# does ONE real import on the shortlisted interpreter, because find_spec would
# also accept a broken install (a bad .so locates fine and fails on import).
MODS=$(printf '%s' "${REQUIRE}" | tr -d ' ')
PROBE="import importlib.util as u, sys; sys.exit(0 if all(u.find_spec(m) for m in '${MODS}'.split(',')) else 1)"

FOUND=""
for c in "${CANDIDATES[@]}"; do
  command -v "$c" >/dev/null 2>&1 || continue
  "$c" -c "${PROBE}" >/dev/null 2>&1 || continue          # cheap: no import
  if "$c" -c "import ${REQUIRE}" >/dev/null 2>&1; then    # honest: one import
    FOUND="$c"; break
  fi
done

if [ -z "${FOUND}" ]; then
  echo "FATAL: no python with '${REQUIRE}' found." >&2
  echo "       Tried: ${CANDIDATES[*]}" >&2
  echo "       A \$HOME conda env is the portable fix (it is shared across nodes):" >&2
  echo "         conda create -n genai python=3.10" >&2
  echo "         conda activate genai && pip install -r requirements.txt" >&2
  exit 1
fi

if [ "${1:-}" = "--which" ]; then
  echo "${FOUND}"
  "${FOUND}" --version
  exit 0
fi

exec "${FOUND}" "$@"
