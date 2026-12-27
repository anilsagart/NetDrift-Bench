#!/bin/bash
# NetDrift-Bench dataset toolkit — one-time setup + first profiling run.
# Run: bash setup_and_profile.sh
set -e
cd "$(dirname "$0")"

# --- find a Python >= 3.10 (cesnet-datazoo requirement) ---
PY=""
for cand in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)'; then
      PY="$cand"; break
    fi
  fi
done
if [ -z "$PY" ]; then
  echo "ERROR: No Python >= 3.10 found (cesnet-datazoo requires it)."
  echo "Install one with:   brew install python@3.12"
  echo "  (no Homebrew? install it from https://brew.sh, or get Python from https://www.python.org/downloads/)"
  echo "Then re-run this script."
  exit 1
fi
echo "== Using $PY ($($PY --version)) =="

if [ -d .venv ] && ! .venv/bin/python -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' 2>/dev/null; then
  echo "== Existing .venv uses an old Python — recreating =="
  rm -rf .venv
fi
if [ ! -d .venv ]; then
  echo "== Creating virtualenv =="
  "$PY" -m venv .venv
fi
source .venv/bin/activate
echo "== Installing dependencies =="
pip -q install --upgrade pip
pip -q install cesnet-datazoo pandas pyarrow

mkdir -p profiles data

echo "== Profiling CESNET-TLS22 (size XS — small validation run) =="
python profile_cesnet.py --dataset TLS22 --size XS

echo ""
echo "Done. Reports in ./profiles/. Next steps: see README_DATASETS.md"
echo "  - bigger runs:   python profile_cesnet.py --dataset TLS_YEAR22 --size ORIG"
echo "  - local files:   python profile_local.py --dir nfv2"
