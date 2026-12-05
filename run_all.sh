#!/usr/bin/env bash
# One-command pipeline: setup -> download -> train + evaluate -> tests -> README -> app
#   ./run_all.sh            all Nifty 500 stocks
#   ./run_all.sh --quick    ~30 stocks, fewer boosting rounds (fast end-to-end check)
#   ./run_all.sh --no-app   everything except launching the dashboard
set -euo pipefail
cd "$(dirname "$0")"

QUICK=""
LAUNCH_APP=1
for arg in "$@"; do
  case "$arg" in
    --quick) QUICK="--quick" ;;
    --no-app) LAUNCH_APP=0 ;;
    *) echo "unknown option: $arg"; exit 1 ;;
  esac
done

step() { printf "\n\033[1;34m==> %s\033[0m\n" "$*"; }
START=$(date +%s)

step "1/6 Python environment"
if [ ! -x .venv/bin/python ]; then
  if command -v python3.11 >/dev/null 2>&1; then
    python3.11 -m venv .venv
  elif command -v uv >/dev/null 2>&1; then
    uv venv --python 3.11 .venv
  else
    echo "python3.11 not found; falling back to python3 ($(python3 --version))"
    python3 -m venv .venv
  fi
fi
PY=.venv/bin/python
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$PY" -q -r requirements.txt
else
  "$PY" -m pip install -q --upgrade pip
  "$PY" -m pip install -q -r requirements.txt
fi
if [ "$(uname)" = "Darwin" ] && ! "$PY" -c "import lightgbm" 2>/dev/null; then
  echo "LightGBM needs OpenMP on macOS: run 'brew install libomp' and re-run."; exit 1
fi

step "2/6 Download data $QUICK"
"$PY" -m src.data $QUICK

step "3/6 Train and evaluate $QUICK"
"$PY" -m src.train $QUICK

step "4/6 Leakage tests"
"$PY" -m pytest -q tests

step "5/6 Update README results"
if [ -z "$QUICK" ]; then
  "$PY" scripts/update_readme.py
else
  echo "(quick run: README keeps the full-run numbers; quick metrics are in results/quick/metrics.json)"
fi

echo "Pipeline finished in $(( $(date +%s) - START )) s"

if [ "$LAUNCH_APP" = 1 ]; then
  step "6/6 Launch app (Ctrl+C to stop)"
  exec "$PY" app.py $QUICK
fi
