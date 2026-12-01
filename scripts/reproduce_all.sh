#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

WITH_PAPER_ASSETS=0
RUN_TESTS=1

for arg in "$@"; do
  case "$arg" in
    --with-paper-assets)
      WITH_PAPER_ASSETS=1
      ;;
    --skip-tests)
      RUN_TESTS=0
      ;;
    -h|--help)
      cat <<'HELP'
Usage: bash scripts/reproduce_all.sh [--with-paper-assets] [--skip-tests]

Rebuild the Argus enzyme-benchmark experiment package from local raw/processed
data. By default this writes only 2_project/outputs artifacts. Use
--with-paper-assets to also refresh manuscript table/figure files under
../1_paper/paper_v1/.
HELP
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

export MPLCONFIGDIR="${MPLCONFIGDIR:-$PROJECT_ROOT/outputs/matplotlib_cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PROJECT_ROOT/outputs/xdg_cache}"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

require_path() {
  local path="$1"
  if [[ ! -e "$path" ]]; then
    echo "Missing required input: $path" >&2
    exit 1
  fi
}

run_step() {
  local label="$1"
  shift
  printf '\n[%s]\n' "$label"
  "$@"
}

require_path "data/raw/dlkcat/github/DLKcat"
require_path "data/raw/unikp/github/UniKP/datasets"
require_path "data/processed/catpred/CatPred-DB/data"
require_path "data/processed/catapro/catapro_data"
require_path "data/raw/MPEK/Supplementary Materials"

run_step "Prepare DLKcat Argus table" \
  python scripts/prepare_dlkcat_dataset.py \
    --raw-root data/raw/dlkcat/github/DLKcat \
    --output-dir data/processed/dlkcat

run_step "Audit DLKcat released split" \
  python scripts/audit_csv_benchmark.py \
    --dataset data/processed/dlkcat/dlkcat_argus.csv \
    --output-dir outputs/case_studies/dlkcat \
    --benchmark-name DLKcat

run_step "Run DLKcat downstream sensitivity diagnostic" \
  python scripts/run_dlkcat_downstream.py \
    --dataset data/processed/dlkcat/dlkcat_argus.csv \
    --output-dir outputs/downstream/dlkcat

run_step "Audit UniKP released protocols" \
  python scripts/run_unikp_audit.py

run_step "Audit CatPred released splits" \
  python scripts/run_catpred_audit.py

run_step "Audit CataPro released folds" \
  python scripts/run_catapro_audit.py

run_step "Run MPEK held-out adaptation" \
  python scripts/run_mpek_adaptation_experiment.py \
    --raw-dir "data/raw/MPEK/Supplementary Materials" \
    --output-dir outputs/adaptation/mpek

if [[ "$WITH_PAPER_ASSETS" -eq 1 ]]; then
  run_step "Build cross-benchmark package and manuscript assets" \
    python scripts/build_cross_benchmark_package.py
else
  run_step "Build cross-benchmark package under outputs only" \
    python scripts/build_cross_benchmark_package.py --output-only
fi

if [[ "$RUN_TESTS" -eq 1 ]]; then
  run_step "Run reproducibility tests" \
    python -m pytest tests/test_argus_experiments.py tests/test_adaptation_experiment.py -q
fi

cat <<'SUMMARY'

Reproduction complete.

Main outputs:
- outputs/case_studies/dlkcat/
- outputs/downstream/dlkcat/
- outputs/case_studies/unikp/
- outputs/case_studies/catpred/
- outputs/case_studies/catapro/
- outputs/adaptation/mpek/
- outputs/case_studies/cross_benchmark/

Each released benchmark case writes:
- agent_contracts.json
- agent_outputs.json
- agent_trace.jsonl
- agent_workflow_report.json
SUMMARY
