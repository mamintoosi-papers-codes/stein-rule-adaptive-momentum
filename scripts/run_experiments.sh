#!/usr/bin/env bash
# Reproducible two-stage SR-Adam experiment runner.
#
# Run directly from the repository checkout; generated outputs are git-ignored:
#   bash scripts/run_experiments.sh all
#   RUN_ID=paper-rerun-01 bash scripts/run_experiments.sh theory
#   RUN_ID=paper-rerun-01 bash scripts/run_experiments.sh empirical
#
# Optional controls:
#   SKIP_GNN=1       skip graph experiments
#   RUN_CNN=0        skip the long CIFAR-10/ResNet-18 experiment
#   GPU_COOLDOWN_SECONDS=0  disable pauses between completed CNN trials
#   PY=/path/to/python
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python}"
MODE="${1:-all}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
SKIP_GNN="${SKIP_GNN:-0}"
RUN_CNN="${RUN_CNN:-1}"

if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "RUN_ID may contain only letters, numbers, dot, underscore and hyphen." >&2
  exit 2
fi
if [[ "$MODE" != "theory" && "$MODE" != "empirical" && "$MODE" != "all" ]]; then
  echo "Usage: bash scripts/run_experiments.sh [theory|empirical|all]" >&2
  exit 2
fi

# This repository keeps generated outputs in ignored directories.
# Run one experiment at a time; a new RUN_ID preserves a separate log/manifest.
mkdir -p "$ROOT/out" "$ROOT/figs" "$ROOT/run_logs"

RUN_DIR="$ROOT/run_logs/$RUN_ID"
mkdir -p "$RUN_DIR"
if [[ -e "$RUN_DIR/manifest.txt" && "$MODE" == "all" ]]; then
  echo "Run directory already has a manifest: $RUN_DIR" >&2
  echo "Choose a new RUN_ID, or continue with theory/empirical explicitly." >&2
  exit 2
fi

COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
{
  echo "run_id=$RUN_ID"
  echo "started=$(date -Is)"
  echo "commit=$COMMIT"
  echo "branch=$(git -C "$ROOT" branch --show-current)"
  echo "python=$("$PY" --version 2>&1)"
  "$PY" -c 'import platform, torch; print("platform=" + platform.platform()); print("torch=" + torch.__version__); print("cuda_available=" + str(torch.cuda.is_available())); print("gpu=" + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"))' >> "$RUN_DIR/manifest.txt" 2>&1 || true
  echo "skip_gnn=$SKIP_GNN"
  echo "run_cnn=$RUN_CNN"
  echo "gpu_cooldown_seconds=${GPU_COOLDOWN_SECONDS:-180}"
  echo "status=RUNNING"
} > "$RUN_DIR/manifest.txt"

run_theory() {
  if [[ -f "$RUN_DIR/theory.complete" ]]; then
    echo "Theory stage already marked complete for RUN_ID=$RUN_ID"
    return
  fi
  (
    cd "$ROOT/code"
    echo "=== THEORY STAGE ==="
    echo "[1/9] Unit and optimizer tests"
    "$PY" test_optimizer_factory.py
    "$PY" test_sr_adam.py
    "$PY" -m unittest -v test_tune_helper
    echo "[2/9] Theoretical verification"
    "$PY" verify_theory.py
    "$PY" verify_theory2.py
    echo "[3/9] Monte Carlo studies A-D and convergence study"
    "$PY" -u simulation_study.py
    echo "[4/9] Effective-dimension study"
    "$PY" -u simulation_study3.py
    echo "[5/9] Controlled gradient-noise study"
    "$PY" -u simulation_noise.py --tune --timing --gate-log
    echo "[6/9] Batch-size mechanism study"
    "$PY" -u simulation_batch.py
    echo "[7/9] Dimension sweep (tuned and recorded)"
    "$PY" -u path4_dim_sweep.py \
      --ps 10,20,50,100,200,400,500 --tau 1.0 \
      --steps 800 --seeds 5 --tune --timing
    echo "[8/10] Variance-estimator trajectory diagnostic (both estimator windows)"
    "$PY" -u log_variance_ratio.py --problem both --window both --seeds 2
    echo "[9/10] Verify required theory artifacts"
    test -s ../out/simulation_results.json
    test -s ../out/simulation_results3.json
    test -s ../out/simulation_noise.json
    test -s ../out/simulation_batch.json
    test -s ../out/path4_dim_sweep.json
    test -s ../out/log_variance_ratio.json
    echo "[10/10] Theory stage artifacts present"
  ) 2>&1 | tee "$RUN_DIR/theory.log"
  touch "$RUN_DIR/theory.complete"
  echo "theory_status=PASS" >> "$RUN_DIR/manifest.txt"
  echo "theory_finished=$(date -Is)" >> "$RUN_DIR/manifest.txt"
}

run_empirical() {
  if [[ ! -f "$RUN_DIR/theory.complete" ]]; then
    echo "Theory stage is not complete for RUN_ID=$RUN_ID." >&2
    echo "Run theory first, or use mode 'all'." >&2
    exit 2
  fi
  if [[ -f "$RUN_DIR/empirical.complete" ]]; then
    echo "Empirical stage already marked complete for RUN_ID=$RUN_ID"
    return
  fi
  (
    cd "$ROOT/code"
    echo "=== EMPIRICAL STAGE ==="
    echo "[1/8] Tabular regression/classification (GCN deferred to graph stage)"
    "$PY" -u paper_tables.py --seeds 5 --steps 800 --tune \
      --timing --gate-log --skip-gnn
    echo "[2/8] Label-noise robustness sweep"
    "$PY" -u noise_sweep.py --seeds 5 --steps 800 --tune \
      --early-stop 200 --timing --gate-log
    if [[ "$SKIP_GNN" != "1" ]]; then
      echo "[3/8] Cora GNN tuning and evaluation"
      "$PY" -u gnn_pilot.py --seeds 5 --tune
      echo "[4/8] CiteSeer/PubMed GNN tuning and evaluation"
      "$PY" -u gnn_pilot_planetoid.py --seeds 5 --tune
      echo "[5/8] Refresh GCN rows in the paper tables"
      "$PY" -u _refresh_gcn_rows.py
    else
      echo "[3-5/8] GNN experiments skipped by SKIP_GNN=1"
    fi
  ) 2>&1 | tee "$RUN_DIR/empirical-tabular-gnn.log"

  if [[ "$RUN_CNN" == "1" ]]; then
    (
      cd "$ROOT"
      echo "=== CIFAR-10 / RESNET-18 ==="
      PYTHON="$PY" GPU_COOLDOWN_SECONDS="${GPU_COOLDOWN_SECONDS:-180}" \
        OUT="$RUN_DIR/resnet18_cifar10_final.csv" \
        LOG="$RUN_DIR/resnet18_cifar10_runner.log" \
        bash scripts/run_resnet18_cifar10_final.sh
    ) 2>&1 | tee "$RUN_DIR/empirical-cnn.log"
  else
    echo "CNN stage skipped by RUN_CNN=0" | tee "$RUN_DIR/empirical-cnn.log"
  fi

  (
    cd "$ROOT/code"
    echo "=== FINAL TABLE/FIGURE AND STATISTICAL OUTPUTS ==="
    "$PY" make_figures.py
    "$PY" make_paper_barfigs.py
    "$PY" stats_tests.py
    test -s ../out/paper_tables.json
    test -s ../out/noise_sweep.json
    test -s ../out/stats_tests.md
  ) 2>&1 | tee "$RUN_DIR/empirical-finalize.log"

  touch "$RUN_DIR/empirical.complete"
  echo "empirical_status=PASS" >> "$RUN_DIR/manifest.txt"
  echo "empirical_finished=$(date -Is)" >> "$RUN_DIR/manifest.txt"
}

case "$MODE" in
  theory)
    run_theory
    ;;
  empirical)
    run_empirical
    ;;
  all)
    run_theory
    run_empirical
    ;;
esac

if [[ -f "$RUN_DIR/theory.complete" && -f "$RUN_DIR/empirical.complete" ]]; then
  sed -i 's/^status=RUNNING$/status=PASS/' "$RUN_DIR/manifest.txt"
  echo "finished=$(date -Is)" >> "$RUN_DIR/manifest.txt"
  echo "all_status=PASS"
else
  echo "Run stage completed. Manifest: $RUN_DIR/manifest.txt"
fi

echo "Run directory: $RUN_DIR"
echo "Manifest: $RUN_DIR/manifest.txt"
