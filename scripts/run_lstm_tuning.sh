#!/usr/bin/env bash
# Overnight / unattended runner for the lstm_tuning sweep (80M steps each, nav_1v0_proc).
# Continues to the next run if one fails (e.g. OOM on hidden_512) and runs eval_memory.py
# after each completed run, appending results to runs/lstm_tuning_eval_memory.csv.
#
# Usage (from repo root):
#   bash scripts/run_lstm_tuning.sh
#   nohup bash scripts/run_lstm_tuning.sh > runs/lstm_tuning_stdout.log 2>&1 &

set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p runs
LOG="runs/lstm_tuning_batch.log"
EVAL_CSV="runs/lstm_tuning_eval_memory.csv"
CURRICULUM="nav_1v0_proc"

# Ordered: core thinking-capability sweeps first, secondary ablations last.
# (Comment out any config you already finished or want to skip.)
EXPS=(
  "lstm_tuning/base"
  "lstm_tuning/steps_128"
  "lstm_tuning/steps_512"
  "lstm_tuning/gamma_099"
  "lstm_tuning/gamma_0997"
  "lstm_tuning/hidden_128"
  "lstm_tuning/hidden_512"
  "lstm_tuning/gae_090"
  "lstm_tuning/gae_098"
  "lstm_tuning/ent_0005"
  "lstm_tuning/ent_002"
  "lstm_tuning/vf_10"
)

echo "=== lstm_tuning batch started at $(date -Is) ===" | tee -a "$LOG"
echo "Total runs: ${#EXPS[@]} | curriculum: $CURRICULUM" | tee -a "$LOG"

for exp in "${EXPS[@]}"; do
  echo "" | tee -a "$LOG"
  echo "--- START $exp at $(date -Is) ---" | tee -a "$LOG"
  t0=$(date +%s)

  if uv run python scripts/train.py --exp "$exp" --curriculum "$CURRICULUM"; then
    elapsed=$(( $(date +%s) - t0 ))
    echo "--- DONE  $exp (${elapsed}s) at $(date -Is) ---" | tee -a "$LOG"

    # Find newest run directory matching this experiment and run eval_memory.py
    run_dir=$(ls -dt runs/*_"$exp" 2>/dev/null | head -n 1 || true)
    if [[ -n "$run_dir" && -f "$run_dir/ckpt/latest.json" ]]; then
      echo "--- EVAL  $run_dir ---" | tee -a "$LOG"
      uv run python scripts/eval_memory.py \
        --policy "$run_dir" \
        --map eval \
        --episodes 64 \
        --csv "$EVAL_CSV" | tee -a "$LOG" || echo "WARN: eval_memory failed for $run_dir" | tee -a "$LOG"
    else
      echo "WARN: no checkpoint found for $exp" | tee -a "$LOG"
    fi
  else
    elapsed=$(( $(date +%s) - t0 ))
    echo "--- FAIL  $exp after ${elapsed}s at $(date -Is) (continuing) ---" | tee -a "$LOG"
  fi
done

echo "" | tee -a "$LOG"
echo "=== lstm_tuning batch finished at $(date -Is) ===" | tee -a "$LOG"
echo "Summary CSV: $EVAL_CSV" | tee -a "$LOG"
