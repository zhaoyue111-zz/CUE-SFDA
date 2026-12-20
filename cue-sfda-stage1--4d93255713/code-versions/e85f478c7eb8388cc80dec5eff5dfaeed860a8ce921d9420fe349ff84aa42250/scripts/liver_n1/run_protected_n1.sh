#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STAGE1_EXP="${1:-}"
GPU0="${GPU0:-0}"
GPU1="${GPU1:-1}"
MAX_NEW_ITERATIONS="${MAX_NEW_ITERATIONS:-300}"
CONFIG_DIR="$ROOT/configs/liver_n1/protected_stage2"
LOG_DIR="$ROOT/outputs/liver_n1_protected/logs/stage2"
STATUS="$ROOT/outputs/liver_n1_protected/stage2_queue_status.tsv"
mkdir -p "$LOG_DIR"

if [[ -z "$STAGE1_EXP" ]]; then
  echo "Usage: $0 outputs/liver_n1_protected/<phase>/<selected-experiment>" >&2
  exit 2
fi
if [[ ! -f "$ROOT/$STAGE1_EXP/checkpoints/best.pt" && ! -f "$STAGE1_EXP/checkpoints/best.pt" ]]; then
  echo "Missing protected P3a best.pt under: $STAGE1_EXP" >&2
  exit 2
fi
if [[ "$STAGE1_EXP" = /* ]]; then EXP_DIR="$STAGE1_EXP"; else EXP_DIR="$ROOT/$STAGE1_EXP"; fi
CHECKPOINT="$EXP_DIR/checkpoints/best.pt"
if [[ ! -f "$CHECKPOINT" ]]; then echo "Missing checkpoint: $CHECKPOINT" >&2; exit 2; fi

export MKL_THREADING_LAYER=GNU
export PYTHONPATH="$ROOT/src:$ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
python "$ROOT/scripts/liver_n1/prepare_protected_n1_configs.py" --stage1-experiment "$EXP_DIR"
ITERATION="$(python -c 'import torch,sys; print(int(torch.load(sys.argv[1],map_location="cpu",weights_only=False)["iteration"]))' "$CHECKPOINT")"
VIEWS="$ROOT/analysis/liver_n1_protected/stage2_views/$(basename "$EXP_DIR")"
mkdir -p "$VIEWS"
VIEW_CONFIG="$CONFIG_DIR/both.yaml"
PROMPTS=(--prompts liver 'whole liver' 'hepatic organ' 'liver organ')

set +e
python "$ROOT/scripts/prepare_p3a_refreshed_views.py" --config "$VIEW_CONFIG" --checkpoint "$CHECKPOINT" --expected-iteration "$ITERATION" --output "$VIEWS" --gpu-id "$GPU0" --devices "$GPU0" "$GPU1" "${PROMPTS[@]}" >"$LOG_DIR/views_gpu${GPU0}.log" 2>&1 &
VIEW_PID0=$!
python "$ROOT/scripts/prepare_p3a_refreshed_views.py" --config "$VIEW_CONFIG" --checkpoint "$CHECKPOINT" --expected-iteration "$ITERATION" --output "$VIEWS" --gpu-id "$GPU1" --devices "$GPU0" "$GPU1" "${PROMPTS[@]}" >"$LOG_DIR/views_gpu${GPU1}.log" 2>&1 &
VIEW_PID1=$!
wait "$VIEW_PID0"; VIEW_RC0=$?
wait "$VIEW_PID1"; VIEW_RC1=$?
set -e
if (( VIEW_RC0 != 0 || VIEW_RC1 != 0 )); then
  echo -e "views\tfailed\t$VIEW_RC0,$VIEW_RC1" >> "$STATUS"
  echo "P3a refreshed view generation failed. Inspect $LOG_DIR/views_gpu*.log" >&2
  exit 1
fi
python "$ROOT/scripts/prepare_p3a_refreshed_candidates.py" --config "$VIEW_CONFIG" --views "$VIEWS" --source-mask-dir "$ROOT/outputs/liver_n1/best/fixed_otsu_masks" --output "$ROOT/analysis/liver_n1_protected/stage2_candidates/$(basename "$EXP_DIR")_fnvote2" --min-fn-agreement 2 >"$LOG_DIR/candidates_fnvote2.log" 2>&1 || { echo -e "candidates_fnvote2\tfailed\t$?" >> "$STATUS"; exit 1; }
python "$ROOT/scripts/prepare_p3a_refreshed_candidates.py" --config "$VIEW_CONFIG" --views "$VIEWS" --source-mask-dir "$ROOT/outputs/liver_n1/best/fixed_otsu_masks" --output "$ROOT/analysis/liver_n1_protected/stage2_candidates/$(basename "$EXP_DIR")_fnvote3" --min-fn-agreement 3 >"$LOG_DIR/candidates_fnvote3.log" 2>&1 || { echo -e "candidates_fnvote3\tfailed\t$?" >> "$STATUS"; exit 1; }
python "$ROOT/scripts/liver_n1/audit_candidates.py" --config "$VIEW_CONFIG" --source-masks "$ROOT/outputs/liver_n1/best/fixed_otsu_masks" --pbest-views "$VIEWS/probabilities" --candidates "$ROOT/analysis/liver_n1_protected/stage2_candidates/$(basename "$EXP_DIR")_fnvote2" --output "$ROOT/outputs/liver_n1_protected/stage2/fnvote2_candidate_offline_gt_audit.csv" >"$LOG_DIR/audit_fnvote2.log" 2>&1 || { echo -e "audit_fnvote2\tfailed\t$?" >> "$STATUS"; exit 1; }
python "$ROOT/scripts/liver_n1/audit_candidates.py" --config "$VIEW_CONFIG" --source-masks "$ROOT/outputs/liver_n1/best/fixed_otsu_masks" --pbest-views "$VIEWS/probabilities" --candidates "$ROOT/analysis/liver_n1_protected/stage2_candidates/$(basename "$EXP_DIR")_fnvote3" --output "$ROOT/outputs/liver_n1_protected/stage2/fnvote3_candidate_offline_gt_audit.csv" >"$LOG_DIR/audit_fnvote3.log" 2>&1 || { echo -e "audit_fnvote3\tfailed\t$?" >> "$STATUS"; exit 1; }

run_stage2() {
  local gpu="$1" name="$2" config="$CONFIG_DIR/$2.yaml" out="$ROOT/outputs/liver_n1_protected/stage2/$2" log="$LOG_DIR/$2.log"
  if [[ ! -f "$config" ]]; then echo -e "$name\tfailed\tmissing_config" >> "$STATUS"; return 1; fi
  python "$ROOT/scripts/liver_n1/stage2_train.py" --config "$config" --gpu-id "$gpu" --checkpoint "$CHECKPOINT" --output-dir "$out" --max-new-iterations "$MAX_NEW_ITERATIONS" 2>&1 | tee "$log"
  local rc=${PIPESTATUS[0]}
  if (( rc == 0 )); then echo -e "$name\tcomplete\t$gpu" >> "$STATUS"; else echo -e "$name\tfailed\t$rc" >> "$STATUS"; fi
  return "$rc"
}

run_lane0() { run_stage2 "$GPU0" fp_only && run_stage2 "$GPU0" both && run_stage2 "$GPU0" strict_fn_agreement; }
run_lane1() { run_stage2 "$GPU1" fn_only && run_stage2 "$GPU1" fn_weight_0_5; }
set +e
run_lane0 & LANE0=$!
run_lane1 & LANE1=$!
wait "$LANE0"; RC0=$?
wait "$LANE1"; RC1=$?
set -e
if (( RC0 != 0 || RC1 != 0 )); then exit 1; fi
printf 'complete\t%s\t%s\n' "$GPU0" "$GPU1" >> "$STATUS"
