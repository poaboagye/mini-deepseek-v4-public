#!/usr/bin/env bash
# Continue the control run from a saved checkpoint: the control-run guide's step C11, as run from update 100 to 400.
# Run it on the machine of steps C1-C5 (Megatron, the data, the tokenizer and the converted base model in place), after
# `source /workspace/env.sh`. 300 updates take about 6 hours, so log to a file and keep the session alive (tmux):
#
#   FROM=/workspace/hf_update100/iter_0000100 STATE=code/rl/control_state_update100.json TO_UPDATE=400 \
#       SHA256=b7ac66c3cf2b78dcb96c741f9cca8d84fcc1f33dfcc93f24ee89e4cccd62210e \
#       bash code/scripts/control_continue.sh > /workspace/runs/control_continue.log 2>&1
#
# FROM       a checkpoint folder iter_XXXXXXX in Megatron's torch format, for example from the Hugging Face repo:
#            hf download paboagye/mini-deepseek-v4-control-qwen2.5-math-1.5b --include "iter_0000100/*" --local-dir DIR
# STATE      the data position saved with that checkpoint (the training problems' order, the next one and the random
#            state), which must come from FROM's update. Update 100's is code/rl/control_state_update100.json.
# TO_UPDATE  the last update (400 in the run). Optional: SHA256 (the checkpoint file's, checked first), EXIT_MINS
#            (Megatron's time limit, default 385), RUNS (default /workspace/runs).
#
# What it does, each step logged to $RUNS/continue_status.txt:
#  1. Puts the checkpoint in RUN_DIR/ckpt with its tracker, so Megatron resumes at its iteration, and the data position
#     beside it. The base model stays the KL reference. Without the optimizer state (distrib_optim.pt, not published),
#     Adam starts fresh, and Megatron at d6316eb45 then also restarts the learning-rate schedule, so the 5-update
#     warm-up repeats (--no-load-optim). With it, Adam resumes and the schedule takes the new run length
#     (--override-opt_param-scheduler). That second path has not been run yet.
#  2. The machine check: MATH-500 on the start checkpoint. From update 100, avg@8 should land within about 2 points of
#     the first run's 53.95%. With your own step-C8 evaluation, compare the two problem by problem:
#     python3 code/scripts/analyze_control.py eval <C8 eval_results.jsonl> <check eval_results.jsonl> --before-eval 2
#  3. GSPO to TO_UPDATE with the first run's settings (guide step C8). A watchdog stops training if sampling breaks:
#     an update that averages fewer than 6 distinct texts per group of 8.
#  4. The five other test sets on the last checkpoint (guide step C9b).
# If training stops early, RUN_DIR/ckpt keeps the latest save with its optimizer state. To go on, rerun step 3's gspo.sh
# command with the same RUN_DIR and without --no-load-optim.
set -uo pipefail
: "${FROM:?}" "${STATE:?}" "${TO_UPDATE:?}" "${MEGATRON_PATH:?source /workspace/env.sh first}"
export WANDB_MODE=${WANDB_MODE:-offline}
RUNS=$(realpath -m "${RUNS:-/workspace/runs}")
ST=$RUNS/continue_status.txt
mkdir -p "$RUNS"
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$ST"; }
stop() { log "STOP: $*"; exit 2; }
step() {  # step NAME CMD...: runs CMD with its own log, records rc and seconds, stops on failure
    local name=$1; shift
    log "start $name"
    local t0; t0=$(date +%s)
    "$@" > "$RUNS/$name.log" 2>&1
    local rc=$?
    log "end $name rc=$rc after $(( $(date +%s) - t0 )) s"
    if [ "$rc" != 0 ]; then log "STOP: $name failed (log: $RUNS/$name.log)"; exit "$rc"; fi
}
trap 'log "STOP: interrupted"; exit 130' INT
trap 'log "STOP: terminated"; exit 143' TERM

[[ $(basename "$FROM") =~ ^iter_([0-9]{7})$ ]] || stop "FROM must be a checkpoint folder iter_XXXXXXX, got $FROM"
ITER=$((10#${BASH_REMATCH[1]}))
[ -f "$FROM/mp_rank_00/model_optim_rng.pt" ] || stop "$FROM has no mp_rank_00/model_optim_rng.pt"
[ -f "$STATE" ] || stop "no data position file $STATE"
FROM=$(realpath "$FROM"); STATE=$(realpath "$STATE")
cd "$(dirname "$(realpath "$0")")/../.." || stop "cannot find the repository root"
[ "$TO_UPDATE" -gt "$ITER" ] || stop "TO_UPDATE ($TO_UPDATE) must be after the checkpoint's update ($ITER)"
python3 - "$STATE" "$ITER" <<'EOF' || stop "$STATE was not saved at update $ITER (steps_recorded) or has pending steps"
import json, sys
s = json.load(open(sys.argv[1]))
sys.exit(0 if s.get("steps_recorded") == int(sys.argv[2]) and s.get("pending") == [] else 1)
EOF
R=$RUNS/control_gspo$TO_UPDATE
for d in "$R" "$RUNS/check_update$ITER" "$RUNS/control_sets$TO_UPDATE"; do
    [ -e "$d" ] && stop "$d exists: move it, or set RUNS to a new folder"
done
mkdir -p "$R/ckpt"
cp -r "$FROM" "$R/ckpt/" || stop "could not copy $FROM"
echo "$ITER" > "$R/ckpt/latest_checkpointed_iteration.txt"
if [ -n "${SHA256:-}" ]; then
    echo "$SHA256  $R/ckpt/$(basename "$FROM")/mp_rank_00/model_optim_rng.pt" > "$RUNS/continue_ckpt.sha256"
    step verify_checkpoint sha256sum -c "$RUNS/continue_ckpt.sha256"
fi
cp "$STATE" "$R/curriculum_state.json" || stop "could not copy $STATE"
if [ -f "$FROM/mp_rank_00/distrib_optim.pt" ]; then
    RESUME=(--override-opt_param-scheduler); log "optimizer state found: Adam resumes at update $ITER (untested path)"
else
    RESUME=(--no-load-optim); log "no optimizer state: Adam starts fresh at update $ITER and the warm-up repeats"
fi
log "data position: next problem $(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["next_group"])' "$R/curriculum_state.json")"

step "check_update$ITER" env RUN_DIR="$RUNS/check_update$ITER" RUN_NAME="check_update$ITER" EVAL_CKPT="$R/ckpt" \
    EVAL_CKPT_STEP="$ITER" EVAL_CONFIG=code/rl/control_eval500_env.yaml EVAL_PROMPTS=500 EVAL_COLLECT_PROMPTS=16 \
    RL_SEQ=3584 RL_CUDA_GRAPHS=1 bash code/scripts/megatron/eval.sh

watchdog() {  # the stop rule on sampling: checks every new line of step_stats.jsonl until it is killed
    local s=$R/step_stats.jsonl seen=0 n
    trap 'kill $! 2> /dev/null; exit 0' TERM
    while :; do
        sleep 60 & wait $!
        [ -f "$s" ] || continue
        n=$(wc -l < "$s")
        [ "$n" -gt "$seen" ] || continue
        if sed -n "$((seen + 1)),${n}p" "$s" | python3 -c "import json, sys; sys.exit(0 if any(json.loads(l)['distinct_texts_per_group'] < 6 for l in sys.stdin if l.strip()) else 1)"; then
            log "STOP RULE: an update averaged fewer than 6 distinct texts per group (step_stats lines $((seen + 1))-$n)"
            pkill -f "[t]rain_rl\.py.*$R/ckpt"
            return
        fi
        seen=$n
    done
}
watchdog & WD=$!
trap 'kill "$WD" 2> /dev/null' EXIT

step "gspo_to_$TO_UPDATE" env EVAL_RESULTS="$R/eval_results.jsonl" RUN_DIR="$R" RUN_NAME="control_gspo$TO_UPDATE" \
    SFT_CKPT=/workspace/qwen/megatron GSPO_LR=1e-6 PROMPTS_PER_STEP=16 GROUP_SIZE=8 UPDATES_PER_STEP=1 \
    RL_PROMPTS_PER_EVAL=500 RL_SEQ=3584 RL_CUDA_GRAPHS=1 RL_ENV_CONFIG=code/rl/control_env.yaml \
    GSPO_SAMPLES=$((TO_UPDATE * 128)) EXIT_MINS="${EXIT_MINS:-385}" EXTRA_ARGS="${RESUME[*]}" \
    bash code/scripts/megatron/gspo.sh
kill "$WD" 2> /dev/null; wait "$WD" 2> /dev/null; trap - EXIT
LAST=$(cat "$R/ckpt/latest_checkpointed_iteration.txt")
log "last checkpoint: $LAST"
[ "$LAST" = "$TO_UPDATE" ] || log "NOTE: training ended at update $LAST, before $TO_UPDATE (time limit?); this script's header says how to go on"
step "five_sets_update$LAST" env RUN_DIR="$RUNS/control_sets$LAST" RUN_NAME="control_sets$LAST" EVAL_CKPT="$R/ckpt" \
    EVAL_CKPT_STEP="$LAST" EVAL_CONFIG=code/rl/control_eval5_env.yaml EVAL_PROMPTS=675 EVAL_COLLECT_PROMPTS=16 \
    RL_SEQ=3584 RL_CUDA_GRAPHS=1 bash code/scripts/megatron/eval.sh
log "done: copy the runs folder off the machine (guide step C10)"
