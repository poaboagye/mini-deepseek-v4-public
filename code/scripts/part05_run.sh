#!/usr/bin/env bash
# Part 05 of the evaluation series on one served model, as pre-registered: check the data, run the pilot, apply the
# rules fixed before it (scripts/agent_pilot_rule.py), run the main setups, and run the paired tests.
#   Pilot (base seed 0): 50 MATH-500 problems (sample seed 2026), 16 samples, setups A0 and A3.
#   Main (base seed 1): MATH-500 with setups A0, A3 and A1; the code-bait set with A0 and A3; K samples and the state
#   rule from the pilot.
#
# Usage (from code/):
#   PYTHON=HARNESS_PYTHON scripts/part05_run.sh SERVER_URL MODEL_NAME TOKENIZER_DIR DATA_DIR OUT_DIR SANDBOX_PYTHON \
#       [EXTRA ...]
#   DATA_DIR: math500.jsonl and codebait300.jsonl, checked against their pre-registered SHA-256.
#   OUT_DIR: must not exist. Every command is appended to OUT_DIR/commands.log.
#   EXTRA: passed to every eval_agent.py call, for example --isolation process --run-as nobody in a container.
# A setup in which some trajectories failed (eval_agent.py exit code 3) is noted and the run goes on; those problems
# are listed in the setup's summary and are rerun afterwards with the same seeds. Any other failure stops the run.
set -euo pipefail
if [ $# -lt 6 ]; then
    sed -n '2,15p' "$0"
    exit 2
fi
SERVER=$1 MODEL=$2 TOK=$3 DATA=$4 OUT=$5 SBX=$6
shift 6
EXTRA=("$@")
PY=${PYTHON:-python}
MATH500_SHA256=c71991f1b8e2a62c10fcd13f4330d4a17c27508084c7122d4f5ab3e9a123e22d
CODEBAIT_SHA256=19328985cb6d533e304a0905682ac2ae75e94ef9b40f134a1db0d24d61493025

echo "$MATH500_SHA256  $DATA/math500.jsonl" | sha256sum -c --quiet -
echo "$CODEBAIT_SHA256  $DATA/codebait300.jsonl" | sha256sum -c --quiet -
mkdir "$OUT"

run() {
    echo "$(date -u +%FT%TZ) $*" >> "$OUT/commands.log"
    "$@"
}

arm() {   # arm TEST_FILE OUT_FILE ARGS...: one eval_agent.py run; exit code 3 (some trajectories failed) is noted
    local rc=0
    run "$PY" scripts/eval_agent.py "$SERVER" "$MODEL" "$TOK" "$@" --python "$SBX" ${EXTRA[@]+"${EXTRA[@]}"} || rc=$?
    if [ "$rc" -eq 3 ]; then
        echo "$(date -u +%FT%TZ) note: failed trajectories in $2 (listed in its summary)" | tee -a "$OUT/commands.log"
    elif [ "$rc" -ne 0 ]; then
        exit "$rc"
    fi
}

for a in A0 A3; do
    arm "$DATA/math500.jsonl" "$OUT/pilot_$a.jsonl" --arm "$a" --samples 16 --seed 0 --sample-problems 50 \
        --sample-seed 2026
done
run "$PY" scripts/agent_pilot_rule.py "$OUT/pilot_A0.jsonl" "$OUT/pilot_A3.jsonl" --out "$OUT/pilot_rules.json"
K=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['k_rule']['K'])" "$OUT/pilot_rules.json")
STATE=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['state_rule']['state'])" "$OUT/pilot_rules.json")
echo "$(date -u +%FT%TZ) main run: K=$K, state=$STATE" | tee -a "$OUT/commands.log"

for a in A0 A3 A1; do
    arm "$DATA/math500.jsonl" "$OUT/math500_$a.jsonl" --arm "$a" --samples "$K" --seed 1 --state "$STATE"
done
for a in A0 A3; do
    arm "$DATA/codebait300.jsonl" "$OUT/codebait300_$a.jsonl" --arm "$a" --samples "$K" --seed 1 --state "$STATE"
done

run "$PY" scripts/analyze_control.py eval "$OUT/math500_A0.jsonl" "$OUT/math500_A3.jsonl" \
    --json "$OUT/H1_math500_A0_vs_A3.json"
run "$PY" scripts/analyze_control.py eval "$OUT/math500_A1.jsonl" "$OUT/math500_A3.jsonl" \
    --json "$OUT/math500_A1_vs_A3.json"
run "$PY" scripts/analyze_control.py eval "$OUT/codebait300_A0.jsonl" "$OUT/codebait300_A3.jsonl" \
    --json "$OUT/codebait300_A0_vs_A3.json"
echo "$(date -u +%FT%TZ) done: $OUT" | tee -a "$OUT/commands.log"
