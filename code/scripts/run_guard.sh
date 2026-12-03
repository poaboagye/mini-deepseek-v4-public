# Run guard: sourced at the top of every run script, before any GPU work (notebook audit, 2026-11-24).
#   source "$(dirname "$0")/run_guard.sh" "$@"
# What it enforces, and why (each rule answers a lapse the audit found):
#   1. Sleep is blocked for the whole run: the script re-runs itself under systemd-inhibit (Run 3b was suspended for
#      23 minutes without anyone noticing).
#   2. Nothing else may be using the GPU.
#   3. code/ and lab-notebook.md must be committed, so the plan and predictions provably exist before the run (the
#      morning predictions reached git only after their runs). The header records that commit.
#   4. Start and end times come from the clock, not memory: logs/run_guard_<RUN_ID>.json (entry times were written from
#      memory and were hours off).
#   5. A suspend is detected even if sleep could not be blocked: Linux's boot-time clock keeps counting during suspend
#      and the monotonic clock does not, so their difference grows by the suspended time. The end record gives the
#      seconds suspended, and the script prints a warning.
# It exports RUN_ID, which run_deterministic.py and the analyses tie every log to.
# Test hooks (tests only; any that are set are recorded in the JSON): GUARD_ROOT (repository), GUARD_SKIP_GPU=1,
# GUARD_SKIP_INHIBIT=1, GUARD_FAKE_SUSPEND_S. MiniMind's checkout must be unmodified; its commit is recorded.

GUARD_SELF=$(realpath "$0")  # the run script, by absolute path, for the re-run under systemd-inhibit
GUARD_ROOT=${GUARD_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}

_guard_clock_gap() {  # boot-time clock minus monotonic clock, in seconds
  python3 -c 'import time; print(f"{time.clock_gettime(time.CLOCK_BOOTTIME) - time.clock_gettime(time.CLOCK_MONOTONIC):.3f}")'
}

if [ -z "${GUARD_INHIBITED:-}" ] && [ -z "${GUARD_SKIP_INHIBIT:-}" ]; then
  if ! command -v systemd-inhibit >/dev/null; then echo "run_guard: systemd-inhibit not found; refusing to run"; exit 1; fi
  export GUARD_INHIBITED=1
  exec systemd-inhibit --what=sleep:idle:handle-lid-switch --who="$(basename "$0")" --why="GPU run" --mode=block \
    bash "$GUARD_SELF" "$@"
fi

if [ -z "${GUARD_SKIP_GPU:-}" ]; then
  if ! GUARD_APPS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader); then
    echo "run_guard: nvidia-smi failed, so GPU use cannot be checked; refusing to run"; exit 1
  fi
  if [ -n "$GUARD_APPS" ]; then
    echo "run_guard: another process is using the GPU:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; exit 1
  fi
fi
if [ -n "$(git -C "$GUARD_ROOT" status --porcelain -- code lab-notebook.md)" ]; then
  echo "run_guard: code/ or lab-notebook.md has uncommitted changes; commit the plan, predictions and code first:"
  git -C "$GUARD_ROOT" status --porcelain -- code lab-notebook.md; exit 1
fi
# MiniMind is gitignored in our repository, so check its own checkout: its tracked files must be unmodified.
GUARD_MM="$GUARD_ROOT/code/third_party/minimind"
if [ -d "$GUARD_MM/.git" ] && [ -n "$(git -C "$GUARD_MM" status --porcelain -uno)" ]; then
  echo "run_guard: MiniMind's tracked files are modified; the trainers must run unmodified:"
  git -C "$GUARD_MM" status --porcelain -uno; exit 1
fi
GUARD_MM_COMMIT=$([ -d "$GUARD_MM/.git" ] && git -C "$GUARD_MM" rev-parse HEAD || echo none)
GUARD_HOOKS=$(env | grep -E '^GUARD_(SKIP_GPU|SKIP_INHIBIT|FAKE_SUSPEND_S)=' | tr '\n' ' ' || true)

export RUN_ID="${RUN_ID_PREFIX:-$(basename "$0" .sh)}_$(date +%Y%m%d_%H%M%S)"
GUARD_RECORD="$GUARD_ROOT/logs/run_guard_${RUN_ID}.json"
GUARD_GAP_START=$(_guard_clock_gap)
mkdir -p "$GUARD_ROOT/logs"
python3 - "$GUARD_RECORD" "$RUN_ID" "$0" "$(git -C "$GUARD_ROOT" rev-parse HEAD)" \
  "$(git -C "$GUARD_ROOT" log -1 --format=%H -- lab-notebook.md)" "$(date '+%Y-%m-%d %H:%M:%S %Z')" "${GUARD_INHIBITED:+yes}" "$GUARD_MM_COMMIT" "$GUARD_HOOKS" "$@" <<'EOF'
import json, sys
path, run_id, script, commit, notebook_commit, started, inhibited, mm_commit, hooks, *args = sys.argv[1:]
json.dump({"run_id": run_id, "script": script, "args": args, "git_commit": commit, "notebook_commit": notebook_commit,
           "minimind_commit": mm_commit, "started": started, "sleep_blocked": inhibited == "yes",
           "test_hooks": hooks.split()}, open(path, "w"), indent=1)
EOF
echo "run_guard: run id $RUN_ID, commit $(git -C "$GUARD_ROOT" rev-parse --short HEAD), started $(date +%H:%M:%S), sleep blocked: $([ -n "${GUARD_INHIBITED:-}" ] && echo yes || echo no)"

_guard_finish() {
  local status=$? gap_end suspended dirty
  set +e  # a failure in here must not change the exit status or skip the record
  dirty=$( { git -C "$GUARD_ROOT" status --porcelain -- code lab-notebook.md;
             [ -d "$GUARD_MM/.git" ] && git -C "$GUARD_MM" status --porcelain -uno; } | wc -l)
  gap_end=$(_guard_clock_gap)
  suspended=$(python3 -c "print(round($gap_end - $GUARD_GAP_START + ${GUARD_FAKE_SUSPEND_S:-0}, 1))")
  python3 - "$GUARD_RECORD" "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$status" "$suspended" "$dirty" <<'EOF'
import json, sys
path, ended, status, suspended, dirty = sys.argv[1:]
record = json.load(open(path))
record.update(ended=ended, exit_status=int(status), suspended_seconds=float(suspended),
              files_changed_during_run=int(dirty))
json.dump(record, open(path, "w"), indent=1)
EOF
  if python3 -c "import sys; sys.exit(0 if $suspended > 1 else 1)"; then
    echo "run_guard: WARNING: the machine was suspended for ${suspended} s during this run; timings include it"
  fi
  if [ "$dirty" -gt 0 ]; then echo "run_guard: WARNING: code, notebook or MiniMind changed during the run"; fi
  echo "run_guard: ended $(date +%H:%M:%S), exit $status, suspended ${suspended} s"
}
trap _guard_finish EXIT
# A signal would otherwise reach the EXIT trap with status 0 and be recorded as success.
trap 'exit 129' HUP; trap 'exit 130' INT; trap 'exit 143' TERM
