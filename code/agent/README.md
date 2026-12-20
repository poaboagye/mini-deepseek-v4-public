# The math agent and its sandbox

A small agent for evaluation: a Qwen2.5-Math-style model (here, the GSPO model from the control run) with a Python
interpreter in a loop. The model already writes code in ```` ```python ```` blocks followed by an
```` ```output ```` block. Without an interpreter it invents that output; with one, the output is real. The evaluation
compares the two on the same problems, so the harness has to be identical in both setups except for whether the
code runs, and the sandbox has to make cheating impossible.

| File | What it does |
|---|---|
| `harness.py` | The loop, the three setups (A0: no interpreter; A1: one code run; A3: three), seeds, and the client for an OpenAI-compatible server such as vLLM |
| `sandbox.py` | Runs a program in isolation, formats the observation, and the self-test that tries every cheat before a run |
| `sandbox_runner.py` | The trusted program inside the sandbox: drops privileges if asked, installs the seccomp filter, runs the model's code |
| `requirements-sandbox.txt` | The pinned packages of the separate Python environment that runs the model's code |
| `../scripts/eval_agent.py` | Runs one setup over a test set and writes the control run's EVAL_RESULTS format, a log of every trajectory and a summary |

## One trajectory

1. Generate. In a setup with an interpreter, generation stops at the string ```` ```output ````.
2. Run the last ```` ```python ```` block of that turn (ToRA's rule), insert
   `"\n```output\n" + observation + "\n```\n"` after the model's text, and generate again (Qwen2.5-Math's format).
3. A request beyond the setup's budget ends the trajectory, as ToRA and Qwen do, so no invented output enters a setup
   with an interpreter. The trajectory also ends at the end token or at the cap of 3,584 tokens (prompt plus answer).
4. Grade the model's own text only, never an inserted output, with the control run's grader.

The observation is what Qwen2.5-Math's evaluation code shows (MIT licence; derived from ToRA's): the stripped stdout;
"Done" when nothing printed; the last traceback line on an error; "Timeout Error"; anything longer than 400
characters cut to its first and last 200. Two bugs of that executor are fixed: a final bare expression is evaluated
after the whole program runs, so earlier prints are kept and a final assignment is not a SyntaxError; and
`if __name__ == "__main__":` blocks run.

## Why the agent cannot cheat

| What a program might try | What stops it | Checked by |
|---|---|---|
| Read the gold answers, our outputs or our code | Not mounted in the sandbox (bubblewrap); without bubblewrap, unreadable by the unprivileged user the code runs as | `test_planted_answers_are_not_there`; self-test "protected paths unreadable" |
| Ask the internet or the model server | No network namespace (bubblewrap); seccomp refuses every socket, also without bubblewrap | `test_no_network_even_without_the_filter`, `test_cannot_reach_a_server_on_this_machine`, `test_no_sockets` |
| Start another program | seccomp refuses fork, vfork, clone3, clone without CLONE_THREAD, exec and io_uring; threads still work | `test_no_new_processes`, `test_threads_still_work` |
| Touch other processes | A separate PID namespace (bubblewrap); seccomp refuses ptrace, reading other processes' memory and signals to others | `test_no_other_processes_visible`, `test_cannot_signal_another_process` |
| Change the system or leave something for a later run | Read-only root, /usr and environment; a fresh /work and /tmp for every run | `test_only_its_own_folder_is_writable`, `test_nothing_is_kept_between_runs` |
| Fool the grader | Inserted outputs are never graded; the grader compares answers without eval | `test_inserted_output_is_never_graded`, `test_payloads_are_not_run_and_not_correct` |
| Run away | Wall clock (alarm, then a hard kill), CPU time, address space, file size, bounded output capture | `test_timeout_when_the_program_swallows_the_alarm`, `test_memory_limit`, `test_endless_printing_is_bounded` |

`scripts/eval_agent.py` runs the self-test before every evaluation and stops unless every check holds. Its report
goes into the summary. Two things are out of scope by design: a program chooses what the model reads (that is what
running code means), and a model may have memorized a benchmark (the evaluation handles that with a generated,
contamination-free set).

## Running it

Three environments, kept apart: the server's (`requirements-serving.txt`), the harness's (`requirements-harness.txt`)
and the sandbox's (`requirements-sandbox.txt`). `../scripts/part05_run.sh` runs the whole pre-registered experiment of
Part 05 against a served model: the checksums of the two test sets, the pilot, the rules fixed before it, the main
setups and the paired tests. Five scripts read its output folder afterwards. `../scripts/analyze_part05.py` runs all
the tests fixed before the main run (H1 to H3, and one run against three). Three are exploratory:
`../scripts/analyze_part05_explore.py` applies the methods of Parts 01 to 04 to every setup,
`../scripts/analyze_part05_invented.py` runs the code the model wrote without an interpreter and checks the outputs it
made up, and `../scripts/analyze_part05_grader.py` checks the grader with a second grader (Math-Verify) on every answer
and mutation tests on real answers. `../scripts/part05_grader_audit.py` prepares the blind check of the grader by a
person: it draws the answers, serves a sheet that hides each answer's setup and both verdicts, and scores the ratings
against both graders.

On a machine where bubblewrap can start (most Linux desktops):

```bash
python3.12 -m venv /opt/agent-sandbox && /opt/agent-sandbox/bin/pip install -r agent/requirements-sandbox.txt
python scripts/eval_agent.py http://127.0.0.1:8000 MODEL TOKENIZER_DIR TEST_FILE out_A3.jsonl --arm A3 \
    --samples 16 --python /opt/agent-sandbox/bin/python
```

In a container that forbids new namespaces (check with
`python -c "from agent.sandbox import bubblewrap_works; print(bubblewrap_works('/opt/agent-sandbox/bin/python'))"`),
run as root with `--isolation process --run-as nobody`, and keep the data, the code and the outputs in a folder only
root can read (for example under `/root`, mode 700). The self-test checks that the unprivileged user cannot read them.

## Tests

```bash
python -m unittest tests.test_agent_sandbox tests.test_agent_harness tests.test_eval_agent
```

The bubblewrap tests are skipped where bubblewrap cannot start; the seccomp tests need x86-64 Linux; the end-to-end
test runs the real sandbox and grader against a fake model server, including two programs that try to cheat.
