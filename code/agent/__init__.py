"""A small math agent for evaluation: the model, a Python interpreter in a loop, and the sandbox that runs the code.

- sandbox.py: runs model-written Python in an isolated process and turns the result into the text the model reads.
- sandbox_runner.py: the program that runs inside the sandbox (started by sandbox.py only).
- harness.py: the loop: generate until the model opens an output block, run its code, insert the real output, resume.

scripts/eval_agent.py runs the loop over a test set against a served model and writes the run's EVAL_RESULTS format.
"""
