"""The curriculum RL agent and the held-out test agents for Megatron's RL loop (train_rl.py --langrl-env-config).

CurriculumMathAgent (code/rl/curriculum_env.yaml): training. A thin adapter: rl.agent_core.CurriculumCore holds the
environment (tiers, exclusions, the dev split, sampling, our reward and the solve-rate controller; tested on the
laptop); this class gives it Megatron's RewardOnlyAgent interface.
  - the reward is ours (rl.rewards.score_response), computed from the response text and its token count;
  - each rollout carries `correct`, read by --grpo-filter-groups-by-correctness (our Megatron patch);
  - each training rollout's correctness feeds the controller, whose state is written to CURRICULUM_STATE after every
    step and read back at start, so a restart resumes the curriculum.
HeldOutTestAgent (code/rl/heldout_eval_env.yaml): evaluation only, one agent per held-out test set.

Evaluation, for both: Megatron's PassAtEvaluationAgent counts a pass when reward == 1.0. Our reward adds a format bonus
and a length penalty (a correct, well-formed answer scores 1.1), so its pass@k would be about 0. And RewardOnlyAgent's
_evaluation calls get_reward, which our reward cannot implement (it needs the token count). So both agents score every
answer with our reward, judge passes by correctness, and report pass@1..k (k = eval_samples, Megatron's unbiased
estimator), greedy correctness (decision 7: greedy for pass@1) and the greedy answer's length.

Megatron only loads agents on its allowlist; our patch (code/patches/megatron-d6316eb45.patch) registers both
("rl.megatron_agent:..."), and the pod puts code/ on PYTHONPATH.
Environment: CURRICULUM_DIR (data/curriculum); optionally CURRICULUM_STATE.

The control run (Ideas Backlog row 33, code/rl/control_env.yaml): both agents take prompt_mode "qwen-math" and
reward_mode "boxed" (PocketRL's prompt and reward, rl.agent_core and rl.rewards.score_boxed), with max_new_tokens
(3,000) and zero_on_truncation (training: on; the held-out agent: off, as PocketRL's evaluation). Megatron's RL engine
ignores a per-answer token limit, so an answer longer than max_new_tokens is graded on its first max_new_tokens tokens,
as PocketRL's generation would have stopped there. The defaults are the main run's.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from fractions import Fraction
from dataclasses import asdict
from pathlib import Path
from typing import Any

from megatron.rl import GenericGenerationArgs
from megatron.rl.agent.api import EvaluationResponse, RewardEvaluationResult
from megatron.rl.agent.pass_at_evaluation_agent import PassAtEvaluationResponse, PassAtEvaluationResult, pass_at_k
from megatron.rl.agent.reward_only_agent import RewardOnlyAgent

from rl.agent_core import (PROMPT_MODES, REWARD_MODES, CurriculumCore, RolloutRecord, flagged_hashes, load_tier,
                           prompt_for)
from rl.curriculum_data import question_hash
from rl.rewards import RewardConfig, Score, extract_answer, extract_boxed, score_boxed, score_response


_APPEND_HANDLES: dict[str, Any] = {}


def _append_lines(path: str | None, rows) -> None:
    """JSON lines appended to path, if set, through one handle per path that stays open and is flushed per call.

    Opening and closing the file for every line cost 11 ms a line on the pod's network volume (NFS), about 11 s per
    GSPO step of 512 rollouts; a held handle costs ~0.05 ms a line (8 x H100 pod, 2026-11-26). Only rank 0 runs the
    agent (Megatron collects the rollouts there, rl_utils.py), so each file has one writer. A path whose file was
    removed or replaced since it was opened is opened again, so a recreated file gets every later line.
    """
    if not path:
        return
    f = _APPEND_HANDLES.get(path)
    if f is not None and not f.closed:
        try:
            same = os.path.samestat(os.fstat(f.fileno()), os.stat(path))
        except OSError:
            same = False
        if not same:
            f.close()
    if f is None or f.closed:
        f = _APPEND_HANDLES[path] = open(path, "a", encoding="utf-8")
    f.write("".join(json.dumps(row) + "\n" for row in rows))  # ASCII escapes: no raw U+0085 or U+2028
    f.flush()  # each call's lines reach the kernel at once: the monitor and the reports read the file during the run


def _sequence_cap() -> int | None:
    """Megatron's --inference-max-seq-length (prompt + answer), the RL engine's hard stop; None outside Megatron."""
    try:
        from megatron.training.global_vars import get_args
        return int(get_args().inference_max_seq_length)
    except Exception:  # args not initialized, or no Megatron (unit tests)
        return None


def _ended(response) -> bool:
    """The answer stopped at its end token, not at the sequence cap. Megatron's finish_reason cannot tell: it is
    "length" only when a token limit was requested (openai_streaming.py L120), and the RL engine requests none. The
    end token is the only other stop (completions.py L74), so an answer that stops short of the cap ended."""
    cap = _sequence_cap()
    return cap is None or len(response.token_ids) < cap


def _detokenize(token_ids: list[int]) -> str:
    """Text of token ids, with the run's tokenizer (Megatron's global one)."""
    from megatron.training import get_tokenizer
    return get_tokenizer().detokenize(token_ids)


def _append_jsonl(path: str | None, row: dict) -> None:
    """One JSON line, if path is set (RL_ROLLOUT_LOG, RL_ROLLOUT_LOGPROBS, RL_STEP_STATS, EVAL_RESULTS)."""
    _append_lines(path, [row])


class CorrectnessEvaluationResponse(PassAtEvaluationResponse):
    """PassAtEvaluationResponse whose metrics are judged by correctness."""
    type_name: str = 'CorrectnessEvaluationResponse'

    def metrics(self):
        metrics = {}
        if self.results:
            for k in self.results[0].pass_at:
                metrics[f'pass_at_{k}'] = [r.pass_at[k] for r in self.results]
            metrics['greedy_correct'] = [float(r.greedy_correct) for r in self.results]
            metrics['greedy_format_ok'] = [float(r.greedy_format_ok) for r in self.results]  # the SFT->RL gate
            metrics['greedy_reward'] = [r.greedy_reward for r in self.results]
            metrics['greedy_response_tokens'] = [float(r.greedy_tokens) for r in self.results]
        return metrics


EvaluationResponse.register_subclass(CorrectnessEvaluationResponse)


class _CorrectnessEvaluation:
    """Our reward and correctness-judged evaluation, for RewardOnlyAgent subclasses that define _score_text()."""

    reward_mode: str = "ours"
    max_new_tokens: int = 3000

    def _score(self, responses: list, golden: Any) -> Score:
        last = responses[-1]
        if last.token_ids is None or last.prompt_length is None:
            raise ValueError(f"{type(self).__name__} needs token ids for the length penalty (a ReturnsTokens interface)")
        num_tokens = len(last.token_ids) - last.prompt_length
        text = last.response.content
        if self.reward_mode == "boxed" and num_tokens > self.max_new_tokens:
            # PocketRL's generation stops at max_new_tokens; Megatron's runs on to the sequence cap (module docstring)
            start = last.prompt_length
            text = _detokenize(list(last.token_ids[start:start + self.max_new_tokens]))
        return self._score_text(text, golden, num_tokens, _ended(last))

    async def get_reward(self, response: str, golden: Any, finish_reason: str) -> float:
        raise NotImplementedError(f"{type(self).__name__} scores whole responses (it needs their token counts)")

    async def get_trajectory_reward(self, responses: list, conversation: list, golden: Any) -> float:
        return self._score(responses, golden).reward

    async def _evaluation(self, prompt: Any, golden: Any, request) -> RewardEvaluationResult:
        inference_request = request.inference_interface.prepare_request(prompt, request.generation_args)
        response = await self.get_rollout_response(request, inference_request)
        score = self._score([response], golden)
        result = RewardEvaluationResult(env_id=self.env_id, prompt=prompt, response=response.response,
                                        reward=score.reward, problem_id=golden.get('problem_id'))
        result.correct = score.correct
        result.format_ok = score.format_ok
        result.num_tokens = len(response.token_ids) - response.prompt_length
        return result

    async def evaluation(self, prompt: Any, golden: Any, request) -> CorrectnessEvaluationResponse:
        samples = list(await asyncio.gather(*[self._evaluation(prompt, golden, request)
                                             for _ in range(self.eval_samples)]))
        greedy_request = request.model_copy(update={'generation_args': request.generation_args.add(
            GenericGenerationArgs(top_k=1, temperature=0.0, top_p=0.0))})
        greedy = await self._evaluation(prompt, golden, greedy_request)
        n, c = len(samples), sum(s.correct for s in samples)
        result = PassAtEvaluationResult(
            prompt=greedy.prompt, problem_id=greedy.problem_id,
            pass_at={k: float(pass_at_k(n, c, k)) for k in range(1, n + 1)},
            response=[s.response for s in samples], reward=[s.reward for s in samples],
            greedy_response=greedy.response, greedy_reward=greedy.reward)
        result.correct = [s.correct for s in samples]
        result.greedy_correct = greedy.correct
        result.greedy_format_ok = greedy.format_ok
        result.greedy_tokens = greedy.num_tokens
        self._record(golden, result)
        return CorrectnessEvaluationResponse(results=[result], env_id=self.env_id)

    def _record(self, golden: Any, result) -> None:
        """One JSON line per evaluated problem in EVAL_RESULTS, if set: the per-problem record for the write-up,
        kept apart from TensorBoard and W&B (Megatron's inference-only mode does not write those)."""
        path = os.environ.get("EVAL_RESULTS")
        if not path:
            return
        row = {"env": self.env_id, "problem_id": golden.get("problem_id"), "tier": golden.get("tier"),
               "greedy_correct": result.greedy_correct, "greedy_format_ok": result.greedy_format_ok,
               "greedy_reward": result.greedy_reward,
               "greedy_tokens": result.greedy_tokens, "sample_correct": result.correct,
               "pass_at": result.pass_at,
               # the text, for the gate's reading by eye, the 10-prompt check and before/after examples; Megatron
               # gives a string or an LLMChatMessage (pass_at_evaluation_agent.py L30)
               "greedy_response": getattr(result.greedy_response, "content", result.greedy_response)}
        _append_jsonl(path, row)


def _megatron_filter_by_correctness(default: bool = True) -> bool:
    """Megatron's own --grpo-filter-groups-by-correctness from its global arguments (the agent runs inside the trainer's
    process), so the rollout log's advantages are the loss's. Outside Megatron (unit tests): the default, on."""
    try:
        from megatron.training.global_vars import get_args
        return bool(getattr(get_args(), "grpo_filter_groups_by_correctness", default))
    except Exception:  # args not initialized, or no Megatron
        return default


class CurriculumMathAgent(_CorrectnessEvaluation, RewardOnlyAgent):
    env_id: str | None = "curriculum"

    def __init__(self, curriculum_dir: str | None = None, start_tier: str = "easy", dev_fraction: float = 0.02,
                 rollouts_per_step: int = 512, steps_per_adjust: int = 50, seed: int = 1234,
                 format_bonus: float = 0.1, max_tokens: int = 1024, cache_tokens: int = 256,
                 state_path: str | None = None, eval_samples: int = 0, prompt_mode: str = "sft",
                 reward_mode: str = "ours", max_new_tokens: int = 3000, zero_on_truncation: bool = True, **kwargs):
        super().__init__(**kwargs)
        # gspo.sh exports one GSPO step's rollouts (prompts per step x group size), so the controller's step stays the
        # trainer's step when a run (or the rehearsal) changes the prompts per step; the YAML value is the default.
        rollouts_per_step = int(os.environ.get("RL_ROLLOUTS_PER_STEP", rollouts_per_step))
        self.core = CurriculumCore(
            Path(curriculum_dir or os.environ["CURRICULUM_DIR"]), start_tier=start_tier, dev_fraction=dev_fraction,
            rollouts_per_step=rollouts_per_step, steps_per_adjust=steps_per_adjust, seed=seed,
            reward=RewardConfig(format_bonus=format_bonus, max_tokens=max_tokens, cache_tokens=cache_tokens),
            filter_by_correctness=_megatron_filter_by_correctness(), prompt_mode=prompt_mode,
            reward_mode=reward_mode, max_new_tokens=max_new_tokens, zero_on_truncation=zero_on_truncation)
        self.reward_mode, self.max_new_tokens = reward_mode, max_new_tokens
        self.eval_samples = eval_samples  # in-run dev evaluation: 0 = greedy only (the solve rate of spec section 7)
        self.max_k = eval_samples
        self.state_path = state_path or os.environ.get("CURRICULUM_STATE")
        self._step_rows: list[dict] = []  # the current step's rollout rows, written when its groups are complete
        self._step_logprobs: list[dict] = []
        if self.state_path and Path(self.state_path).exists():
            self.core.load_state(json.loads(Path(self.state_path).read_text(encoding="utf-8")))

    def _score_text(self, text: str, golden: Any, num_tokens: int, ended: bool = True) -> Score:
        return self.core.score(text, golden, num_tokens, ended)

    async def get_prompt(self, validation: bool = False) -> tuple[str, Any]:
        return self.core.next_problem(validation=validation)

    async def evaluation_prompts(self, num_prompts: int, validation: bool = False) -> list[tuple[str, Any]]:
        """In-run evaluation reads the fixed dev split (decision 5), never the training tiers or a test set."""
        return [self.core.prompt_and_golden(item, self.core.prompt_mode) for item in self.core.dev_items()[:num_prompts]]

    async def _rollout_from_episode(self, request, episode, golden: Any):
        rollout = await super()._rollout_from_episode(request, episode, golden)
        score = self._score(episode.responses, golden)
        rollout.correct = score.correct  # for --grpo-filter-groups-by-correctness
        if not getattr(request, "validation", False):
            last = episode.responses[-1]
            n_gen = len(last.token_ids) - last.prompt_length
            logprobs = (last.logprobs or [])[-n_gen:] if n_gen > 0 else []
            text = last.response.content
            record = RolloutRecord(
                group=golden.get("group_id", -1), problem_id=golden.get("problem_id", ""), tier=golden.get("tier", ""),
                correct=score.correct, reward=score.reward, tokens=n_gen,
                answer=extract_boxed(text) if self.reward_mode == "boxed" else extract_answer(text),
                mean_neg_logp=(-sum(logprobs) / len(logprobs)) if logprobs else None,
                response_sha1=hashlib.sha1(text.encode("utf-8")).hexdigest())
            # Every rollout saved (metrics reference): the prompt, the response, the reward and, once the step's
            # groups are complete, the advantage; the per-token log-probs go beside them (RL_ROLLOUT_LOGPROBS).
            step = self.core.steps_recorded + 1
            self._step_rows.append({**asdict(record), "step": step, "question": golden.get("question"),
                                    "response": text})
            # The engine's own token ids go with its log-probs, so a check against another implementation scores
            # exactly the tokens the engine scored (re-tokenizing the text can split words differently).
            self._step_logprobs.append({"step": step, "group": record.group, "problem_id": record.problem_id,
                                        "logprobs": [round(float(x), 4) for x in logprobs],
                                        "prompt_ids": [int(t) for t in last.token_ids[:last.prompt_length]],
                                        "token_ids": [int(t) for t in last.token_ids[last.prompt_length:]]})
            summary = self.core.observe_rollout(record)
            if summary is not None:
                _append_lines(os.environ.get("RL_ROLLOUT_LOG"),
                              [{**row, "advantage": advantage}
                               for row, advantage in zip(self._step_rows, self.core.last_step_advantages)])
                _append_lines(os.environ.get("RL_ROLLOUT_LOGPROBS"), self._step_logprobs)
                self._step_rows, self._step_logprobs = [], []
                _append_jsonl(os.environ.get("RL_STEP_STATS"), summary)
                print(f"[curriculum] step {summary['step']}: solve {summary['solve_rate']:.3f}, mixed groups "
                      f"{summary['mixed_group_share']:.3f}, length p50 {summary['length_p50']}, "
                      f"tier position {summary['tier_position']}", flush=True)
                if self.state_path:
                    self._write_state()
        return rollout

    def _write_state(self) -> None:
        tmp = Path(f"{self.state_path}.tmp")
        tmp.write_text(json.dumps(self.core.state()), encoding="utf-8")
        tmp.replace(self.state_path)  # atomic: a crash never leaves half a file


class HeldOutTestAgent(_CorrectnessEvaluation, RewardOnlyAgent):
    """One held-out test set, for evaluation only (decision 5: no test set drives a decision).

    Prompts come in a fixed order, sorted by question hash, so the first 200 are the evaluation plan's subset
    (decision E) and asking for all of them gives the full set. MATH leaves out the 19 problems of decision 11a.
    """

    def __init__(self, test_file: str, curriculum_dir: str | None = None, eval_samples: int = 8,
                 format_bonus: float = 0.1, max_tokens: int = 1024, cache_tokens: int = 256,
                 name: str | None = None, max_prompts: int | None = None, prompt_mode: str = "sft",
                 reward_mode: str = "ours", max_new_tokens: int = 3000, zero_on_truncation: bool = False, **kwargs):
        """name: the env id in the metrics (default: the file's stem), so one set can have two agents (e.g. greedy
        on 200 and pass@1-8 on 50 in the run); max_prompts: a cap on the prompts per evaluation, below
        --rl-prompts-per-eval (the first N by hash: a fixed subset). prompt_mode, reward_mode, max_new_tokens and
        zero_on_truncation: the control run's (module docstring); evaluation does not zero unfinished answers."""
        if prompt_mode not in PROMPT_MODES or reward_mode not in REWARD_MODES:
            raise ValueError(f"prompt_mode must be one of {PROMPT_MODES} and reward_mode one of {REWARD_MODES}")
        super().__init__(**kwargs)
        path = Path(curriculum_dir or os.environ["CURRICULUM_DIR"]) / test_file
        drop = flagged_hashes(test_file)
        items = [it for it in load_tier(path) if question_hash(it.question) not in drop]
        self.excluded = len(load_tier(path)) - len(items)
        self.items = sorted(items, key=lambda it: question_hash(it.question))
        self.env_id = name or test_file.removesuffix(".jsonl")
        self.max_prompts = max_prompts
        print(f"[eval] {self.env_id}: {len(self.items)} problems, {self.excluded} excluded (decision 11a), "
              f"{eval_samples} samples per problem", flush=True)
        self.eval_samples = eval_samples
        self.max_k = eval_samples
        self.reward = RewardConfig(format_bonus=format_bonus, max_tokens=max_tokens, cache_tokens=cache_tokens)
        self.prompt_mode, self.reward_mode = prompt_mode, reward_mode
        self.max_new_tokens, self.zero_on_truncation = max_new_tokens, zero_on_truncation

    def _score_text(self, text: str, golden: Any, num_tokens: int, ended: bool = True) -> Score:
        if self.reward_mode == "boxed":
            return score_boxed(text, golden["answer"], num_tokens, ended and num_tokens <= self.max_new_tokens,
                               self.max_new_tokens, self.zero_on_truncation)
        gold = Fraction(golden["answer"]) if golden["numeric"] else golden["answer"]
        return score_response(text, gold, num_tokens, self.reward, answer_mode="tags")

    async def get_prompt(self, validation: bool = False) -> tuple[str, Any]:
        raise NotImplementedError("HeldOutTestAgent is evaluation-only: set evaluation_only: true in the env config")

    async def evaluation_prompts(self, num_prompts: int, validation: bool = False) -> list[tuple[str, Any]]:
        n = num_prompts if self.max_prompts is None else min(num_prompts, self.max_prompts)
        return [CurriculumCore.prompt_and_golden(item, self.prompt_mode) for item in self.items[:n]]
