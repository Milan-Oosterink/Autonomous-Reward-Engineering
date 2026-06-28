"""
Main EUREKA orchestration loop.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from eureka.config import (
    ACTIVE_REWARD_FILE, LOG_DIR, RESULTS_DIR, MODEL_DIR, PROMPT_LOG_DIR,
    K, N_CYCLES, N_ENVS, N_STEPS, TRAINING_STEPS,
    PPO_LR, PPO_BATCH, PPO_EPOCHS, PPO_GAMMA, PPO_GAE, PPO_CLIP, PPO_ENT,
    PPO_SDE_SAMPLE_FREQ,
    VIDEO_DIR, MAX_CANDIDATES_PER_REQUEST, EVAL_SEEDS, INTERMEDIATE_EVAL,
    USE_INFO_DICT, CONTINUOUS_ACTIONS, LLM_TEMPERATURE,
)
from eureka.evaluator import CandidateResult, evaluate_candidate
from eureka.llm_client import GeminiClient
from eureka.reflection import build_reflection
from eureka.reward_wrapper import make_train_env, write_reward_fn

# source file loader

def _load_env_source() -> str:
    """
    Read car_dynamics_advanced.py and car_racing_advanced.py from the working and format them for the LLM prompt
    """
    blocks: list[str] = []
    for fname in ("car_dynamics_advanced.py", "car_racing_advanced.py"):
        try:
            with open(fname, encoding="utf-8") as f:
                code = f.read()
            blocks.append(
                f"# ══ {fname} ══\n"
                f"```python\n{code}\n```"
            )
        except FileNotFoundError:
            logger.warning("Source file not found: %s, LLM context will be incomplete", fname)
    return "\n\n".join(blocks)


def _log_prompt(prompt: str, label: str) -> None:
    # log writer
    import time
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    fname = f"{label}_{timestamp}.txt"
    path = os.path.join(PROMPT_LOG_DIR, fname)
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(prompt)
        logger.debug("Prompt logged -> %s", path)
    except OSError as exc:
        logger.warning("Could not write prompt log %s: %s", path, exc)

logger = logging.getLogger(__name__)

class NoValidCandidatesError(RuntimeError):
    """
    Cool custom exception to raise when the LLM fails to produce any valid candidates in a cycle.
    """


from eureka.prompts import (
    get_prompt_pieces, INITIAL_PROMPT_TEMPLATE, MUTATION_PROMPT_TEMPLATE,
)

# code extraction
_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_code(llm_response: str) -> Optional[str]:
    """
    Pull the first Python code block out of the LLM response.
    """
    match = _CODE_FENCE_RE.search(llm_response)
    code  = match.group(1).strip() if match else llm_response.strip()

    # validate: must be parseable Python containing compute_reward
    try:
        import ast
        tree = ast.parse(code)
        fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        if "compute_reward" not in fn_names:
            raise ValueError("compute_reward not defined")
    except Exception as exc:
        logger.warning("LLM code extraction failed (%s) - discarding response", exc)
        return None

    # prepend numpy import if it is missing
    if "import numpy" not in code:
        code = "import numpy as np\n\n" + code

    return code

# dummy environment for smoke-testing compute_reward without a real environment

class _DummyWheel:
    tiles = set()
    omega = 5.0
    contamination = 0.0
    class joint:
        angle = 0.05

class _DummyHull:
    linearVelocity = (10.0, 0.5)
    angularVelocity = 0.1
    angle = 0.0
    position = (50.0, 50.0)
    @staticmethod
    def GetWorldVector(v):
        return v

class _DummyCar:
    hull = _DummyHull()
    wheels = [_DummyWheel(), _DummyWheel(), _DummyWheel(), _DummyWheel()]
    fuel_spent = 0.0

class _DummyEnv:
    # minimal dummy environment
    car = _DummyCar()
    tile_visited_count = 15
    track = [(0, 0, float(i), float(i)) for i in range(300)]
    new_lap = False
    t = 1.5

def validate_reward_fn(code: str) -> tuple[bool, str]:
    """
    Smoke-test the extracted function by calling it with dummy inputs.
    """
    import numpy as np

    dummy_obs = np.zeros(28, dtype=np.float32)
    dummy_obs[16] = 0.3 # some forward speed
    dummy_action = (
        np.array([0.1, 0.5, 0.0], dtype=np.float32)
        if CONTINUOUS_ACTIONS else 3
    )
    dummy_base = -0.1

    ns = {}
    try:
        import car_dynamics_advanced
        import car_racing_advanced
        ns["car_dynamics_advanced"] = car_dynamics_advanced
        ns["car_racing_advanced"] = car_racing_advanced
    except ImportError:
        pass

    try:
        exec(code, ns)
        if USE_INFO_DICT:
            dummy_info = {
                "v_forward": 10.0, "v_lateral": 0.0, "yaw_rate": 0.1,
                "steering_angle": 0.0, "speed_ms": 10.0,
                "wheels_on_track": 4, "all_wheels_off": False,
                "track_completion": 0.1, "progress_delta": 1.0,
                "steering_delta": 0.0, "mean_contamination": 0.0,
            }
            result = ns["compute_reward"](dummy_obs, dummy_action, dummy_base, dummy_info)
        else:
            dummy_env = _DummyEnv()
            result = ns["compute_reward"](
                dummy_obs, dummy_action, dummy_base, dummy_env.car, dummy_env
            )
        reward, components = result
        assert isinstance(reward, (int, float)), "reward must be numeric"
        assert isinstance(components, dict), "components must be dict"
        for k, v in components.items():
            assert isinstance(v, (int, float)), f"component '{k}' must be float"
        return True, ""
    except Exception as exc:
        return False, str(exc)


# ----------------------------- training ------------------------------

class PeriodicEvalCallback(BaseCallback):
    """
    SB3 callback that evaluates the current policy on EVAL_SEEDS at fixed
    fractions of training.
    """

    # at which fractions of training to do intermediate evaluations
    EVAL_FRACTIONS_FULL = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    EVAL_FRACTIONS_FINAL = [1.00]

    def __init__(
        self,
        candidate_id: int,
        reward_code: str,
        total_timesteps: int,
        record_videos: bool = True,
        log_path: Optional[str] = None,
    ) -> None:
        super().__init__(verbose=0)
        self.candidate_id = candidate_id
        self.reward_code = reward_code
        self.total_timesteps = total_timesteps
        self.record_videos = record_videos
        self.snapshots: list[tuple[float, CandidateResult]] = []
        fractions = (self.EVAL_FRACTIONS_FULL if INTERMEDIATE_EVAL
                                else self.EVAL_FRACTIONS_FINAL)
        self._checkpoints = sorted(fractions)
        self._next_idx = 0
        self._log_path = log_path or os.path.join(
            LOG_DIR, f"cand{candidate_id:02d}_eval_log.txt"
        )
        # write header once
        os.makedirs(os.path.dirname(self._log_path) or ".", exist_ok=True)
        with open(self._log_path, "w", encoding="utf-8") as fh:
            fh.write(f"=== Candidate {candidate_id} - Periodic Evaluation Log ===\n")
            fh.write(f"total_timesteps = {total_timesteps:,}\n")
            fh.write(f"eval_seeds      = {EVAL_SEEDS}\n\n")

    # sb3 interface

    def _on_step(self) -> bool:
        return True # required by BaseCallback

    def _on_rollout_end(self) -> None:
        # check if we have reached any evaluation checkpoints
        frac = self.num_timesteps / self.total_timesteps
        while (self._next_idx < len(self._checkpoints)
               and frac >= self._checkpoints[self._next_idx]):
            self._evaluate_at(self._checkpoints[self._next_idx])
            self._next_idx += 1

    # evaluation

    def _evaluate_at(self, fraction: float) -> None:
        is_final = fraction >= 0.99
        pct_label = f"{fraction * 100:.0f}pct"

        logger.info(
            "Periodic eval: candidate %d @ %s"
            "(%d / %d steps)",
            self.candidate_id, pct_label,
            self.num_timesteps, self.total_timesteps,
        )

        result = evaluate_candidate(
            self.model,
            self.candidate_id,
            self.reward_code,
            record_video = is_final and self.record_videos,
            video_name_prefix = f"cand{self.candidate_id:02d}_{pct_label}",
        )
        self.snapshots.append((fraction, result))
        self._append_log(fraction, result)

        logger.info(
            "fitness=%.4f  completion=%.0f%%  lap=%s  off=%.1f%%",
            result.fitness, result.mean_completion * 100,
            f"{result.mean_lap_time_s:.1f}s" if result.mean_lap_time_s else "DNF",
            result.off_track_frac * 100,
        )

    def _append_log(self, fraction: float, result: CandidateResult) -> None:
        # append one evaluation block to the log file of this candidate
        from eureka.reflection import build_reflection
        pct = fraction * 100
        with open(self._log_path, "a", encoding="utf-8") as fh:
            fh.write(f"\n{'-' * 60}\n")
            fh.write(
                f"CHECKPOINT  {pct:.0f}%  "
                f"({self.num_timesteps:,} / {self.total_timesteps:,} steps)\n"
            )
            fh.write(f"{'-' * 60}\n")
            fh.write(build_reflection(result))
            fh.write("\n")


def _train_candidate(
    candidate_id: int,
    reward_code: str,
    record_videos: bool = True,
    seed: int  = 0,
) -> tuple[PPO, list[tuple[float, CandidateResult]]]:
    """
    Train a fresh PPO policy.
    """
    logger.info(
        "Training candidate %d (%d steps * %d envs * %d steps/env)",
        candidate_id, TRAINING_STEPS // (N_ENVS * N_STEPS), N_ENVS, N_STEPS,
    )

    vec_env = make_vec_env(
        make_train_env,
        n_envs = N_ENVS,
        seed = seed,
        vec_env_cls = SubprocVecEnv,
    )
    vec_env = VecMonitor(vec_env)

    model = PPO(
        policy = "MlpPolicy",
        env = vec_env,
        n_steps = N_STEPS,
        batch_size = PPO_BATCH,
        n_epochs = PPO_EPOCHS,
        gamma = PPO_GAMMA,
        gae_lambda = PPO_GAE,
        clip_range = PPO_CLIP,
        ent_coef = PPO_ENT,
        learning_rate = PPO_LR,
        use_sde = CONTINUOUS_ACTIONS,
        sde_sample_freq = PPO_SDE_SAMPLE_FREQ if CONTINUOUS_ACTIONS else -1,
        verbose = 1,
        seed = seed,
    )

    eval_cb = PeriodicEvalCallback(
        candidate_id = candidate_id,
        reward_code = reward_code,
        total_timesteps = TRAINING_STEPS,
        record_videos = record_videos,
    )

    model.learn(
        total_timesteps = TRAINING_STEPS,
        callback = eval_cb,
        progress_bar = True,
    )
    vec_env.close()
    return model, eval_cb.snapshots




@dataclass
class GenerationRecord:
    cycle: int
    candidates: list[CandidateResult]
    best_fitness: float
    timestamp: float = field(default_factory=time.time)

# reward refinement loop
class EurekaLoop:
    """
    Orchestrates the full EUREKA-style reward-search loop.
    """

    def __init__(
        self,
        record_videos: bool = True,
        resume_from: Optional[str] = None,
    ) -> None:
        self.client = GeminiClient()
        self.record_videos = record_videos
        self.history: list[GenerationRecord] = []
        self._best: CandidateResult | None = None
        self._cand_counter = 0

        for d in (RESULTS_DIR, LOG_DIR, VIDEO_DIR, MODEL_DIR, PROMPT_LOG_DIR):
            os.makedirs(d, exist_ok=True)

        if resume_from:
            self._load_checkpoint(resume_from)

    def run(self) -> CandidateResult:
        """
        Execute N_CYCLES of the EUREKA loop.
        Returns the overall best CandidateResult.
        """
        logger.info("Starting EUREKA loop: %d cycles * %d candidates", N_CYCLES, K)

        for cycle in range(1, N_CYCLES + 1):
            logger.info("-" * 60)
            logger.info("CYCLE %d / %d", cycle, N_CYCLES)
            logger.info("-" * 60)

            is_first_cycle = (cycle == 1)
            candidates = self._run_cycle(cycle, is_first_cycle)

            best = max(candidates, key=lambda c: c.fitness)
            self._best = best

            record = GenerationRecord(
                cycle = cycle,
                candidates = candidates,
                best_fitness = best.fitness,
            )
            self.history.append(record)
            self._save_checkpoint(cycle)
            self._save_best(cycle)

            logger.info("Cycle %d complete - best fitness=%.4f  "
                        "completion=%.0f%%  lap=%s",
                        cycle, best.fitness,
                        best.mean_completion * 100,
                        f"{best.mean_lap_time_s:.1f}s" if best.mean_lap_time_s else "DNF")

        return max(
            (c for gen in self.history for c in gen.candidates),
            key=lambda c: c.fitness,
        )

    # internals

    def _run_cycle(
        self, cycle: int, is_first: bool
    ) -> list[CandidateResult]:
        """Generate, train, and evaluate K candidates for one cycle."""

        # one new candidate slot is reserved for the carried-over best
        n_new = K if is_first else K - 1

        codes: list[tuple[int, str]] = [] # (cand_id, code)

        # carry best forward
        if not is_first and self._best is not None:
            self._cand_counter += 1
            logger.info("Carrying best candidate %d forward as candidate %d",
                        self._best.candidate_id, self._cand_counter)
            codes.append((self._cand_counter, self._best.reward_code))

        # generate new candidates via LLM
        reflections = (
            [build_reflection(self._best)] if self._best is not None else []
        )

        if n_new > 0:
            new_codes = self._generate_codes_batch(
                n_new = n_new,
                is_first = is_first,
                reflections = reflections,
                cycle = cycle,
            )
            if not new_codes:
                raise NoValidCandidatesError(
                    f"Cycle {cycle}: the LLM produced 0 valid reward functions "
                    f"out of {n_new} requested (every response either failed "
                    f"to parse or failed validation). No fallback is used by "
                    f"design - stopping the run. See the prompt log under "
                    f"{PROMPT_LOG_DIR}/ for the exact request that was sent."
                )
            for code in new_codes:
                self._cand_counter += 1
                codes.append((self._cand_counter, code))

        # train and evaluate each candidate
        results: list[CandidateResult] = []
        for cand_id, code in codes:
            # check if this is the carried-over best so we can reuse its metrics
            if (self._best is not None
                    and code == self._best.reward_code
                    and cand_id != self._best.candidate_id):
                import copy
                result = copy.deepcopy(self._best)
                result.candidate_id = cand_id
                results.append(result)
                logger.info("Candidate %d: carried best (fitness=%.4f)", cand_id, result.fitness)
                continue

            # code is guaranteed to be valid here
            write_reward_fn(code, ACTIVE_REWARD_FILE)

            t0 = time.time()
            model, snapshots = _train_candidate(
                candidate_id = cand_id,
                reward_code = code,
                record_videos = self.record_videos,
                seed = cycle * 1000 + cand_id, # beautiful randomness
            )
            t_train = time.time() - t0

            # save model weights after training
            # done aved before evaluation so weights are not lost if evaluation fails
            model_stem = os.path.join(
                MODEL_DIR, f"cycle{cycle:02d}_cand{cand_id:02d}"
            )
            model.save(model_stem)
            logger.info("Model weights saved -> %s.zip", model_stem)

            if snapshots:
                _, result = snapshots[-1]
            else:
                # shouldn't happen 
                logger.warning("No snapshots recorded for candidate %d - evaluating now", cand_id)
                result = evaluate_candidate(model, cand_id, code, record_video=self.record_videos)
            results.append(result)

            # rename the saved model to include the fitness score
            final_stem = os.path.join(
                MODEL_DIR,
                f"cycle{cycle:02d}_cand{cand_id:02d}_fit{result.fitness:+.4f}",
            )
            try:
                os.rename(model_stem + ".zip", final_stem + ".zip")
            except OSError as e:
                logger.warning("Could not rename model file: %s", e)
                final_stem = model_stem # fall back to original name

            logger.info(
                "Candidate %d: fitness=%.4f  completion=%.0f%%  "
                "lap=%s  off=%.1f%%  train_time=%.0fs  "
                "(%d eval checkpoints logged)",
                cand_id, result.fitness,
                result.mean_completion * 100,
                f"{result.mean_lap_time_s:.1f}s" if result.mean_lap_time_s else "DNF",
                result.off_track_frac * 100,
                t_train,
                len(snapshots),
            )

            # save code
            code_path = os.path.join(
                RESULTS_DIR, f"cycle{cycle:02d}_cand{cand_id:02d}.py"
            )
            with open(code_path, "w") as f:
                f.write(f"# cycle={cycle}  candidate={cand_id}  "
                        f"fitness={result.fitness:.4f}\n\n")
                f.write(code)

        return results

    # llm code generation

    def _generate_codes_batch(
        self,
        n_new: int,
        is_first: bool,
        reflections: list[str],
        cycle: int,
    ) -> list[str]:
        """
        Ask the LLM for up to n_new reward functions.
        """
        phase = "initial" if is_first else "mutation"

        env_source = _load_env_source()
        system_context_template, task_description, format_instruction = get_prompt_pieces()
        system_context = system_context_template.format(env_source=env_source)

        if is_first:
            prompt = INITIAL_PROMPT_TEMPLATE.format(
                system_context = system_context,
                task_description = task_description,
                format_instruction = format_instruction,
                candidate_id = "each of the requested candidates",
            )
        else:
            reflections_text = "\n\n".join(
                f"-- Reflection for elite #{i+1} --\n{r}"
                for i, r in enumerate(reflections)
            )
            prompt = MUTATION_PROMPT_TEMPLATE.format(
                system_context = system_context,
                task_description = task_description,
                reflections = reflections_text,
                format_instruction = format_instruction,
                candidate_id = "each of the requested candidates", # need to change this at some point
            )

        logger.info(
            "LLM batch generation: requesting %d candidate(s) in a single "
            "call (max %d per underlying API request, temperature=%.2f)",
            n_new, MAX_CANDIDATES_PER_REQUEST, LLM_TEMPERATURE,
        )
        _log_prompt(prompt, f"cycle{cycle:02d}_{phase}_request")

        try:
            raw_responses = self.client.generate_batch(
                prompt, n = n_new, temperature = LLM_TEMPERATURE,
            )
        except Exception as exc:
            logger.error(
                "LLM batch call failed: %s, zero candidates produced this cycle",
                exc,
            )
            raw_responses = []

        # extract and validate
        codes: list[str] = []
        for idx, response in enumerate(raw_responses):
            code = extract_code(response)
            if code is None:
                logger.warning("Candidate slot %d: response did not parse - dropping", idx)
                continue
            ok, err = validate_reward_fn(code)
            if not ok:
                logger.warning(
                    "Candidate slot %d: failed validation (%s) - dropping",
                    idx, err,
                )
                continue
            codes.append(code)

        logger.info(
            "LLM batch generation: %d/%d candidate(s) valid", len(codes), n_new,
        )
        return codes

    # persistence in case a run ever fails halfway through

    def _save_checkpoint(self, cycle: int) -> None:
        path = os.path.join(RESULTS_DIR, "checkpoint.json")
        data = {
            "cycle": cycle,
            "cand_counter": self._cand_counter,
            "history": [
                {
                    "cycle": r.cycle,
                    "best_fitness": r.best_fitness,
                    "candidates": [
                        {
                            "id": c.candidate_id,
                            "fitness": c.fitness,
                            "completion": c.mean_completion,
                            "lap_time_s": c.mean_lap_time_s,
                            "off_track": c.off_track_frac,
                            "reward_code": c.reward_code,
                        }
                        for c in r.candidates
                    ],
                }
                for r in self.history
            ],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.debug("Checkpoint saved -> %s", path)

    def _load_checkpoint(self, path: str) -> None:
        with open(path) as f:
            data = json.load(f)
        self._cand_counter = data.get("cand_counter", 0)
        logger.info("Resumed from checkpoint at cycle %d", data.get("cycle", 0))

    def _save_best(self, cycle: int) -> None:
        if self._best is None:
            return
        # save best reward function code
        fname = os.path.join(
            RESULTS_DIR,
            f"cycle{cycle:02d}_best_fit{self._best.fitness:.4f}.py",
        )
        with open(fname, "w") as f:
            f.write(
                f"# cycle={cycle}  fitness={self._best.fitness:.4f}\n"
                f"# completion={self._best.mean_completion*100:.1f}%  "
                f"lap={self._best.mean_lap_time_s}s\n\n"
            )
            f.write(self._best.reward_code)

        # copy the best model weights
        best_model_src = os.path.join(
            MODEL_DIR,
            f"cycle{cycle:02d}_cand{self._best.candidate_id:02d}"
            f"_fit{self._best.fitness:+.4f}.zip",
        )
        best_model_dst = os.path.join(MODEL_DIR, f"cycle{cycle:02d}_best.zip")
        try:
            shutil.copy2(best_model_src, best_model_dst)
            logger.info("Best model copied -> %s", best_model_dst)
        except FileNotFoundError:
            logger.warning(
                "Best model source not found (%s), skipping copy", best_model_src
            )
