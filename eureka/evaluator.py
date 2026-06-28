"""
Evaluation harness for trained PPO policies.

Runs one episode per eval seed (fixed tracks), collects metrics, and computes
a scalar fitness score used to rank candidates.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium.wrappers import RecordVideo

from eureka.config import (
    ENV_ID, LAP_COMPLETE_PCT,
    EVAL_SEEDS, MAX_LAP_TIME_S, YAW_RATE_REF,
    W_COMPLETION, W_LAP_TIME, W_OFF_TRACK, W_SMOOTHNESS,
    VIDEO_DIR, CONTINUOUS_ACTIONS,
)
from eureka.reward_wrapper import _register_env, LLMRewardWrapper, ACTIVE_REWARD_FILE

logger = logging.getLogger(__name__)


# data types

@dataclass
class EpisodeResult:
    seed: int
    steps: int
    completion: float # [0, 1]
    lap_time_s: Optional[float] # None if lap not completed
    off_track_steps: int
    mean_speed_ms: float
    mean_abs_yaw_rate: float
    mean_steer_delta: float
    total_base_reward: float
    total_shaped_reward: float
    component_means: dict[str, float] = field(default_factory = dict)
    component_stds: dict[str, float] = field(default_factory = dict)
    terminated_early: bool = False


@dataclass
class CandidateResult:
    candidate_id: int
    reward_code: str
    episode_results: list[EpisodeResult]
    fitness: float
    video_paths: list[str] = field(default_factory = list)

    # aggregates (populated by compute_fitness)
    mean_completion: float = 0.0
    mean_lap_time_s: Optional[float] = None
    off_track_frac: float = 0.0
    mean_yaw_rate: float = 0.0
    n_laps_completed: int   = 0


# evaluation

def _make_eval_env(seed: int, record_video: bool = False, video_prefix: str = "") -> gym.Env:
    _register_env()
    env = gym.make(
        ENV_ID,
        render_mode = "rgb_array" if record_video else None,
        lap_complete_percent = LAP_COMPLETE_PCT,
        domain_randomize = False,
        continuous = CONTINUOUS_ACTIONS,
        obs_type = "vector",
        render_lidar = record_video,
    )
    env = LLMRewardWrapper(env, ACTIVE_REWARD_FILE, terminate_on_off_track = True)
    if record_video:
        import os; os.makedirs(VIDEO_DIR, exist_ok = True)
        env = RecordVideo(
            env,
            video_folder = VIDEO_DIR,
            name_prefix = video_prefix,
            episode_trigger = lambda _: True,
            disable_logger = True,
        )
    return env


def evaluate_candidate(
    model,
    candidate_id: int,
    reward_code: str,
    record_video: bool = False,
    video_name_prefix: str = "",
) -> CandidateResult:
    episode_results = []
    video_paths = []

    for seed in EVAL_SEEDS:
        do_record = record_video
        base = video_name_prefix or f"cand{candidate_id:02d}"
        prefix = f"{base}_seed{seed}"
        env = _make_eval_env(seed, record_video = do_record, video_prefix = prefix)

        obs, _ = env.reset(seed=seed)
        wrapper = _get_llm_wrapper(env)

        done = False
        while not done:
            action, _ = model.predict(obs, deterministic = True)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

        ep = wrapper.ep_metrics
        prog = wrapper._progress

        # aggregate means and stds per reward component
        comp_means, comp_stds = _aggregate_components(ep["components"])

        result = EpisodeResult(
            seed = seed,
            steps = wrapper._step_count,
            completion = prog.completion,
            lap_time_s = prog.lap_time_s,
            off_track_steps = ep["off_track_steps"],
            mean_speed_ms = float(np.mean(ep["speeds_fwd"])) if ep["speeds_fwd"] else 0.0,
            mean_abs_yaw_rate = float(np.mean(ep["yaw_rates"])) if ep["yaw_rates"] else 0.0,
            mean_steer_delta = float(np.mean(ep["steering_deltas"])) if ep["steering_deltas"] else 0.0,
            total_base_reward = float(sum(ep["base_rewards"])),
            total_shaped_reward = float(sum(ep["shaped_rewards"])),
            component_means = comp_means,
            component_stds = comp_stds,
            terminated_early = wrapper._off_track_ctr >= 1,
        )
        episode_results.append(result)

        if do_record and hasattr(env, "video_recorder") and env.video_recorder:
            video_paths.append(env.video_recorder.path)

        env.close()

    candidate = CandidateResult(
        candidate_id = candidate_id,
        reward_code = reward_code,
        episode_results = episode_results,
        fitness = 0.0, # populated below
    )
    _fill_aggregates(candidate)
    candidate.fitness    = compute_fitness(candidate)
    candidate.video_paths = video_paths
    return candidate


def _get_llm_wrapper(env: gym.Env) -> LLMRewardWrapper:
    # this is dumb
    e = env
    while not isinstance(e, LLMRewardWrapper):
        e = e.env
    return e


def _aggregate_components(
    component_list: list[dict],
) -> tuple[dict[str, float], dict[str, float]]:
    if not component_list:
        return {}, {}
    keys = component_list[0].keys()
    arrays = {k: [d.get(k, 0.0) for d in component_list] for k in keys}
    means = {k: float(np.mean(v)) for k, v in arrays.items()}
    stds = {k: float(np.std(v))  for k, v in arrays.items()}
    return means, stds


def _fill_aggregates(c: CandidateResult) -> None:
    eps = c.episode_results

    c.mean_completion = float(np.mean([e.completion for e in eps]))
    c.off_track_frac = float(np.mean([e.off_track_steps / max(e.steps, 1) for e in eps]))
    c.mean_yaw_rate = float(np.mean([e.mean_abs_yaw_rate for e in eps]))
    c.n_laps_completed = sum(1 for e in eps if e.lap_time_s is not None)

    lap_times = [e.lap_time_s for e in eps if e.lap_time_s is not None]
    c.mean_lap_time_s = float(np.mean(lap_times)) if lap_times else None


def compute_fitness(c: CandidateResult) -> float:
    lap_norm = (
        c.mean_lap_time_s / MAX_LAP_TIME_S
        if c.mean_lap_time_s is not None
        else 1.0
    )
    fitness = (W_COMPLETION * c.mean_completion
               - W_LAP_TIME * lap_norm
               - W_OFF_TRACK * c.off_track_frac
               - W_SMOOTHNESS * (c.mean_yaw_rate / YAW_RATE_REF))
    return round(float(fitness), 6)
