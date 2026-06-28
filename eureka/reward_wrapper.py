"""
Dynamic LLM reward function loading and Gym wrapper.

Architecture:
The LLM writes a Python function to a file (_active_reward_fn.py).
LLMRewardWrapper loads this file the first time step() is called, which
means each SubprocVecEnv worker independently imports the module.

The wrapper:
1.  Builds a rich `info` dict from ground-truth env state each step
    (always computed, for internal metrics, but passed to compute_reward only
    when config.USE_INFO_DICT is True).
2.  Calls compute_reward(obs, action, base_reward, info)
    when USE_INFO_DICT is True, or
    compute_reward(obs, action, base_reward, car, env)
    when USE_INFO_DICT is False.
3.  Accumulates metrics per episode for the evaluator.
4.  Terminates the episode if all 4 wheels are off-road for too long.
5.  Tracks lap progress.
"""
from __future__ import annotations

import importlib.util
import logging
import math
from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium.envs.registration import register, registry
from stable_baselines3.common.monitor import Monitor

from eureka.config import (
    ACTIVE_REWARD_FILE, ENV_ID, ENV_ENTRY_POINT,
    OFF_TRACK_TERMINATE_STEPS, LAP_COMPLETE_PCT, FPS, MAX_EVAL_STEPS,
    USE_INFO_DICT, CONTINUOUS_ACTIONS,
)

logger = logging.getLogger(__name__)


def _default_prev_action():
    # placeholder prev action
    # works for both action spaces
    if CONTINUOUS_ACTIONS:
        return np.zeros(3, dtype = np.float32)
    return 0


# reward function io

def write_reward_fn(code_str: str, path: str = ACTIVE_REWARD_FILE) -> None:
    with open(path, "w") as f:
        f.write(code_str)
    logger.info("Reward function written to %s", path)

# inject environment source code modules into the reward function's namespace so it can use them
def _load_module(path: str):
    spec = importlib.util.spec_from_file_location("_reward_fn", path)
    module = importlib.util.module_from_spec(spec)
    try:
        import car_dynamics_advanced
        import car_racing_advanced
        module.__dict__["car_dynamics_advanced"] = car_dynamics_advanced
        module.__dict__["car_racing_advanced"] = car_racing_advanced
    except ImportError:
        logger.warning("Could not pre-import environment source modules into reward fn")
    spec.loader.exec_module(module)
    return module


# lap progress tracking

class _ProgressTracker:

    def __init__(self, track: list) -> None:
        self._track_xy = np.array([[cx, cy] for _, _, cx, cy in track])
        self._n = len(track)
        self.max_idx: int = 0
        self.lap_done: bool = False
        self.lap_step: Optional[int] = None # step at which lap completed

    def reset(self) -> None:
        self.max_idx = 0
        self.lap_done = False
        self.lap_step = None

    def update(self, x: float, y: float, step: int) -> float:
        diffs = self._track_xy - np.array([x, y])
        idx = int(np.argmin((diffs ** 2).sum(axis=1)))

        prev = self.max_idx

        if idx > self.max_idx:
            self.max_idx = idx
            if not self.lap_done and self.max_idx / self._n >= LAP_COMPLETE_PCT:
                self.lap_done = True
                self.lap_step = step

        return max(0.0, float(self.max_idx - prev))

    @property
    def completion(self) -> float:
        # fraction of track completed
        if self.lap_done:
            return 1.0
        return self.max_idx / self._n

    @property
    def lap_time_s(self) -> Optional[float]:
        # lap time in seconds, None if not completed
        if self.lap_step is None:
            return None
        return self.lap_step / FPS


# main wrapper

class LLMRewardWrapper(gym.Wrapper):
    """
    Gymnasium wrapper that replaces the step reward with an LLM-generated one.
    """

    def __init__(
        self,
        env: gym.Env,
        reward_module_path: str = ACTIVE_REWARD_FILE,
        terminate_on_off_track: bool = False,
    ) -> None:
        super().__init__(env)
        self._module_path = reward_module_path
        self._module = None # loaded on first step() call
        self._progress = None # _ProgressTracker built after reset()
        self._prev_action = _default_prev_action()
        self._off_track_ctr = 0
        self._step_count = 0
        self.terminate_on_off_track = terminate_on_off_track

        # episode metric accumulators
        self.ep_metrics: dict[str, list] = {}

    # gym API

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_action  = _default_prev_action()
        self._off_track_ctr = 0
        self._step_count = 0
        self.ep_metrics = {
            "base_rewards": [],
            "shaped_rewards": [],
            "components": [], # list of dicts
            "speeds_fwd": [],
            "yaw_rates": [],
            "steering_deltas": [],
            "off_track_steps": 0,
        }

        # build progress tracker from the current track layout
        track = self.env.unwrapped.track
        self._progress = _ProgressTracker(track)

        return obs, info

    def step(self, action):
        obs, base_reward, terminated, truncated, info = self.env.step(action)

        car = self.env.unwrapped.car
        self._step_count += 1

        if info.get("lap_finished") and not self._progress.lap_done:
            self._progress.lap_done = True
            self._progress.lap_step = self._step_count


        # info dict creation
        hull = car.hull
        hull_fwd = hull.GetWorldVector((0, 1))
        hull_side = hull.GetWorldVector((1, 0))
        vel = hull.linearVelocity
        v_fwd = hull_fwd[0] * vel[0] + hull_fwd[1] * vel[1]
        v_lat = hull_side[0] * vel[0] + hull_side[1] * vel[1]
        yaw_rate = hull.angularVelocity
        steer = car.wheels[0].joint.angle
        wheels_on = sum(1 for w in car.wheels if len(w.tiles) > 0)
        all_off = (wheels_on == 0)
        hx, hy = hull.position
        progress_delta = self._progress.update(hx, hy, self._step_count)

        if CONTINUOUS_ACTIONS:
            steering_delta = abs(float(action[0]) - float(self._prev_action[0]))
        else:
            steering_delta = abs(int(action) - int(self._prev_action))

        gt_info = {
            "v_forward": v_fwd,
            "v_lateral": v_lat,
            "yaw_rate": yaw_rate,
            "steering_angle": steer,
            "speed_ms": math.hypot(vel[0], vel[1]),
            "wheels_on_track": wheels_on,
            "all_wheels_off": all_off,
            "track_completion": self._progress.completion,
            "progress_delta": progress_delta,
            "steering_delta": steering_delta,
            "mean_contamination": float(np.mean(obs[24:28])),
        }

        # llm reward function
        if self._module is None:
            self._module = _load_module(self._module_path)

        try:
            if USE_INFO_DICT:
                shaped_reward, components = self._module.compute_reward(obs, action, base_reward, gt_info)
            else:
                shaped_reward, components = self._module.compute_reward(obs, action, base_reward, car, self.env.unwrapped)
        except Exception as exc:
            logger.error("compute_reward raised %s, falling back to base", exc)
            shaped_reward = base_reward
            components = {"base_only": base_reward}

        # off-track termination (eval only)
        if all_off:
            self._off_track_ctr += 1
        else:
            self._off_track_ctr = 0

        if self.terminate_on_off_track and self._off_track_ctr >= OFF_TRACK_TERMINATE_STEPS:
            terminated = True

        # accumulate metricS
        self.ep_metrics["base_rewards"].append(base_reward)
        self.ep_metrics["shaped_rewards"].append(shaped_reward)
        self.ep_metrics["components"].append(components)
        self.ep_metrics["speeds_fwd"].append(v_fwd)
        self.ep_metrics["yaw_rates"].append(abs(yaw_rate))
        self.ep_metrics["steering_deltas"].append(gt_info["steering_delta"])
        if all_off:
            self.ep_metrics["off_track_steps"] += 1

        self._prev_action = action
        info.update(gt_info)
        info["shaped_reward"] = shaped_reward
        info["reward_components"] = components

        return obs, shaped_reward, terminated, truncated, info


# env factory

def _register_env() -> None:
    if ENV_ID in registry:
        del registry[ENV_ID]
    register(id = ENV_ID, entry_point = ENV_ENTRY_POINT, max_episode_steps = MAX_EVAL_STEPS)


def make_train_env() -> gym.Env:
    _register_env()
    env = gym.make(
        ENV_ID,
        render_mode = None,
        lap_complete_percent = LAP_COMPLETE_PCT,
        domain_randomize = True,
        continuous = CONTINUOUS_ACTIONS,
        obs_type = "vector",
        render_lidar = False,
    )
    env = LLMRewardWrapper(env, ACTIVE_REWARD_FILE, terminate_on_off_track = False)
    return Monitor(env)
