"""
Evaluate a saved PPO agent on the OOD physics environment.
"""
from __future__ import annotations

import argparse
import os
import warnings
warnings.filterwarnings("ignore")

from stable_baselines3 import PPO


def main() -> None:
    p = argparse.ArgumentParser(
        description = "OOD evaluation: run a saved agent on altered physics."
    )
    p.add_argument(
        "--model", required = True,
        help = "Path to saved model .zip  "
             "(e.g. eureka_results/models/cycle03_best.zip)",
    )
    p.add_argument(
        "--out-dir", default = "eureka_results/ood",
        help = "Folder for logs and videos  (default: eureka_results/ood)",
    )
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model_stem = os.path.splitext(os.path.basename(args.model))[0]
    run_dir = os.path.join(args.out_dir, model_stem)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, f"{model_stem}_ood_eval_log.txt")
    video_dir = os.path.join(run_dir, "videos")

    from eureka.config import (
        EVAL_SEEDS, MAX_EVAL_STEPS, LAP_COMPLETE_PCT, CONTINUOUS_ACTIONS,
        USE_INFO_DICT, ACTIVE_REWARD_FILE,
    )

    # this is a stupid fix
    # write a dummy reward function because I made it in a dumb way
    from eureka.reward_wrapper import write_reward_fn
    if USE_INFO_DICT:
        _passthrough = (
            "import numpy as np\n\n"
            "def compute_reward(obs, action, base_reward, info):\n"
            "    return base_reward, {}\n"
        )
    else:
        _passthrough = (
            "import numpy as np\n\n"
            "def compute_reward(obs, action, base_reward, car, env):\n"
            "    return base_reward, {}\n"
        )
    write_reward_fn(_passthrough, ACTIVE_REWARD_FILE)

    # register ood environment
    OOD_ENV_ID = "CarRacingOOD-v0"
    from gymnasium.envs.registration import register, registry
    if OOD_ENV_ID in registry:
        del registry[OOD_ENV_ID]
    register(
        id = OOD_ENV_ID,
        entry_point = "car_racing_advanced_ood:CarRacingAdvanced",
        max_episode_steps = MAX_EVAL_STEPS,
    )

    # load model
    print(f"Loading model: {args.model}")
    model = PPO.load(args.model)

    # write header of log file
    model_name = os.path.basename(args.model)
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write("=== OOD Evaluation Log ===\n")
        fh.write(f"model      = {model_name}\n")
        fh.write(f"ood_env    = car_dynamics_ood.py\n")
        fh.write(f"eval_seeds = {EVAL_SEEDS}\n\n")

    # override evaluator to use the OOD env
    from eureka.reward_wrapper import LLMRewardWrapper, ACTIVE_REWARD_FILE
    import eureka.evaluator as _ev

    _orig_make = _ev._make_eval_env

    def _ood_make_eval_env(record_video: bool = False, video_prefix: str = ""):
        import gymnasium as gym
        from gymnasium.wrappers import RecordVideo
        env = gym.make(
            OOD_ENV_ID,
            render_mode = "rgb_array" if record_video else None,
            lap_complete_percent = LAP_COMPLETE_PCT,
            domain_randomize = False,
            continuous = CONTINUOUS_ACTIONS,
            obs_type = "vector",
            render_lidar = record_video,
        )
        env = LLMRewardWrapper(env, ACTIVE_REWARD_FILE, terminate_on_off_track = True)
        if record_video:
            os.makedirs(video_dir, exist_ok=True)
            env = RecordVideo(
                env,
                video_folder = video_dir,
                name_prefix = video_prefix,
                episode_trigger = lambda _: True,
                disable_logger = True,
            )
        return env

    _ev._make_eval_env = _ood_make_eval_env

    from eureka.evaluator import evaluate_candidate
    result = evaluate_candidate(
        model = model,
        candidate_id = 0,
        reward_code = "",
        record_video = True,
    )

    _ev._make_eval_env = _orig_make # restore

    # append the result to the log file
    from eureka.reflection import build_reflection
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"{'-' * 60}\n")
        fh.write(build_reflection(result))
        fh.write("\n")

    print(f"Log    -> {log_path}")
    print(f"Videos -> {video_dir}/")
    print(f"Fitness    : {result.fitness:+.4f}")
    print(f"Completion : {result.mean_completion*100:.1f}%")


if __name__ == "__main__":
    main()
