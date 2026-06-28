"""
Train one agent on a human-written reward function.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import warnings
warnings.filterwarnings("ignore")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Train a single baseline agent on a human-written reward function."
    )
    p.add_argument(
        "--reward-file", required=True,
        help="Path to a .py file containing compute_reward(...)",
    )
    p.add_argument(
        "--out-dir", default="eureka_results/baseline",
        help="Output folder for log, model, and videos  (default: eureka_results/baseline)",
    )
    p.add_argument(
        "--steps", type=int, default=None,
        help="Training steps override  (default: TRAINING_STEPS from config)",
    )
    args = p.parse_args()

    if not os.path.isfile(args.reward_file):
        sys.exit(f"[ERROR] Reward file not found: {args.reward_file}")

    os.makedirs(args.out_dir, exist_ok=True)
    log_path   = os.path.join(args.out_dir, "baseline_eval_log.txt")
    model_path = os.path.join(args.out_dir, "baseline")
    video_dir  = os.path.join(args.out_dir, "videos")

    from eureka.config import (
        TRAINING_STEPS, N_ENVS, N_STEPS, MAX_EVAL_STEPS,
        PPO_LR, PPO_BATCH, PPO_EPOCHS, PPO_GAMMA, PPO_GAE, PPO_CLIP, PPO_ENT,
        PPO_SDE_SAMPLE_FREQ,
        ACTIVE_REWARD_FILE, LOG_DIR, ENV_ID, LAP_COMPLETE_PCT,
        CONTINUOUS_ACTIONS,
    )

    total_steps = args.steps or TRAINING_STEPS

    # validate reward function to prevent bugs downstream if I mess up the reward function
    from eureka.loop import validate_reward_fn, PeriodicEvalCallback
    reward_code = open(args.reward_file, encoding = "utf-8").read()
    ok, err = validate_reward_fn(reward_code)
    if not ok:
        sys.exit(f"[ERROR] Reward function validation failed: {err}")

    from eureka.reward_wrapper import write_reward_fn, LLMRewardWrapper
    write_reward_fn(reward_code, ACTIVE_REWARD_FILE)
    shutil.copy2(args.reward_file, os.path.join(args.out_dir, "reward_fn.py"))

    # override the env factory to put videos in our output directory
    import eureka.evaluator as _ev
    _orig_make = _ev._make_eval_env

    def _baseline_make_eval_env(record_video: bool = False, video_prefix: str = ""):
        import gymnasium as gym
        from gymnasium.wrappers import RecordVideo
        from gymnasium.envs.registration import register, registry
        if ENV_ID in registry:
            del registry[ENV_ID]
        register(
            id = ENV_ID,
            entry_point = "car_racing_advanced:CarRacingAdvanced",
            max_episode_steps = MAX_EVAL_STEPS,
        )
        env = gym.make(
            ENV_ID,
            render_mode="rgb_array" if record_video else None,
            lap_complete_percent = LAP_COMPLETE_PCT,
            domain_randomize = False,
            continuous = CONTINUOUS_ACTIONS,
            obs_type = "vector",
            render_lidar = record_video,
        )
        env = LLMRewardWrapper(env, ACTIVE_REWARD_FILE, terminate_on_off_track = True)
        if record_video:
            os.makedirs(video_dir, exist_ok = True)
            env = RecordVideo(
                env,
                video_folder = video_dir,
                name_prefix = video_prefix,
                episode_trigger = lambda _ : True,
                disable_logger = True,
            )
        return env

    _ev._make_eval_env = _baseline_make_eval_env

    # training
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
    from eureka.reward_wrapper import make_train_env

    print(f"Training baseline for {total_steps:,} steps across {N_ENVS} envs …")

    vec_env = make_vec_env(
        make_train_env,
        n_envs = N_ENVS,
        seed = 0,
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
        seed = 0,
        tensorboard_log = os.path.join(LOG_DIR, "baseline"),
    )

    # periodic eval
    eval_cb = PeriodicEvalCallback(
        candidate_id = 0,
        reward_code = reward_code,
        total_timesteps = total_steps,
        record_videos = True,
        log_path = log_path,
    )

    model.learn(
        total_timesteps = total_steps,
        callback = eval_cb,
        progress_bar = True,
    )
    vec_env.close()

    # restore original eval env factory
    _ev._make_eval_env = _orig_make

    # save the model
    model.save(model_path)

    final_result = eval_cb.snapshots[-1][1] if eval_cb.snapshots else None

    if final_result is not None:
        fit_path = os.path.join(
            args.out_dir, f"baseline_fit{final_result.fitness:+.4f}"
        )
        shutil.copy2(model_path + ".zip", fit_path + ".zip")
        fitness_str = f"{final_result.fitness:+.4f}"
        completion_str = f"{final_result.mean_completion*100:.1f}%"
        lap_str = (f"{final_result.mean_lap_time_s:.1f}s" if final_result.mean_lap_time_s else "DNF")
    else:
        fit_path = model_path
        fitness_str = "n/a"
        completion_str = "n/a"
        lap_str = "n/a"

    print(f"\nLog        -> {log_path}")
    print(f"Model      -> {fit_path}.zip")
    print(f"Videos     -> {video_dir}/")
    print(f"Fitness    : {fitness_str}")
    print(f"Completion : {completion_str}")
    print(f"Lap time   : {lap_str}")


if __name__ == "__main__":
    main()
