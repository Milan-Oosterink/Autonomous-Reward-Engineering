# cycle=5  candidate=36  fitness=0.3621

import numpy as np
import math

def compute_reward(
    obs:          np.ndarray,    # 28-float vector (see above)
    action,                      # see ACTION SPACE above
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance; see car_dynamics_advanced.py
    env,                         # CarRacingAdvanced instance; see car_racing_advanced.py
) -> tuple[float, dict]:
    total_reward = base_reward
    components = {"base_reward": base_reward}

    # Extract relevant info from obs vector
    forward_speed_norm = obs[16] # Normalized by car_racing_advanced.TELEMETRY_V_REF (80.0)
    lateral_speed_norm = obs[17] # Normalized by car_racing_advanced.TELEMETRY_V_REF (80.0)
    yaw_rate_norm      = obs[18] # Normalized by car_racing_advanced.TELEMETRY_YAW_REF (4.0)
    steer_norm         = obs[19] # Normalized by 0.4 (joint limits)
    
    # Calculate average wheel contamination from obs vector
    # obs[24-27] are contamination for FL, FR, RL, RR
    avg_contamination = np.mean(obs[24:28])

    # --- Reward Components ---

    # 1. Forward Speed Reward
    # Significantly reward moving forward quickly. Using a linear scale,
    # but with a higher coefficient to strongly encourage speed.
    # Clip to 0 to only reward positive forward speed.
    forward_speed_reward = max(0.0, forward_speed_norm) * 1.0
    
    # 2. Lateral Slide Penalty
    # Penalize excessive sideways sliding, which wastes energy and reduces control.
    lateral_slide_penalty = -abs(lateral_speed_norm) * 0.3

    # 3. Yaw Rate Penalty
    # Penalize very high yaw rates (sharp, uncontrolled turns or spins),
    # but keep the penalty moderate to allow for aggressive cornering.
    yaw_rate_penalty = -abs(yaw_rate_norm) * 0.3

    # 4. Off-track Penalty
    # Strong penalty if all four wheels are off the track. This is crucial as
    # the environment does not terminate for this during training.
    all_wheels_off_track = True
    for w in car.wheels:
        if len(w.tiles) > 0: # If any wheel is touching a track tile, it's not fully off-track
            all_wheels_off_track = False
            break
    off_track_penalty = -1.0 if all_wheels_off_track else 0.0

    # 5. Contamination Penalty
    # Penalize high tyre contamination, indirectly encouraging staying on track.
    # Increased slightly from the previous generation to make it more noticeable.
    contamination_penalty = -avg_contamination * 0.01

    # 6. Stable Driving Reward
    # Reward for smooth, controlled driving, characterized by low steering input,
    # minimal lateral sliding, and controlled yaw rate.
    # Increased the coefficient to put more emphasis on stability and control.
    stable_driving_reward = max(
        0.0, 1.0 - abs(steer_norm) - abs(lateral_speed_norm) - abs(yaw_rate_norm)
    ) * 0.15

    # --- Aggregate Rewards ---
    total_reward += forward_speed_reward
    total_reward += lateral_slide_penalty
    total_reward += yaw_rate_penalty
    total_reward += off_track_penalty
    total_reward += contamination_penalty
    total_reward += stable_driving_reward

    # Ensure all component values are plain Python floats
    components["forward_speed_reward"]  = float(forward_speed_reward)
    components["lateral_slide_penalty"] = float(lateral_slide_penalty)
    components["yaw_rate_penalty"]      = float(yaw_rate_penalty)
    components["off_track_penalty"]     = float(off_track_penalty)
    components["contamination_penalty"] = float(contamination_penalty)
    components["stable_driving_reward"] = float(stable_driving_reward)

    return float(total_reward), components