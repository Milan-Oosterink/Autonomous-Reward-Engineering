# cycle=3  candidate=18  fitness=-0.4201

import numpy as np
import math
# car_dynamics_advanced and car_racing_advanced are already imported globally.

def compute_reward(obs: np.ndarray, action, base_reward: float, car, env) -> tuple[float, dict]:
    total_reward = base_reward
    components = {"base_reward": base_reward}

    # Extract relevant telemetry from observation for convenience
    # Speed components
    v_fwd = obs[16] * car_racing_advanced.TELEMETRY_V_REF # Forward speed in world units/s
    v_lat = obs[17] * car_racing_advanced.TELEMETRY_V_REF # Lateral speed in world units/s
    yaw_rate_norm = abs(obs[18]) # Normalized absolute yaw rate
    steering_angle_norm = abs(obs[19]) # Normalized absolute steering angle

    # --- Reward for forward speed ---
    # Encourage moving forward. Clip to 0 to avoid rewarding backward motion.
    # The previous elite candidate had a mean forward speed of 41.3 m/s (obs[16] ~0.516).
    # Increasing this weight significantly to incentivize faster laps.
    W_SPEED = 2.0
    forward_speed_reward = W_SPEED * np.clip(obs[16], 0.0, 1.0)
    total_reward += float(forward_speed_reward)
    components["forward_speed_reward"] = float(forward_speed_reward)

    # --- Penalty for tyre contamination (off-track driving) ---
    # Sum of contamination for all four wheels. Contamination increases off-track and decreases on-track.
    # This implicitly penalizes being off-track for extended periods.
    contamination_sum = sum(w.contamination for w in car.wheels)
    W_CONTAMINATION = -0.01
    contamination_penalty = W_CONTAMINATION * contamination_sum
    total_reward += float(contamination_penalty)
    components["contamination_penalty"] = float(contamination_penalty)

    # --- Penalty for all 4 wheels off-track ---
    # This directly targets the 'off_track_frac' evaluation metric.
    # A significant penalty encourages immediate recovery to the track.
    all_wheels_off_track = all(len(w.tiles) == 0 for w in car.wheels)
    W_ALL_OFF_TRACK = -0.5 # Strong penalty
    all_off_track_penalty = W_ALL_OFF_TRACK if all_wheels_off_track else 0.0
    total_reward += float(all_off_track_penalty)
    components["all_wheels_off_track_penalty"] = float(all_off_track_penalty)

    # --- Penalty for lateral sliding ---
    # Discourage excessive lateral movement, which indicates loss of grip and control,
    # and directly hurts speed. Increased from previous to promote stability.
    W_LAT_SLIDE = -0.1
    lateral_slide_penalty = W_LAT_SLIDE * abs(obs[17]) # obs[17] is normalized lateral speed
    total_reward += float(lateral_slide_penalty)
    components["lateral_slide_penalty"] = float(lateral_slide_penalty)

    # --- Penalty for high yaw rate (angular velocity) ---
    # Encourage smoother driving and discourage sharp, uncontrolled turns.
    # Increased from previous to promote a more controlled racing line.
    W_YAW_RATE = -0.15
    yaw_rate_penalty = W_YAW_RATE * yaw_rate_norm
    total_reward += float(yaw_rate_penalty)
    components["yaw_rate_penalty"] = float(yaw_rate_penalty)

    # --- Penalty for large steering angles ---
    # Discourage holding extreme steering inputs, promoting more efficient and subtle steering.
    # Increased from previous to encourage fine control.
    W_STEER_ANGLE = -0.05
    steering_angle_penalty = W_STEER_ANGLE * steering_angle_norm
    total_reward += float(steering_angle_penalty)
    components["steering_angle_penalty"] = float(steering_angle_penalty)
    
    return total_reward, components