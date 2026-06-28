# cycle=3  candidate=26  fitness=0.2277

import numpy as np
import math

def compute_reward(
    obs:          np.ndarray,    # 28-float vector
    action,                      # discrete action (int)
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance
    env,                         # CarRacingAdvanced instance
) -> tuple[float, dict]:
    total_reward = base_reward
    components = {}

    # Extract relevant values from observation vector and car/env objects
    # Telemetry values are normalized, so multiply by reference values to get actual units
    forward_speed = obs[16] * car_racing_advanced.TELEMETRY_V_REF
    lateral_speed = obs[17] * car_racing_advanced.TELEMETRY_V_REF
    yaw_rate = obs[18] * car_racing_advanced.TELEMETRY_YAW_REF

    # 1. Reward for forward speed
    # The previous agent was slow. Significantly increase the positive reward for moving forward
    # to encourage faster laps, which is a primary objective.
    speed_reward_coeff = 0.015  # Increased from previous implied ~0.01
    forward_speed_reward = speed_reward_coeff * forward_speed
    total_reward += forward_speed_reward
    components["forward_speed_reward"] = float(forward_speed_reward)

    # 2. Penalty for tyre contamination
    # Discourages driving on grass, which reduces grip.
    contamination_penalty_coeff = -0.05  # Increased from previous implied ~-0.02
    total_contamination = sum(w.contamination for w in car.wheels)
    contamination_penalty = contamination_penalty_coeff * total_contamination
    total_reward += contamination_penalty
    components["contamination_penalty"] = float(contamination_penalty)

    # 3. Penalty for being off-track (complementary to contamination)
    # Explicitly penalize individual wheels off-track, and heavily penalize all four wheels off-track.
    # This directly targets the `off_track_frac` grading metric.
    off_track_wheels = 0
    for w in car.wheels:
        if len(w.tiles) == 0:
            off_track_wheels += 1
    
    # Small penalty per wheel that is off-track
    off_track_per_wheel_penalty_coeff = -0.02 # Moderate penalty per wheel
    off_track_per_wheel_penalty = off_track_per_wheel_penalty_coeff * off_track_wheels
    total_reward += off_track_per_wheel_penalty
    components["off_track_per_wheel_penalty"] = float(off_track_per_wheel_penalty)

    # Stronger penalty if all 4 wheels are off-track, as this is a critical failure mode
    all_wheels_off_road_penalty = 0.0
    if off_track_wheels == 4:
        all_wheels_off_road_penalty = -0.75 # Significant penalty to strongly discourage this state
    total_reward += all_wheels_off_road_penalty
    components["all_wheels_off_road_penalty"] = float(all_wheels_off_road_penalty)

    # 4. Penalty for excessive lateral sliding
    # Encourages driving with less slip, contributing to smoother and more efficient turns.
    lateral_slide_penalty_coeff = -0.003  # Increased from previous very small value
    lateral_slide_penalty = lateral_slide_penalty_coeff * abs(lateral_speed)
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = float(lateral_slide_penalty)

    # 5. Penalty for high yaw rate
    # Encourages smooth driving and less jerky turns, directly targeting the `yaw_rate_norm` metric.
    yaw_rate_penalty_coeff = -0.04  # Increased from previous implied ~-0.025
    yaw_rate_penalty = yaw_rate_penalty_coeff * abs(yaw_rate)
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = float(yaw_rate_penalty)

    # Steering angle penalty is removed. For a discrete action space, the agent must make hard steering choices
    # to turn. Penalizing the steering angle itself might discourage necessary turning.
    # The yaw rate and lateral slide penalties should be sufficient to encourage smooth turning behavior.

    # Ensure all components are plain Python floats
    for key in components:
        components[key] = float(components[key])

    return float(total_reward), components