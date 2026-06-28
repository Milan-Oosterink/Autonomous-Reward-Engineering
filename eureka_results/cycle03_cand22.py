# cycle=3  candidate=22  fitness=-0.2563

import numpy as np
import math

def compute_reward(
    obs:          np.ndarray,    # 28-float vector (see above)
    action,                      # see ACTION SPACE above
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance; see car_dynamics_advanced.py
    env,                         # CarRacingAdvanced instance; see car_racing_advanced.py
) -> tuple[float, dict]:
    total_reward_components = {}
    
    # 1. Base reward (includes -0.1 per step and tile visits, crucial for track completion)
    total_reward = float(base_reward)
    total_reward_components["base_reward"] = float(base_reward)

    # Extract relevant observation data (normalized values from obs vector)
    v_fwd          = obs[16] * car_racing_advanced.TELEMETRY_V_REF # Forward speed (m/s)
    v_lat          = obs[17] * car_racing_advanced.TELEMETRY_V_REF # Lateral speed (m/s)
    yaw_rate       = obs[18] * car_racing_advanced.TELEMETRY_YAW_REF # Yaw rate (rad/s)
    steering_angle = obs[19] * 0.4 # Steering angle (rad, actual angle scaled by max joint limit 0.4)

    # --- Reward for forward speed ---
    # Encourage the car to move forward quickly to minimize lap time.
    # Scaled to give a more significant signal than previously.
    forward_speed_reward_coeff = 0.012
    forward_speed_reward = forward_speed_reward_coeff * v_fwd
    total_reward += forward_speed_reward
    total_reward_components["forward_speed_reward"] = float(forward_speed_reward)

    # --- Penalties for off-track and contamination ---
    # Off-track driving is heavily penalized in evaluation (off_track_frac),
    # and leads to DNFs. This penalty is critical.
    all_wheels_off_track = all(len(w.tiles) == 0 for w in car.wheels)
    
    off_track_penalty_coeff = -5.0 # Strong, immediate penalty for all four wheels off-track
    off_track_penalty = off_track_penalty_coeff if all_wheels_off_track else 0.0
    total_reward += off_track_penalty
    total_reward_components["off_track_penalty"] = float(off_track_penalty)

    # Tyre contamination leads to reduced grip and control, impacting lap time and off-track risk.
    # This acts as an indirect penalty for driving on grass/dirt, distinct from direct off-track.
    avg_contamination = np.mean([w.contamination for w in car.wheels])
    contamination_penalty_coeff = -0.7 # Increased to make grip loss more costly
    contamination_penalty = contamination_penalty_coeff * avg_contamination
    total_reward += contamination_penalty
    total_reward_components["contamination_penalty"] = float(contamination_penalty)

    # --- Penalties for unstable/suboptimal driving ---
    # Lateral sliding (v_lat) indicates loss of traction and instability,
    # detrimental to lap time and track adherence.
    lateral_slide_penalty_coeff = -0.06 # Increased to heavily discourage sliding
    lateral_slide_penalty = lateral_slide_penalty_coeff * abs(v_lat)
    total_reward += lateral_slide_penalty
    total_reward_components["lateral_slide_penalty"] = float(lateral_slide_penalty)

    # High yaw rate indicates sharp, potentially unstable turns or oversteering.
    # Encourages smoother driving for better lap times and control.
    yaw_rate_penalty_coeff = -0.25 # Increased to encourage even smoother driving
    yaw_rate_penalty = yaw_rate_penalty_coeff * abs(yaw_rate)
    total_reward += yaw_rate_penalty
    total_reward_components["yaw_rate_penalty"] = float(yaw_rate_penalty)

    # Penalty for large steering angles, encouraging smaller, more precise adjustments.
    # Kept relatively low as steering is necessary, but extreme angles reduce efficiency.
    steering_angle_penalty_coeff = -0.06 # Slightly increased
    steering_angle_penalty = steering_angle_penalty_coeff * abs(steering_angle)
    total_reward += steering_angle_penalty
    total_reward_components["steering_angle_penalty"] = float(steering_angle_penalty)

    # --- Action-specific heuristics (for discrete actions) ---
    action_penalty = 0.0
    # Discourage 'do nothing' if the car is moving significantly forward,
    # as it suggests inefficient control rather than intentional coasting or stopping.
    if action == 0 and v_fwd > 2.0: # If moving at a reasonable speed but doing nothing
        action_penalty = -0.02
    # Strongly penalize applying gas while moving backwards, as it can lead to getting stuck.
    elif action == 3 and v_fwd < -0.5: # Applying gas while moving significantly backward
        action_penalty = -1.0 # Significant penalty
    
    total_reward += action_penalty
    total_reward_components["action_penalty"] = float(action_penalty)
    
    return float(total_reward), total_reward_components