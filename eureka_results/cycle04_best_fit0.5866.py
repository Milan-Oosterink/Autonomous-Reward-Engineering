# cycle=4  fitness=0.5866
# completion=95.6%  lap=26.290000000000003s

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

    # Extract raw values from car object
    hull_vel = car.hull.linearVelocity
    
    # Project hull velocity onto car's axes for forward/lateral speed
    forward_vector = np.array(car.hull.GetWorldVector((0, 1))) # Car's forward direction
    side_vector = np.array(car.hull.GetWorldVector((1, 0)))    # Car's rightward direction
    
    hull_vel_np = np.array(hull_vel)
    v_fwd = np.dot(hull_vel_np, forward_vector) # Longitudinal speed
    v_lat = np.dot(hull_vel_np, side_vector)    # Lateral speed
    
    yaw_rate = car.hull.angularVelocity
    
    # --- 1. Forward Speed Reward ---
    # Heavily reward positive forward speed to encourage faster laps.
    # Penalize negative forward speed (driving backwards).
    forward_speed_reward_coeff = 0.015 # Increased from previous to push for faster laps
    forward_speed_reward = max(0.0, v_fwd) * forward_speed_reward_coeff
    total_reward += forward_speed_reward
    components["forward_speed_reward"] = forward_speed_reward

    # Penalty for driving backwards
    reverse_penalty_coeff = 0.05 # Increased from previous to discourage reverse more strongly
    if v_fwd < 0:
        reverse_penalty = v_fwd * reverse_penalty_coeff # v_fwd is negative, so this is a penalty
        total_reward += reverse_penalty
        components["reverse_penalty"] = reverse_penalty
    
    # --- 2. Off-track and Contamination Penalties ---
    num_off_track_wheels = 0
    total_contamination = 0.0
    for w in car.wheels:
        if not w.tiles: # If the wheel is not touching any track tiles
            num_off_track_wheels += 1
        total_contamination += w.contamination
    
    # Penalty for wheels off-track. This is crucial for completion and off_track_frac.
    # A substantial penalty per wheel to quickly steer the agent back on track.
    off_track_wheels_penalty_coeff = -0.75 # Significantly increased to discourage leaving track
    off_track_penalty = num_off_track_wheels * off_track_wheels_penalty_coeff
    total_reward += off_track_penalty
    components["off_track_penalty"] = off_track_penalty

    # Contamination penalty - grip loss means slower, less controlled driving.
    # Average contamination, from 0 to 1.
    avg_contamination = total_contamination / len(car.wheels)
    contamination_penalty_coeff = -0.2 # Increased from previous -0.0228
    contamination_penalty = avg_contamination * contamination_penalty_coeff
    total_reward += contamination_penalty
    components["contamination_penalty"] = contamination_penalty

    # --- 3. Smooth Driving Penalties ---
    # Lateral slide penalty: Sliding is inefficient and reduces control.
    # Increased significantly from previous -0.0011.
    lateral_slide_penalty_coeff = 0.02 # Positive coefficient for `abs(v_lat)` to make it a penalty
    lateral_slide_penalty = -abs(v_lat) * lateral_slide_penalty_coeff
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = lateral_slide_penalty

    # Yaw rate penalty: High yaw rates indicate jerky steering or skidding.
    # Increased significantly from previous -0.0162.
    yaw_rate_penalty_coeff = 0.15 # Positive coefficient for `abs(yaw_rate)` to make it a penalty
    yaw_rate_penalty = -abs(yaw_rate) * yaw_rate_penalty_coeff
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = yaw_rate_penalty
    
    # Steering Angle Penalty: Removed. Explicit penalties for steering angle are less effective
    # with discrete actions and can inadvertently discourage necessary turning.
    # The effects of bad steering (high yaw rate, lateral slide) are now captured by other penalties.

    # --- 4. Stable Driving Reward ---
    # Reward for maintaining a high forward speed with low yaw rate, encouraging straight-line stability.
    stable_driving_threshold_v = 15.0 # Only applies if moving reasonably fast
    stable_driving_threshold_yaw = 0.15 # Only applies if relatively straight
    stable_driving_reward = 0.0
    if v_fwd > stable_driving_threshold_v and abs(yaw_rate) < stable_driving_threshold_yaw:
        stable_driving_reward_coeff = 0.005 # Reward proportional to speed when stable
        stable_driving_reward = v_fwd * stable_driving_reward_coeff
    total_reward += stable_driving_reward
    components["stable_driving_reward"] = stable_driving_reward

    return total_reward, components