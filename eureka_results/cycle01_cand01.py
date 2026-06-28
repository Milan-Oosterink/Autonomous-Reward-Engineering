# cycle=1  candidate=1  fitness=-0.4904

import numpy as np

def compute_reward(
    obs:          np.ndarray,    # 28-float vector (see above)
    action,                      # see ACTION SPACE above
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance; see car_dynamics_advanced.py
    env,                         # CarRacingAdvanced instance; see car_racing_advanced.py
) -> tuple[float, dict]:
    """
    Computes a reward for the autonomous vehicle agent, balancing track completion,
    speed, off-track avoidance, and driving smoothness.

    The reward function aims to shape the agent's behavior to perform well on the
    final fitness metric, which prioritizes:
    1. Track completion
    2. Minimizing lap time
    3. Avoiding all-4-wheels-off-road
    4. Driving smoothly (low yaw rate)
    """
    total_reward = base_reward
    components = {"base_reward": float(base_reward)}

    # Extract relevant values from observation and car/env objects
    # Normalized values from observation vector
    v_fwd_norm = obs[16]
    v_lat_norm = obs[17]
    yaw_rate_norm = obs[18]
    wheel_contaminations = obs[24:28] # FL, FR, RL, RR

    # Convert normalized values to raw physical values using environment references
    # This provides a more intuitive scale for reward coefficients.
    v_fwd = v_fwd_norm * car_racing_advanced.TELEMETRY_V_REF
    v_lat = v_lat_norm * car_racing_advanced.TELEMETRY_V_REF
    yaw_rate = yaw_rate_norm * car_racing_advanced.TELEMETRY_YAW_REF

    # --- 1. Speed Reward/Penalty ---
    # Reward for moving forward, penalize reversing or standing still.
    # Higher coefficient for penalty to strongly discourage backward movement.
    reward_speed = 0.0
    if v_fwd > 0:
        # A small reward for positive forward speed (e.g., 0.05 per m/s)
        reward_speed = 0.05 * v_fwd
    else:
        # A more significant penalty for backward speed or very low speed (e.g., 0.5 per m/s)
        reward_speed = 0.5 * v_fwd 
    
    total_reward += reward_speed
    components["reward_speed"] = float(reward_speed)

    # --- 2. Off-track Penalties ---
    # a. Strong penalty for all 4 wheels being off the track.
    # This directly addresses the 'off_track_frac' in the evaluation fitness.
    is_all_wheels_off_track = all(len(w.tiles) == 0 for w in car.wheels)
    penalty_off_track_all = 0.0
    if is_all_wheels_off_track:
        penalty_off_track_all = -0.5 # A significant penalty per step
    
    total_reward += penalty_off_track_all
    components["penalty_off_track_all"] = float(penalty_off_track_all)

    # b. Gradual penalty based on tire contamination.
    # Contamination increases when off-track and decreases when on-track,
    # acting as a cumulative penalty for spending time off the road.
    avg_contamination = float(np.mean(wheel_contaminations))
    penalty_contamination = -0.1 * avg_contamination # Max -0.1 per step if fully contaminated
    
    total_reward += penalty_contamination
    components["penalty_contamination"] = float(penalty_contamination)

    # --- 3. Smoothness Penalties ---
    # These penalties aim to encourage stable and controlled driving,
    # directly addressing 'yaw_rate_norm' in the evaluation fitness.

    # a. Lateral speed penalty (discourage sliding sideways).
    penalty_lat_speed = -0.01 * abs(v_lat) # Penalize 0.01 per m/s absolute lateral speed
    
    total_reward += penalty_lat_speed
    components["penalty_lat_speed"] = float(penalty_lat_speed)

    # b. Yaw rate penalty (discourage sharp turns or spinning).
    penalty_yaw_rate = -0.05 * abs(yaw_rate) # Penalize 0.05 per rad/s absolute yaw rate
    
    total_reward += penalty_yaw_rate
    components["penalty_yaw_rate"] = float(penalty_yaw_rate)

    return float(total_reward), components