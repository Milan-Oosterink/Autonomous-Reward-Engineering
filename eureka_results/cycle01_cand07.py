# cycle=1  candidate=7  fitness=-0.4812

import numpy as np
import math  # math module is available without explicit import in this context

def compute_reward(
    obs:          np.ndarray,    # 28-float vector
    action:       int,           # discrete action (0-4)
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance
    env                          # CarRacingAdvanced instance
) -> tuple[float, dict]:
    """
    Computes a shaped reward for the CarRacingAdvanced environment.

    The reward function aims to encourage fast, on-track, and smooth driving
    by adding components to the environment's base reward.

    Args:
        obs (np.ndarray): The observation vector (lidar rays + telemetry).
        action (int): The discrete action taken by the agent.
        base_reward (float): The base reward provided by the environment,
                             which includes progress for visiting new tiles and a
                             time penalty.
        car: The Car object from car_dynamics_advanced.py.
        env: The CarRacingAdvanced object from car_racing_advanced.py.

    Returns:
        tuple[float, dict]: A tuple containing the total shaped reward (float)
                            and a dictionary of individual reward components.
    """
    total_reward = base_reward
    components = {"base_reward": base_reward}

    # Extract relevant information from the observation vector
    v_fwd_norm = obs[16]  # Forward speed, normalized
    v_lat_norm = obs[17]  # Lateral speed, normalized
    yaw_rate_norm = obs[18]  # Yaw rate, normalized
    steering_angle_norm = obs[19]  # Steering angle, normalized
    min_lidar_dist = np.min(obs[0:16])  # Minimum lidar distance to track edge

    # Extract contamination from observation (all 4 wheels)
    contamination_fl, contamination_fr, contamination_rl, contamination_rr = obs[24:28]

    # --- 1. Speed Reward ---
    # Reward positive forward speed to encourage faster laps.
    # Using a simple linear reward for positive forward velocity.
    speed_reward_coeff = 0.25 # Increased from 0.2 to encourage more speed
    speed_reward = speed_reward_coeff * max(0.0, float(v_fwd_norm))
    total_reward += speed_reward
    components["speed_reward"] = speed_reward

    # --- 2. Off-track / Contamination Penalty ---
    # Penalize driving off-track. The evaluation metric explicitly penalizes
    # 'all 4 wheels off-road' situations.
    # We check the number of wheels currently touching road tiles.
    on_track_wheels = sum(1 for w in car.wheels if len(w.tiles) > 0)
    off_track_wheels = 4 - on_track_wheels

    # A strong penalty for each wheel off-track. This directly addresses
    # the "avoid all-4-wheels-off-road" objective.
    off_track_penalty_per_wheel = -7.5 # Made stronger to heavily discourage going off-track
    off_track_penalty = off_track_wheels * off_track_penalty_per_wheel
    total_reward += off_track_penalty
    components["off_track_penalty"] = off_track_penalty

    # Additionally, penalize higher tyre contamination, which is a smoother
    # indicator of time spent off-track and reduces grip.
    total_contamination = float(np.sum(obs[24:28])) # Sum of [0,1] values for all 4 wheels, max 4.0
    contamination_penalty_coeff = -1.5 # Made stronger
    contamination_penalty = contamination_penalty_coeff * total_contamination
    total_reward += contamination_penalty
    components["contamination_penalty"] = contamination_penalty

    # --- 3. Lateral Speed Penalty (Skidding / Drifting) ---
    # Penalize high absolute lateral speed, indicating skidding or loss of control.
    lat_speed_penalty_coeff = -1.0 # Made stronger
    lat_speed_penalty = lat_speed_penalty_coeff * abs(float(v_lat_norm))
    total_reward += lat_speed_penalty
    components["lat_speed_penalty"] = lat_speed_penalty

    # --- 4. Yaw Rate Penalty (Smoothness) ---
    # Penalize high absolute yaw rate to encourage smoother cornering and stability.
    # This directly correlates with the `yaw_rate_norm` fitness component.
    yaw_rate_penalty_coeff = -0.5 # Made stronger, directly addressing fitness
    yaw_rate_penalty = yaw_rate_penalty_coeff * abs(float(yaw_rate_norm))
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = yaw_rate_penalty

    # --- 5. Steering Angle Penalty (Efficiency/Smoothness) ---
    # Penalize large steering angles. On straights, ideal driving involves minimal steering.
    # For discrete actions, the agent will snap to a steering value, but penalizing
    # the resulting large angle when not necessary can encourage efficiency.
    steering_penalty_coeff = -0.1 # Made stronger
    steering_penalty = steering_penalty_coeff * abs(float(steering_angle_norm))
    total_reward += steering_penalty
    components["steering_penalty"] = steering_penalty

    # --- 6. Lidar Proximity Penalty (Track Adherence) ---
    # Penalize getting too close to the track edges (min_lidar_dist close to 0).
    # This encourages staying towards the center of the track for safety margin.
    # (1.0 - min_lidar_dist) is 1 when very close, 0 when far.
    # Squared to penalize extreme closeness more severely.
    edge_penalty_coeff = -1.0 # Made stronger
    edge_penalty = edge_penalty_coeff * (1.0 - float(min_lidar_dist))**2
    total_reward += edge_penalty
    components["edge_penalty"] = edge_penalty

    # Ensure all components are plain Python floats for logging
    for key in components:
        if isinstance(components[key], (np.ndarray, np.float32, np.float64)):
            components[key] = float(components[key])

    return float(total_reward), components