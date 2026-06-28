# cycle=1  candidate=5  fitness=-0.4293

import numpy as np
import math
# car_dynamics_advanced and car_racing_advanced are implicitly imported

def compute_reward(
    obs:          np.ndarray,    # 28-float vector
    action:       int,           # discrete action (0-4)
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance
    env,                         # CarRacingAdvanced instance
) -> tuple[float, dict]:
    total_reward = base_reward
    components = {"base_reward": base_reward}

    # Extract normalized observation components for clarity and consistency
    forward_speed_norm = obs[16]  # forward speed / TELEMETRY_V_REF
    lateral_speed_norm = obs[17]  # lateral speed / TELEMETRY_V_REF
    yaw_rate_norm      = obs[18]  # yaw rate / TELEMETRY_YAW_REF
    contamination_fl   = obs[24]  # front-left wheel contamination [0, 1]
    contamination_fr   = obs[25]  # front-right wheel contamination [0, 1]
    contamination_rl   = obs[26]  # rear-left wheel contamination [0, 1]
    contamination_rr   = obs[27]  # rear-right wheel contamination [0, 1]

    # 1. Speed Reward: Encourage forward movement and higher speeds
    speed_reward = 0.0
    if forward_speed_norm > 0:
        # Quadratic reward for positive forward speed to encourage faster driving
        speed_reward = 2.5 * forward_speed_norm**2
    else:
        # Small penalty for moving backward or standing still
        speed_reward = -0.5 * abs(forward_speed_norm) # Penalize backward movement

    total_reward += speed_reward
    components["speed_reward"] = speed_reward

    # 2. Off-Track Penalty: Discourage driving off the road
    off_track_penalty = 0.0
    num_wheels_off_track = 0
    for w in car.wheels:
        if len(w.tiles) == 0: # A wheel is off-track if it's not touching any road tile
            num_wheels_off_track += 1
    
    if num_wheels_off_track > 0:
        # Linear penalty per wheel off-track
        off_track_penalty = -0.75 * num_wheels_off_track
        if num_wheels_off_track == 4:
            # Stronger additional penalty if all four wheels are off-track,
            # as this situation can lead to early episode termination.
            off_track_penalty -= 7.5
    
    # Contamination Penalty: Gradual penalty for accumulation of dirt on tyres,
    # which reduces grip and indicates driving off-track or excessive skidding.
    total_contamination = contamination_fl + contamination_fr + contamination_rl + contamination_rr
    contamination_penalty = -1.0 * total_contamination
    
    total_reward += off_track_penalty
    total_reward += contamination_penalty
    components["off_track_penalty"] = off_track_penalty
    components["contamination_penalty"] = contamination_penalty

    # 3. Smoothness Penalties: Discourage unstable and inefficient driving
    # Yaw Rate Penalty: Penalize high absolute yaw rate, which indicates sharp turns, spins, or instability.
    abs_yaw_rate_norm = abs(yaw_rate_norm)
    yaw_rate_penalty = -1.2 * abs_yaw_rate_norm**2 # Quadratic penalty for higher yaw rates
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = yaw_rate_penalty

    # Lateral Speed Penalty: Penalize high absolute lateral speed, which indicates skidding.
    abs_lateral_speed_norm = abs(lateral_speed_norm)
    lateral_speed_penalty = -1.8 * abs_lateral_speed_norm**2 # Quadratic penalty for higher lateral speeds
    total_reward += lateral_speed_penalty
    components["lateral_speed_penalty"] = lateral_speed_penalty

    # 4. Action Penalty: Discourage unnecessary braking
    brake_action_penalty = 0.0
    # Discrete action 4 corresponds to braking.
    if action == 4:
        # Only penalize braking if the car has significant forward velocity.
        # This allows the agent to brake to a stop from high speeds without excessive penalty,
        # but discourages braking while already slow or for no good reason.
        # Use raw velocity for a more direct check.
        if car.hull.linearVelocity.length > 0.5: # Threshold for 'moving' (0.5 world units/s)
            brake_action_penalty = -0.25 # Small penalty for applying brake while moving
    total_reward += brake_action_penalty
    components["brake_action_penalty"] = brake_action_penalty

    # Ensure all component values in the dictionary are plain Python floats
    for key in components:
        components[key] = float(components[key])

    return float(total_reward), components