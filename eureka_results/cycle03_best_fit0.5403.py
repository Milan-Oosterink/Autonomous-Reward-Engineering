# cycle=3  fitness=0.5403
# completion=88.2%  lap=21.416s

import numpy as np
import math
from car_dynamics_advanced import Car
from car_racing_advanced import CarRacingAdvanced

def compute_reward(
    obs:          np.ndarray,    # 28-float vector
    action,                      # discrete action (int)
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car:          Car,           # Car instance
    env:          CarRacingAdvanced, # CarRacingAdvanced instance
) -> tuple[float, dict]:
    total_reward = base_reward
    components = {"base_reward": base_reward}

    # Extract relevant observations (already normalized as per problem description)
    v_fwd_norm = obs[16]  # Forward speed / 80.0
    v_lat_norm = obs[17]  # Lateral speed / 80.0
    yaw_rate_norm = obs[18] # Yaw rate / 4.0
    steer_angle_norm = obs[19] # Steering angle / 0.4 (+-1 at joint limits)
    contamination_fl = obs[24]
    contamination_fr = obs[25]
    contamination_rl = obs[26]
    contamination_rr = obs[27]

    # 1. Reward for positive forward speed (main driver for lap time)
    # The previous agent was slow. Increase the incentive for going fast forward.
    # Clip at 0 to only reward positive forward speed, penalize backward motion slightly.
    forward_speed_reward = 0.0
    if v_fwd_norm > 0:
        forward_speed_reward = v_fwd_norm * 0.7
    else:
        forward_speed_reward = v_fwd_norm * 0.1 # Small penalty for moving backward

    total_reward += forward_speed_reward
    components["forward_speed_reward"] = float(forward_speed_reward)

    # 2. Penalty for lateral sliding (wastes energy, leads to loss of control)
    # The previous agent had low lateral slide, but we can reinforce this for higher speeds.
    lateral_slide_penalty = -float(np.abs(v_lat_norm)) * 0.15
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = float(lateral_slide_penalty)

    # 3. Penalty for high yaw rate (indicates unstable or jerky driving)
    # The previous agent was already quite smooth. Keep the penalty to avoid regression,
    # but don't make it too strong to allow for necessary turning.
    yaw_rate_penalty = -float(np.abs(yaw_rate_norm)) * 0.1
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = float(yaw_rate_penalty)

    # 4. Penalty for large steering angles (discourages excessive steering lock)
    # Encourages straighter driving when possible, and smoother, less extreme turns.
    # Using square to penalize larger angles more severely.
    steering_angle_penalty = -float(np.abs(steer_angle_norm)**2) * 0.05
    total_reward += steering_angle_penalty
    components["steering_angle_penalty"] = float(steering_angle_penalty)

    # 5. Penalty for tyre contamination (indicates going off track)
    # The previous agent had 0% off-track. This penalty serves as a safeguard
    # to maintain that behavior, even for slight contamination.
    contamination_sum = (
        contamination_fl + contamination_fr + contamination_rl + contamination_rr
    )
    contamination_penalty = -float(contamination_sum) * 0.2
    total_reward += contamination_penalty
    components["contamination_penalty"] = float(contamination_penalty)

    return float(total_reward), components