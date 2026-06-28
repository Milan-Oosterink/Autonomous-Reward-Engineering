# cycle=2  candidate=13  fitness=-0.1359

import numpy as np
import car_dynamics_advanced
import car_racing_advanced # Available as global names as per instructions

def compute_reward(
    obs: np.ndarray,
    action,
    base_reward: float,
    car,
    env,
) -> tuple[float, dict]:
    total_reward = base_reward
    components = {"base_reward": base_reward}

    # Extract relevant telemetry from observation vector
    v_fwd = obs[16] * car_racing_advanced.TELEMETRY_V_REF # Forward speed (m/s)
    v_lat = obs[17] * car_racing_advanced.TELEMETRY_V_REF # Lateral speed (m/s)
    yaw_rate = obs[18] * car_racing_advanced.TELEMETRY_YAW_REF # Yaw rate (rad/s)
    
    # Wheel contaminations [0 = clean, 1 = dirty]
    contamination_fl = obs[24]
    contamination_fr = obs[25]
    contamination_rl = obs[26]
    contamination_rr = obs[27]

    # 1. Reward for forward speed
    # The previous agent was slow (22.0s lap time vs ~3.8s best).
    # This component provides a strong positive signal for moving forward quickly,
    # and implicitly penalizes reversing.
    speed_reward_coeff = 0.025 # Increased to strongly incentivize speed.
    speed_reward = speed_reward_coeff * v_fwd
    total_reward += speed_reward
    components["speed_reward"] = speed_reward

    # 2. Penalty for lateral sliding
    # Discourage side-to-side slipping, promoting more stable and efficient driving.
    # This was a very small penalty in the previous generation. Making it more noticeable.
    lateral_slide_penalty_coeff = 0.015 # Moderate penalty for lateral movement.
    lateral_slide_penalty = -lateral_slide_penalty_coeff * abs(v_lat)
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = lateral_slide_penalty

    # 3. Penalty for high yaw rate
    # Encourage smoother turns and less aggressive steering.
    # The previous agent was already quite smooth, but a slight increase here
    # can further reinforce controlled driving.
    yaw_rate_penalty_coeff = 0.12 # Slightly increased from previous to emphasize smoothness.
    yaw_rate_penalty = -yaw_rate_penalty_coeff * abs(yaw_rate)
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = yaw_rate_penalty

    # 4. Penalty for tyre contamination (driving off-track)
    # The evaluation metric penalizes "all 4 wheels off-road". Contamination
    # directly reflects time spent off-track and reduces grip. Penalizing contamination
    # strongly discourages leaving the road.
    # The previous agent showed 0.0% off-track fraction, but explicitly penalizing
    # contamination provides a continuous signal to stay on the clean track.
    contamination_penalty_coeff = 0.15 # Substantial penalty for dirty wheels.
    total_contamination = contamination_fl + contamination_fr + contamination_rl + contamination_rr
    contamination_penalty = -contamination_penalty_coeff * total_contamination
    total_reward += contamination_penalty
    components["contamination_penalty"] = contamination_penalty
    
    # Ensure all component values are plain Python floats for consistent logging.
    for k, v in components.items():
        components[k] = float(v)

    return float(total_reward), components