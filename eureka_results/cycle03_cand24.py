# cycle=3  candidate=24  fitness=-0.4904

import numpy as np
import math # math is available as per instructions, though not directly used in this specific function.
import car_dynamics_advanced # car_dynamics_advanced is available.
import car_racing_advanced # car_racing_advanced is available.

def compute_reward(obs: np.ndarray, action, base_reward: float, car, env) -> tuple[float, dict]:
    # Extract relevant observations from the normalized vector
    # obs[16]: forward speed / 80.0 (v_fwd_norm)
    # obs[17]: lateral speed / 80.0 (v_lat_norm)
    # obs[18]: yaw rate / 4.0 (yaw_rate_norm)
    # obs[19]: steering angle / 0.4 (steer_norm)
    # obs[24:28]: tyre contamination FL, FR, RL, RR [0 = clean, 1 = dirty]

    # Initialize total reward with the base environment reward (which includes -0.1/step)
    total_reward = base_reward
    components = {}

    # 1. Forward Speed Reward (Primary Driver for faster laps)
    # The previous agent was too slow (21.4s mean lap time). Significantly increase reward for forward speed.
    # Scale: 2.0 * max_forward_speed_norm is 2.0 * (41.3/80.0) ~ 1.0. This provides a strong incentive.
    v_fwd_norm = obs[16]
    forward_speed_reward = 2.0 * max(0.0, v_fwd_norm)
    total_reward += forward_speed_reward
    components["forward_speed_reward"] = float(forward_speed_reward)

    # 2. Contamination Penalty (Discourage off-track driving)
    # The off-track fraction was already low (2.9%), indicating previous penalty was somewhat effective.
    # Increase slightly to reinforce staying on track, especially with higher speed.
    # Sum contamination across all four wheels. Max sum is 4.0.
    contamination_sum = obs[24] + obs[25] + obs[26] + obs[27]
    contamination_penalty = -0.08 * contamination_sum # Increased from previous candidate's likely value of ~0.05
    total_reward += contamination_penalty
    components["contamination_penalty"] = float(contamination_penalty)

    # 3. Lateral Slide Penalty (Discourage skidding)
    # Skidding is inefficient, wastes energy, and slows down the car. The previous penalty was very small.
    # Make this more significant to encourage better grip and smoother cornering, which leads to faster laps.
    v_lat_norm = abs(obs[17])
    lateral_slide_penalty = -0.5 * v_lat_norm # Increased significantly from previous candidate's likely value of ~0.005
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = float(lateral_slide_penalty)

    # 4. Yaw Rate Penalty (Discourage jerky or excessive turning)
    # The previous agent's yaw rate was low, suggesting this penalty was effective.
    # Increase it further to encourage even smoother, more controlled turns, contributing to stability and speed.
    yaw_rate_norm = abs(obs[18])
    yaw_rate_penalty = -0.3 * yaw_rate_norm # Increased from previous candidate's likely value of ~0.1
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = float(yaw_rate_penalty)

    # 5. Steering Angle Penalty (Discourage unnecessary full steering lock)
    # A small penalty to encourage straighter driving on straights and efficient steering in turns.
    # Helps with overall smoothness and reduces potential for oversteer/understeer.
    steer_norm = abs(obs[19])
    steering_angle_penalty = -0.08 * steer_norm # Increased from previous candidate's likely value of ~0.006
    total_reward += steering_angle_penalty
    components["steering_angle_penalty"] = float(steering_angle_penalty)

    # Ensure the total reward is a standard Python float
    return float(total_reward), components