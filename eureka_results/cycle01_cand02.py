# cycle=1  candidate=2  fitness=-0.4248

import numpy as np

def compute_reward(
    obs:          np.ndarray,    # 28-float vector
    action,                      # discrete action (int)
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance
    env,                         # CarRacingAdvanced instance
) -> tuple[float, dict]:
    total_reward = base_reward
    components = {"base_reward": base_reward}

    # 1. Forward Speed Reward
    # obs[16] is forward speed / TELEMETRY_V_REF. It can be negative if driving backward.
    # Reward for positive forward speed, encouraging faster laps.
    forward_speed_norm = obs[16]
    speed_reward = 0.5 * max(0.0, forward_speed_norm) # Max approx 0.5 if speed is TELEMETRY_V_REF (80 world units/s)
    total_reward += speed_reward
    components["speed_reward"] = float(speed_reward)

    # 2. Tyre Contamination Penalty (proxy for off-track driving)
    # obs[24-27] are tyre contamination FL, FR, RL, RR [0 = clean, 1 = dirty].
    # Penalize higher contamination, which directly corresponds to off-track time.
    mean_contamination = np.mean(obs[24:28])
    contamination_penalty = -5.0 * mean_contamination # Linear penalty. Max -5.0 if fully contaminated.
    total_reward += contamination_penalty
    components["contamination_penalty"] = float(contamination_penalty)

    # 3. Yaw Rate Penalty (for driving smoothly and avoiding skids/spins)
    # obs[18] is yaw rate / TELEMETRY_YAW_REF. Positive for CCW turn.
    # Penalize high absolute yaw rate, which indicates aggressive or unstable turns.
    abs_yaw_rate_norm = abs(obs[18])
    yaw_rate_penalty = -0.5 * abs_yaw_rate_norm # Max approx -1.0 if yaw rate is 2x TELEMETRY_YAW_REF (4 rad/s)
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = float(yaw_rate_penalty)

    # 4. Lateral Speed Penalty (for avoiding skidding)
    # obs[17] is lateral speed / TELEMETRY_V_REF. Positive for sliding right.
    # Penalize high absolute lateral speed, which indicates skidding.
    abs_lateral_speed_norm = abs(obs[17])
    lateral_speed_penalty = -1.0 * abs_lateral_speed_norm # Max approx -2.0 if lateral speed is 2x TELEMETRY_V_REF
    total_reward += lateral_speed_penalty
    components["lateral_speed_penalty"] = float(lateral_speed_penalty)

    # 5. Steering Angle Penalty (for encouraging straighter driving on straights)
    # obs[19] is steering angle / 0.4. Normalized to [-1, 1] at joint limits.
    # A small penalty for large steering angles to encourage minimal steering input,
    # reducing oscillations and improving efficiency on straights.
    abs_steering_norm = abs(obs[19])
    steering_penalty = -0.1 * abs_steering_norm # Max -0.1 if steering at full lock.
    total_reward += steering_penalty
    components["steering_penalty"] = float(steering_penalty)

    # 6. Braking Action Penalty (discourage unnecessary braking)
    # Penalize the 'brake' action if the car is moving at a reasonable speed,
    # to discourage abrupt stops or braking when it's not strictly necessary.
    brake_action_penalty = 0.0
    if action == 4: # If the agent chooses the 'brake' action
        # Get actual forward speed to check if braking is reasonable.
        # Use the unnormalized speed for this logic to compare against a threshold.
        current_forward_speed = forward_speed_norm * car_racing_advanced.TELEMETRY_V_REF
        if current_forward_speed > 5.0: # If car is not nearly stopped (e.g., still driving fast)
            brake_action_penalty = -0.5 # A moderate penalty for braking while moving fast.
    total_reward += brake_action_penalty
    components["brake_action_penalty"] = float(brake_action_penalty)

    return float(total_reward), components