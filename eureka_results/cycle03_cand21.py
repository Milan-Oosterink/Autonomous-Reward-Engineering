# cycle=3  candidate=21  fitness=-0.1451

import numpy as np

# These modules are globally available, no need to import them here.
# import car_dynamics_advanced
# import car_racing_advanced

def compute_reward(
    obs:          np.ndarray,    # 28-float vector (see above)
    action:       int,           # see ACTION SPACE above
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance; see car_dynamics_advanced.py
    env,                         # CarRacingAdvanced instance; see car_racing_advanced.py
) -> tuple[float, dict]:
    total_reward = base_reward
    components = {}

    # Extract relevant values from the observation vector using the environment's reference values
    v_fwd = obs[16] * car_racing_advanced.TELEMETRY_V_REF # Forward speed (positive = moving forward)
    v_lat = obs[17] * car_racing_advanced.TELEMETRY_V_REF # Lateral speed (positive = sliding right)
    yaw_rate = obs[18] * car_racing_advanced.TELEMETRY_YAW_REF # Yaw rate (positive = turning left/CCW)
    steering_angle_norm = obs[19] # Steering angle, normalized to [-1, 1] relative to joint limits
    total_contamination = np.sum(obs[24:28]) # Sum of contamination for all four wheels [0, 4]

    # 1. Reward for forward speed
    # Significantly increase the reward for forward speed to encourage faster laps.
    # Only reward positive forward motion.
    forward_speed_reward = max(0.0, v_fwd) * 0.01
    total_reward += forward_speed_reward
    components["forward_speed_reward"] = forward_speed_reward

    # 2. Penalty for off-track / tyre contamination
    # Increase the penalty to more strongly discourage going off-road and accumulating contamination.
    contamination_penalty = -total_contamination * 0.2
    total_reward += contamination_penalty
    components["contamination_penalty"] = contamination_penalty
    
    # 3. Small positive reward for simply having wheels on track
    # This provides continuous positive reinforcement for staying on the road,
    # complementing the tile-visit reward and contamination penalty.
    on_track_wheels = sum(1 for w in car.wheels if len(w.tiles) > 0)
    on_track_bonus = on_track_wheels * 0.008 # Max 0.032 for all 4 wheels on track
    total_reward += on_track_bonus
    components["on_track_bonus"] = on_track_bonus

    # 4. Penalty for lateral sliding
    # A moderate increase to discourage any unwanted lateral movement, promoting smoother control.
    lateral_slide_penalty = -np.abs(v_lat) * 0.0005
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = lateral_slide_penalty

    # 5. Penalty for high yaw rate
    # Increase this penalty to encourage smoother turns and less aggressive steering,
    # as the previous agent's yaw rate was already quite low.
    yaw_rate_penalty = -np.abs(yaw_rate) * 0.04
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = yaw_rate_penalty

    # 6. Penalty for sustained steering angle
    # Slightly increase this penalty to encourage the agent to straighten the wheel
    # when not actively turning, contributing to overall smoothness.
    steering_angle_penalty = -np.abs(steering_angle_norm) * 0.01
    total_reward += steering_angle_penalty
    components["steering_angle_penalty"] = steering_angle_penalty

    # Ensure all component values are plain Python floats
    for k, v in components.items():
        components[k] = float(v)

    return float(total_reward), components