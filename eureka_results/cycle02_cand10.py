# cycle=2  candidate=10  fitness=-0.4904

import numpy as np
import math

def compute_reward(
    obs:          np.ndarray,    # 28-float vector (see above)
    action,                      # see ACTION SPACE above
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance; see car_dynamics_advanced.py
    env,                         # CarRacingAdvanced instance; see car_racing_advanced.py
) -> tuple[float, dict]:
    # Initialize total reward with the base reward (which includes time penalty and tile visits)
    total_reward = base_reward
    components = {}

    # Extract telemetry from the observation vector
    v_fwd    = obs[16] * car_racing_advanced.TELEMETRY_V_REF   # Forward speed in m/s
    v_lat    = obs[17] * car_racing_advanced.TELEMETRY_V_REF   # Lateral speed in m/s
    yaw_rate = obs[18] * car_racing_advanced.TELEMETRY_YAW_REF # Yaw rate in rad/s

    # 1. Forward Speed Reward
    # Strongly reward moving forward to improve lap times.
    # Use max(0.0, v_fwd) to ensure no reward for moving in reverse.
    speed_reward_coeff = 0.3
    speed_reward = float(speed_reward_coeff * max(0.0, v_fwd))
    total_reward += speed_reward
    components["speed_reward"] = speed_reward

    # 2. Lateral Slip Penalty
    # Penalize side-slipping (drifting) to encourage stable and efficient driving lines.
    lateral_slide_penalty_coeff = -0.015
    lateral_slide_penalty = float(lateral_slide_penalty_coeff * abs(v_lat))
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = lateral_slide_penalty

    # 3. Yaw Rate Penalty
    # Penalize high angular velocity (sharp turns or spinning) to promote smoother driving.
    # This directly correlates with the 'yaw_rate_norm' in the fitness function.
    yaw_rate_penalty_coeff = -0.1
    yaw_rate_penalty = float(yaw_rate_penalty_coeff * abs(yaw_rate))
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = yaw_rate_penalty

    # 4. Tyre Contamination Penalty
    # Penalize any amount of tyre contamination, which indicates wheels are off-track.
    # This serves as a continuous penalty for going off-road, promoting strict adherence to the track.
    total_contamination = sum(w.contamination for w in car.wheels)
    contamination_penalty_coeff = -0.2
    contamination_penalty = float(contamination_penalty_coeff * total_contamination)
    total_reward += contamination_penalty
    components["contamination_penalty"] = contamination_penalty
    
    # 5. Steering Angle Penalty
    # Penalize holding the steering wheel at a significant angle to encourage driving straighter.
    # This promotes efficiency and stability, especially at higher speeds.
    # The steering angle is measured from the front wheels (index 0 or 1).
    steering_angle_penalty_coeff = -0.5
    steering_angle = abs(car.wheels[0].joint.angle) # Both front wheels have the same steer angle
    steering_angle_penalty = float(steering_angle_penalty_coeff * steering_angle)
    total_reward += steering_angle_penalty
    components["steering_angle_penalty"] = steering_angle_penalty

    return total_reward, components