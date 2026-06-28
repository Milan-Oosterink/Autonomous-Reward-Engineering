# cycle=4  candidate=32  fitness=-0.4233

import numpy as np
import math

def compute_reward(obs: np.ndarray, action, base_reward: float, car, env) -> tuple[float, dict]:
    total_reward = base_reward
    components = {}

    # Extract relevant raw data from car object for physics-based rewards
    hull = car.hull
    current_vel = hull.linearVelocity
    current_yaw_rate = hull.angularVelocity  # positive = CCW/left turn

    # Project linear velocity onto car's forward/side axes
    # (0, 1) is car's local forward, (1, 0) is local right
    forward_vector = np.array(hull.GetWorldVector((0, 1)))
    side_vector = np.array(hull.GetWorldVector((1, 0)))

    v_fwd = float(np.dot(current_vel, forward_vector))
    v_lat = float(np.dot(current_vel, side_vector))

    # Steering angle (front-left wheel is sufficient as both steer together)
    steering_angle = car.wheels[0].joint.angle  # in radians, -0.4 to +0.4

    # Wheel contamination levels
    contaminations = [w.contamination for w in car.wheels]

    # --- 1. Forward Speed Reward (primary driver for faster laps) ---
    # The previous agent was slow. Significantly increase the reward for positive forward speed,
    # using a squared term to strongly encourage higher speeds.
    # Normalise by TELEMETRY_V_REF (80.0) before squaring for consistent scaling.
    speed_norm = max(0.0, v_fwd) / car_racing_advanced.TELEMETRY_V_REF
    forward_speed_reward = 3.0 * (speed_norm**2)
    total_reward += forward_speed_reward
    components["forward_speed_reward"] = float(forward_speed_reward)

    # --- 2. Off-track Penalties (discourages leaving the road) ---
    # Contamination penalty:
    # Penalize based on the sum of contamination across all wheels.
    # This accumulates over time off-track and decreases on-track.
    contamination_penalty = -0.1 * sum(contaminations)
    total_reward += contamination_penalty
    components["contamination_penalty"] = float(contamination_penalty)

    # All-4-wheels-off-road penalty:
    # Apply a strong immediate penalty if ALL wheels are off the track.
    # This directly targets the `off_track_frac` fitness metric.
    any_wheel_on_track = any(len(w.tiles) > 0 for w in car.wheels)
    if not any_wheel_on_track:
        off_track_penalty = -2.0  # Significant immediate penalty
        total_reward += off_track_penalty
        components["all_wheels_off_track_penalty"] = float(off_track_penalty)
    else:
        components["all_wheels_off_track_penalty"] = 0.0

    # --- 3. Smoothness Penalties (encourages stable and controlled driving) ---
    # Lateral slide penalty:
    # Penalize large lateral speeds, which indicates skidding or drifting.
    # Normalise by TELEMETRY_V_REF (80.0).
    lateral_slide_penalty = -0.5 * (abs(v_lat) / car_racing_advanced.TELEMETRY_V_REF)
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = float(lateral_slide_penalty)

    # Yaw rate penalty:
    # Penalize high angular velocity (yaw rate), which indicates sharp turns or spins.
    # Normalise by TELEMETRY_YAW_REF (4.0).
    yaw_rate_penalty = -0.15 * (abs(current_yaw_rate) / car_racing_advanced.TELEMETRY_YAW_REF)
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = float(yaw_rate_penalty)

    # Steering angle penalty:
    # Penalize holding the steering wheel far from the center, encouraging straighter driving
    # when not actively turning, and smoother steering overall.
    # Normalise by the max steering angle (0.4 radians).
    steering_angle_penalty = -0.08 * (abs(steering_angle) / 0.4)
    total_reward += steering_angle_penalty
    components["steering_angle_penalty"] = float(steering_angle_penalty)

    return total_reward, components