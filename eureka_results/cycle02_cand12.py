# cycle=2  candidate=12  fitness=-0.1593

import numpy as np
import math

def compute_reward(obs: np.ndarray, action, base_reward: float, car, env) -> tuple[float, dict]:
    total_reward = base_reward
    components = {}

    # --- Reward Components based on Evaluation Metrics and observed performance ---

    # 1. Speed Reward: Encourage high forward speed for faster lap times.
    # Previous candidate's average forward speed was 27.5 m/s, with a speed reward around +0.17.
    # We want to increase this to push for faster laps.
    forward_vector = np.array(car.hull.GetWorldVector((0, 1))) # Car's local y-axis in world coordinates
    linear_velocity = np.array(car.hull.linearVelocity)
    v_fwd = np.dot(linear_velocity, forward_vector) # Forward speed in m/s

    # Reward for positive forward speed. A slightly higher coefficient than implied by the previous candidate.
    # This should be the main positive driver for lap time reduction.
    C_SPEED = 0.009 # (0.009 * 27.5 m/s = ~0.2475, a noticeable increase over +0.17)
    speed_reward = C_SPEED * v_fwd
    components["speed_reward"] = float(speed_reward)
    total_reward += speed_reward

    # 2. Contamination Penalty: Discourage driving on mud/grass to stay on track.
    # The evaluation metric "off_track_frac" is a strong penalty. Contamination is an earlier signal for this.
    # Previous candidate had 0.0% off-track, but with increased speed, this might change.
    # Each wheel's contamination is [0, 1]. Max sum for 4 wheels is 4.
    sum_contamination = sum(w.contamination for w in car.wheels)
    C_CONTAM = 0.07 # A moderate penalty for dirty tires
    contamination_penalty = -C_CONTAM * sum_contamination
    components["contamination_penalty"] = float(contamination_penalty)
    total_reward += contamination_penalty

    # 3. All-4-Wheels Off-Track Penalty: A strong immediate deterrent for fully leaving the road.
    # This directly targets the "off_track_frac" in the fitness formula.
    all_wheels_off_track = all(len(w.tiles) == 0 for w in car.wheels)
    off_track_penalty = 0.0
    if all_wheels_off_track:
        C_OFF_TRACK = 0.7 # A significant, immediate penalty to prevent prolonged off-track excursions
        off_track_penalty = -C_OFF_TRACK
    components["off_track_penalty"] = float(off_track_penalty)
    total_reward += off_track_penalty

    # 4. Lateral Slide Penalty: Discourage excessive sideways sliding to improve efficiency and control.
    # Sliding reduces effective grip for acceleration/braking and can lead to loss of control.
    # Previous candidate had a small lateral slide penalty. Let's make it slightly more impactful.
    side_vector = np.array(car.hull.GetWorldVector((1, 0))) # Car's local x-axis in world coordinates
    v_lat = np.dot(linear_velocity, side_vector) # Lateral speed in m/s

    C_LAT_SLIDE = 0.003 # (0.003 * 5 m/s slide = -0.015 penalty)
    lateral_slide_penalty = -C_LAT_SLIDE * abs(v_lat)
    components["lateral_slide_penalty"] = float(lateral_slide_penalty)
    total_reward += lateral_slide_penalty

    # 5. Yaw Rate Penalty: Encourage smoother driving and less aggressive turning.
    # This directly targets the "yaw_rate_norm" in the fitness formula.
    # Previous candidate had good yaw rate performance, so maintain a similar penalty strength.
    yaw_rate = car.hull.angularVelocity # Angular velocity in rad/s

    # Previous: -0.0440 for avg |yaw rate| 0.352 rad/s, implying C_YAW_RATE ~0.125.
    # Keeping it at 0.1 or slightly higher is good for smoothness.
    C_YAW_RATE = 0.12
    yaw_rate_penalty = -C_YAW_RATE * abs(yaw_rate)
    components["yaw_rate_penalty"] = float(yaw_rate_penalty)
    total_reward += yaw_rate_penalty

    # Ensure total_reward and all component values are plain Python floats
    return float(total_reward), components