# cycle=4  candidate=29  fitness=-0.4904

import numpy as np
import math

def compute_reward(obs: np.ndarray, action: int, base_reward: float, car, env) -> tuple[float, dict]:
    total_reward = 0.0
    components = {}

    # 1. Base reward: progress along the track
    # This includes the default -0.1/step time penalty and +1000/N for new tiles.
    total_reward += base_reward
    components["tile_progress_reward"] = base_reward

    # Extract relevant telemetry from the observation vector (already normalized)
    v_fwd_norm = obs[16]  # forward speed / TELEMETRY_V_REF
    v_lat_norm = obs[17]  # lateral speed / TELEMETRY_V_REF
    yaw_rate_norm = obs[18]  # yaw rate / TELEMETRY_YAW_REF
    steering_angle_norm = obs[19]  # steering angle / 0.4 (max angle)
    contaminations = obs[24:28]  # tyre contamination FL, FR, RL, RR [0 = clean, 1 = dirty]

    # Denormalize actual physical values
    v_fwd = v_fwd_norm * car_racing_advanced.TELEMETRY_V_REF
    v_lat = v_lat_norm * car_racing_advanced.TELEMETRY_V_REF
    yaw_rate = yaw_rate_norm * car_racing_advanced.TELEMETRY_YAW_REF

    # 2. Forward Speed Reward
    # Significantly increase the reward for positive forward speed to encourage faster laps.
    # The previous candidate had good average speed but poor lap times, indicating
    # the speed signal wasn't strong enough or consistently applied.
    # Only reward positive forward speed.
    speed_reward_coeff = 0.15 # Increased from previous typical values to strongly encourage speed
    forward_speed_reward = speed_reward_coeff * max(0.0, v_fwd)
    total_reward += forward_speed_reward
    components["forward_speed_reward"] = forward_speed_reward

    # 3. Lateral Slide Penalty
    # Increase penalty for lateral speed (sliding) to promote more efficient driving
    # and better grip. This directly helps with lap times.
    lateral_slide_penalty = -0.2 * abs(v_lat) # Doubled coefficient from typical values
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = lateral_slide_penalty

    # 4. Yaw Rate Penalty
    # Maintain a penalty for high yaw rates to encourage smoother turns and prevent spinning.
    # The previous candidate's yaw rate was already good, so keep this moderate.
    yaw_rate_penalty = -0.05 * abs(yaw_rate) # Slightly reduced coefficient to avoid over-penalizing necessary turns
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = yaw_rate_penalty

    # 5. Steering Angle Penalty
    # Add a small penalty for high steering angles to encourage minimal steering
    # inputs and smoother driving.
    steering_angle_penalty = -0.02 * abs(steering_angle_norm)
    total_reward += steering_angle_penalty
    components["steering_angle_penalty"] = steering_angle_penalty

    # 6. Off-track and Contamination Penalty
    # This is critical for improving track completion and reducing `off_track_frac`.
    # Off-track behavior does NOT terminate the episode during training, so the reward
    # signal must strongly discourage it.

    # Calculate number of wheels off track
    off_track_wheels = 0
    for w in car.wheels:
        if len(w.tiles) == 0:  # If a wheel is not touching any track tiles
            off_track_wheels += 1

    # Penalty based on average tyre contamination
    # Contamination directly reduces grip, making driving harder and slower.
    # Increase the penalty to strongly discourage off-track excursions.
    mean_contamination = np.mean(contaminations)
    contamination_penalty = -0.5 * mean_contamination # Increased coefficient significantly
    total_reward += contamination_penalty
    components["contamination_penalty"] = contamination_penalty

    # Direct penalty for wheels being off-track, with a heavy penalty for all 4 wheels off.
    # This directly addresses the `off_track_frac` metric and helps prevent DNFs.
    off_track_direct_penalty = -0.5 * off_track_wheels # Penalize per wheel off track
    if off_track_wheels == 4:
        # A very strong additional penalty if all four wheels are off the road.
        # This simulates the severe loss of control and time associated with such a situation.
        off_track_direct_penalty -= 7.0 # Heavy additional penalty for being completely off track
    total_reward += off_track_direct_penalty
    components["off_track_direct_penalty"] = off_track_direct_penalty

    # 7. Brake Penalty
    # The agent has discrete actions. A simple penalty for braking, to encourage
    # continuous forward motion unless absolutely necessary for cornering or recovery.
    if action == 4: # Action 4 is 'brake'
        brake_penalty = -0.05
        total_reward += brake_penalty
        components["brake_penalty"] = brake_penalty

    # Ensure all components in the dictionary are plain Python floats
    return float(total_reward), {k: float(v) for k, v in components.items()}