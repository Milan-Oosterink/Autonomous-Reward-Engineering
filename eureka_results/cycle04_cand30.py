# cycle=4  candidate=30  fitness=0.4056

import numpy as np

def compute_reward(
    obs:          np.ndarray,    # 28-float vector (see above)
    action,                      # see ACTION SPACE above
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance; see car_dynamics_advanced.py
    env,                         # CarRacingAdvanced instance; see car_racing_advanced.py
) -> tuple[float, dict]:
    total_reward = base_reward
    components = {"base_reward": base_reward}

    # Extract relevant observations and car/env states
    # Note: car_racing_advanced.TELEMETRY_V_REF etc. are global constants
    v_fwd = obs[16] * car_racing_advanced.TELEMETRY_V_REF # forward speed (m/s)
    v_lat = obs[17] * car_racing_advanced.TELEMETRY_V_REF # lateral speed (m/s)
    yaw_rate = obs[18] * car_racing_advanced.TELEMETRY_YAW_REF # yaw rate (rad/s)
    steering_angle = obs[19] * 0.4 # actual steering angle (rad), 0.4 is max steering limit

    # 1. Reward for forward speed
    # Significantly increased coefficient to encourage faster laps (previous: ~0.0087)
    # Also penalize driving backward strongly.
    reward_speed = 0.0
    if v_fwd > 0:
        reward_speed = 0.02 * v_fwd  # Stronger positive reward for forward speed
    else:
        reward_speed = v_fwd * 0.2   # Strong penalty for backward movement
    total_reward += reward_speed
    components["forward_speed_reward"] = float(reward_speed)

    # 2. Penalty for lateral sliding
    # Increased coefficient to discourage skidding and promote grip (previous: ~0.0011)
    penalty_lateral_slide = -0.01 * abs(v_lat) # Increased penalty for lateral movement
    total_reward += penalty_lateral_slide
    components["lateral_slide_penalty"] = float(penalty_lateral_slide)

    # 3. Penalty for high yaw rate
    # Slightly increased coefficient to encourage smoother turns (previous: ~0.025)
    penalty_yaw_rate = -0.04 * abs(yaw_rate) # Increased penalty for jerky turns
    total_reward += penalty_yaw_rate
    components["yaw_rate_penalty"] = float(penalty_yaw_rate)

    # 4. Penalty for large steering angles
    # Slightly increased coefficient to encourage more stable steering (previous: ~0.059)
    penalty_steering_angle = -0.08 * abs(steering_angle) # Discourage excessive steering
    total_reward += penalty_steering_angle
    components["steering_angle_penalty"] = float(penalty_steering_angle)

    # 5. Penalty for tyre contamination
    # Increased coefficient to discourage driving off-track (previous: ~0.1 for sum)
    # Contamination directly reduces grip.
    total_contamination = sum(w.contamination for w in car.wheels)
    penalty_contamination = -0.3 * total_contamination # Stronger penalty for dirty tyres
    total_reward += penalty_contamination
    components["contamination_penalty"] = float(penalty_contamination)

    # 6. Strong penalty for all wheels completely off-track
    # This directly addresses the 'off_track_frac' evaluation metric and DNF situations.
    # It applies a significant penalty per step if all 4 wheels are not touching any track tile.
    all_wheels_on_track = all(len(w.tiles) > 0 for w in car.wheels)
    penalty_all_off_track = 0.0
    if not all_wheels_on_track:
        penalty_all_off_track = -2.0 # Substantial per-step penalty for being completely off-road
    total_reward += penalty_all_off_track
    components["all_wheels_off_track_penalty"] = float(penalty_all_off_track)

    return float(total_reward), components