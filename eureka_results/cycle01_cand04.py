# cycle=1  candidate=4  fitness=-0.4696

import numpy as np

def compute_reward(
    obs:          np.ndarray,
    action,
    base_reward:  float,
    car,
    env,
) -> tuple[float, dict]:
    total_reward = base_reward
    components = {}

    # 1. Off-track penalty
    # This strongly discourages the car from leaving the track with all wheels.
    # The evaluation metric explicitly penalizes 'off_track_frac'.
    all_wheels_off_track = True
    for w in car.wheels:
        if len(w.tiles) > 0:
            all_wheels_off_track = False
            break
    
    off_track_penalty = 0.0
    if all_wheels_off_track:
        off_track_penalty = -15.0 # Significant penalty to deter persistent off-track driving
    components["off_track_penalty"] = float(off_track_penalty)
    total_reward += off_track_penalty

    # 2. Tyre contamination penalty
    # Contamination increases when off-track and reduces grip.
    # This provides a continuous penalty for even partial off-track driving,
    # and encourages staying on the clean road surface.
    total_contamination = sum(w.contamination for w in car.wheels)
    # Normalize by max possible contamination (4 wheels * 1.0 max contamination)
    # Scale factor chosen to be noticeable but not as harsh as full off-track.
    contamination_penalty = -5.0 * (total_contamination / 4.0)
    components["contamination_penalty"] = float(contamination_penalty)
    total_reward += contamination_penalty

    # 3. Yaw rate penalty (for driving smoothly)
    # High yaw rate indicates aggressive turning or loss of control (e.g., spinning).
    # The evaluation metric explicitly penalizes 'yaw_rate_norm'.
    # obs[18] is normalized yaw rate / 4.0, range [-2.0, 2.0].
    yaw_rate_norm_abs = float(abs(obs[18]))
    yaw_rate_penalty = -3.0 * yaw_rate_norm_abs # Scale factor 3.0, max penalty ~ -6.0
    components["yaw_rate_penalty"] = yaw_rate_penalty
    total_reward += yaw_rate_penalty

    # 4. Forward speed reward
    # Rewards moving forward, directly contributing to faster lap times.
    # obs[16] is normalized forward speed / 80.0, range [-2.0, 2.0].
    forward_speed_norm = float(obs[16])
    # Only reward positive forward speed.
    speed_reward = 2.0 * max(0.0, forward_speed_norm) # Scale factor 2.0, max reward ~ 4.0
    components["forward_speed_reward"] = speed_reward
    total_reward += speed_reward

    # 5. Lateral speed penalty (for avoiding sliding)
    # High lateral speed indicates the car is sliding sideways, reducing control
    # and not contributing to forward progress efficiently.
    # obs[17] is normalized lateral speed / 80.0, range [-2.0, 2.0].
    lateral_speed_norm_abs = float(abs(obs[17]))
    lateral_speed_penalty = -2.0 * lateral_speed_norm_abs # Scale factor 2.0, max penalty ~ -4.0
    components["lateral_speed_penalty"] = lateral_speed_penalty
    total_reward += lateral_speed_penalty

    # 6. Steering angle penalty (for encouraging straighter driving when appropriate)
    # Penalizes excessive steering, which often leads to higher yaw rates and
    # less efficient driving, especially on straights.
    # obs[19] is normalized steering angle / 0.4, range [-1.0, 1.0].
    steering_angle_norm_abs = float(abs(obs[19]))
    steering_penalty = -0.75 * steering_angle_norm_abs # Scale factor 0.75, max penalty ~ -0.75
    components["steering_penalty"] = steering_penalty
    total_reward += steering_penalty

    # 7. Braking action penalty
    # Discrete action space: action == 4 is brake.
    # Generally, braking slows down overall progress, so a small penalty
    # discourages unnecessary braking.
    brake_action_penalty = 0.0
    if action == 4:
        brake_action_penalty = -0.7 # Small penalty for braking
    components["brake_action_penalty"] = float(brake_action_penalty)
    total_reward += brake_action_penalty
    
    # Ensure all components are plain Python floats, not NumPy scalars
    for k, v in components.items():
        if isinstance(v, np.number):
            components[k] = float(v)

    return float(total_reward), components