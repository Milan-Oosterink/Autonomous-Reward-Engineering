# cycle=5  candidate=35  fitness=-0.4250

import numpy as np
import math

def compute_reward(
    obs:          np.ndarray,    # 28-float vector (see above)
    action,                      # see ACTION SPACE above
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance; see car_dynamics_advanced.py
    env,                         # CarRacingAdvanced instance; see car_racing_advanced.py
) -> tuple[float, dict]:
    total_reward = base_reward
    components = {}

    # Extract relevant info from observation vector (already normalized)
    v_fwd_norm       = obs[16] # forward speed / TELEMETRY_V_REF
    v_lat_norm       = obs[17] # lateral speed / TELEMETRY_V_REF
    yaw_rate_norm    = obs[18] # yaw rate / TELEMETRY_YAW_REF
    steer_angle_norm = obs[19] # steering angle / 0.4
    
    # 1. Reward for forward speed
    # Encourage faster driving. Using max(0, ...) to only reward forward motion.
    # The previous candidate's mean forward speed was 32.0 m/s (0.4 normalized).
    # Increasing the coefficient to push for higher speeds, aiming for faster lap times.
    reward_forward_speed = 1.8 * max(0.0, float(v_fwd_norm))
    total_reward += reward_forward_speed
    components["forward_speed_reward"] = reward_forward_speed

    # 2. Penalty for lateral sliding
    # Discourage sideways motion, which indicates loss of grip and inefficiency.
    # Lateral slide impacts stability and speed, so a more significant penalty is warranted.
    penalty_lateral_slide = -0.8 * abs(float(v_lat_norm))
    total_reward += penalty_lateral_slide
    components["lateral_slide_penalty"] = penalty_lateral_slide

    # 3. Penalty for high yaw rate (rapid turning/instability)
    # Encourage smoother driving, which is directly tied to the fitness function's `yaw_rate_norm`.
    # Making this penalty stronger to improve cornering stability and reduce overcorrections.
    penalty_yaw_rate = -1.2 * abs(float(yaw_rate_norm))
    total_reward += penalty_yaw_rate
    components["yaw_rate_penalty"] = penalty_yaw_rate

    # 4. Penalty for steering angle magnitude
    # Discourage excessive or unnecessary steering, especially at higher speeds.
    # This encourages the agent to drive straighter on straights and use minimal steering for turns.
    penalty_steer_angle = 0.0
    # Apply penalty only when the car is moving at a reasonable speed to allow low-speed turns
    if v_fwd_norm > 0.1: 
        penalty_steer_angle = -0.25 * abs(float(steer_angle_norm))
    total_reward += penalty_steer_angle
    components["steer_angle_penalty"] = penalty_steer_angle

    # 5. Penalty for tyre contamination
    # Discourage going off-track, as contamination significantly reduces grip.
    # The previous penalty was very small. This should be more impactful to prevent off-track excursions.
    total_contamination = sum(w.contamination for w in car.wheels)
    penalty_contamination = -0.6 * float(total_contamination)
    total_reward += penalty_contamination
    components["contamination_penalty"] = penalty_contamination

    # 6. Penalty for all wheels off-track
    # This directly correlates with the `off_track_frac` component of the fitness function.
    # While the previous agent had 0.0% off-track, a strong deterrent is crucial to maintain this.
    all_wheels_off_track = sum(len(w.tiles) > 0 for w in car.wheels) == 0
    penalty_off_track = 0.0
    if all_wheels_off_track:
        penalty_off_track = -1.5 # A significant immediate penalty for being fully off track
    total_reward += penalty_off_track
    components["off_track_penalty"] = penalty_off_track
    
    return total_reward, components