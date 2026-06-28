# cycle=3  candidate=25  fitness=-0.3993

import numpy as np
# car_dynamics_advanced and car_racing_advanced are available as global names

def compute_reward(
    obs:          np.ndarray,    # 28-float vector
    action,                      # discrete action (0-4)
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance
    env,                         # CarRacingAdvanced instance
) -> tuple[float, dict]:
    components = {}
    total_reward = base_reward # includes -0.1/step

    # Extract relevant info from obs. These are already normalized or ratios.
    v_fwd_norm       = obs[16] # forward speed / TELEMETRY_V_REF
    v_lat_norm       = abs(obs[17]) # abs(lateral speed) / TELEMETRY_V_REF
    yaw_rate_norm    = abs(obs[18]) # abs(yaw rate) / TELEMETRY_YAW_REF
    steer_angle_norm = abs(obs[19]) # abs(steering angle) / 0.4
    
    # Tyre contamination from observation (normalized [0, 1])
    # obs indices [24-27]: contamination FL, FR, RL, RR
    total_contamination = np.sum(obs[24:28]) # sum of contamination for all 4 wheels, max 4.0

    # 1. Forward Speed Reward: Encourage high forward speed to minimise lap time.
    # The previous agent's speed was good but not great (mean 41.3 m/s vs 80 m/s ref).
    # This term is significantly increased to make speed a dominant positive signal.
    # If v_fwd_norm is 0.5 (current mean speed), reward becomes 0.5 * 1.5 = 0.75.
    # If v_fwd_norm is 1.0 (max speed), reward becomes 1.0 * 1.5 = 1.5.
    forward_speed_reward = v_fwd_norm * 1.5
    total_reward += forward_speed_reward
    components["forward_speed_reward"] = float(forward_speed_reward)

    # 2. Contamination Penalty: Discourage going off-track.
    # The off-track fraction was already low (2.9%), so the previous penalty was effective.
    # Keeping a similar magnitude to continue discouraging off-track behaviour.
    # Max penalty if all wheels are fully contaminated (total_contamination = 4.0) is -0.1 * 4.0 = -0.4.
    contamination_penalty = -0.1 * total_contamination
    total_reward += contamination_penalty
    components["contamination_penalty"] = float(contamination_penalty)

    # 3. Lateral Slide Penalty: Discourage sliding, promoting stable driving.
    # The previous mean lateral slide penalty was very small (-0.0011), indicating it wasn't a strong deterrent.
    # This is significantly increased to encourage more stable driving, especially at higher speeds.
    # Max penalty if max lateral slide (v_lat_norm = 1.0) is -1.0 * 1.0 = -1.0.
    lateral_slide_penalty = -1.0 * v_lat_norm
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = float(lateral_slide_penalty)

    # 4. Steering Angle Penalty: Discourage excessive steering, promoting smoother lines.
    # The previous mean was small (-0.0059), suggesting it was adequate for smoothness.
    # Keeping the magnitude similar to maintain this effect.
    # Max penalty if max steering angle (steer_angle_norm = 1.0) is -0.05 * 1.0 = -0.05.
    steering_angle_penalty = -0.05 * steer_angle_norm
    total_reward += steering_angle_penalty
    components["steering_angle_penalty"] = float(steering_angle_penalty)

    # 5. Yaw Rate Penalty: Discourage jerky movements, promoting smoother control.
    # The previous mean yaw rate was already low (0.649 rad/s), indicating good smoothness.
    # Slightly increased to reinforce smooth control as speeds increase.
    # Max penalty if max yaw rate (yaw_rate_norm = 1.0) is -0.1 * 1.0 = -0.1.
    yaw_rate_penalty = -0.1 * yaw_rate_norm
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = float(yaw_rate_penalty)

    # Ensure the final total_reward is a plain Python float
    return float(total_reward), components