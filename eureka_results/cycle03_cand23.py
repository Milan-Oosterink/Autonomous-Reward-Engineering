# cycle=3  candidate=23  fitness=-0.4904

import numpy as np
import math

def compute_reward(
    obs:          np.ndarray,    # 28-float vector
    action,                      # discrete action (0-4)
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance
    env,                         # CarRacingAdvanced instance
) -> tuple[float, dict]:
    components = {}
    total_reward = base_reward # Already includes progress reward and -0.1/step time penalty

    # Extract relevant telemetry from obs (normalized values)
    v_fwd_norm          = obs[16] # forward speed / TELEMETRY_V_REF
    v_lat_norm          = obs[17] # lateral speed / TELEMETRY_V_REF
    yaw_rate_norm       = obs[18] # yaw rate / TELEMETRY_YAW_REF
    steering_angle_norm = obs[19] # steering angle / 0.4 (max joint angle)
    contamination       = obs[24:28] # tyre contamination FL, FR, RL, RR [0 = clean, 1 = dirty]

    # Convert normalized values back to raw values for more intuitive coefficients
    # Ensure raw values are floats for consistency
    v_fwd          = float(v_fwd_norm * car_racing_advanced.TELEMETRY_V_REF)
    v_lat          = float(v_lat_norm * car_racing_advanced.TELEMETRY_V_REF)
    yaw_rate       = float(yaw_rate_norm * car_racing_advanced.TELEMETRY_YAW_REF)
    steering_angle = float(steering_angle_norm * 0.4) # max joint angle is 0.4 rad

    # 1. Forward Speed Reward: Encourage high forward velocity
    # Significantly increased coefficient to target faster lap times.
    # Only reward positive forward speed to discourage backward motion.
    speed_reward = 0.25 * max(0.0, v_fwd)
    components["forward_speed_reward"] = speed_reward

    # 2. Stall Penalty: Discourage getting stuck or moving too slowly
    # Apply a small penalty if forward speed is very low.
    stall_threshold = 0.5 # world-units/s
    stall_penalty = 0.0
    if v_fwd < stall_threshold:
        stall_penalty = -0.1
    components["stall_penalty"] = stall_penalty

    # 3. Contamination Penalty: Discourage going off-track heavily
    # Increased penalty significantly to enforce staying on track and prevent DNFs.
    # Max contamination across all wheels, ranges [0, 1].
    max_contamination = float(np.max(contamination))
    contamination_penalty = -7.5 * max_contamination
    components["contamination_penalty"] = contamination_penalty

    # 4. Lateral Slide Penalty: Discourage sliding (wastes energy, reduces control)
    # Increased penalty to encourage grip and efficient cornering.
    lateral_slide_penalty = -0.3 * abs(v_lat)
    components["lateral_slide_penalty"] = lateral_slide_penalty

    # 5. Yaw Rate Penalty: Discourage aggressive or jerky turns for smoother driving
    # Increased penalty to promote stability and cleaner lines.
    yaw_rate_penalty = -0.4 * abs(yaw_rate)
    components["yaw_rate_penalty"] = yaw_rate_penalty

    # 6. Steering Angle Penalty: Discourage excessive steering when not needed
    # Penalize squared steering angle for a smoother penalty curve; small overall impact.
    steering_angle_penalty = -0.2 * (steering_angle**2)
    components["steering_angle_penalty"] = steering_angle_penalty

    # Sum all reward components
    total_reward += (
        speed_reward
        + stall_penalty
        + contamination_penalty
        + lateral_slide_penalty
        + yaw_rate_penalty
        + steering_angle_penalty
    )

    # Ensure the final total_reward is a plain Python float
    return float(total_reward), components