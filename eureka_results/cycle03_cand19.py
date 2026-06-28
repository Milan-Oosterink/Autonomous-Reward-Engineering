# cycle=3  candidate=19  fitness=-0.4904

import numpy as np
import math # math module is available for use if needed

def compute_reward(obs, action, base_reward, car, env):
    total_reward = base_reward
    components = {"base_reward": base_reward}

    # Extract relevant info from observation vector
    forward_speed_norm = obs[16]  # Normalized forward speed (v_fwd / TELEMETRY_V_REF)
    lateral_speed_norm = obs[17]  # Normalized lateral speed (v_lat / TELEMETRY_V_REF)
    yaw_rate_norm = obs[18]       # Normalized yaw rate (angular_vel / TELEMETRY_YAW_REF)
    steering_angle_norm = obs[19] # Normalized steering angle (joint_angle / 0.4)
    wheel_contaminations = obs[24:28] # Tyre contamination FL, FR, RL, RR [0, 1]

    # 1. Forward Speed Reward: Encourage high forward speed
    # Convert normalized speed back to world units for better scaling
    v_fwd = forward_speed_norm * car_racing_advanced.TELEMETRY_V_REF
    # Reward for positive forward speed. `max(0.0, v_fwd)` handles potential backward motion.
    # Increased coefficient to strongly encourage speed and improve lap times.
    forward_speed_reward = float(max(0.0, v_fwd) * 0.018) # Was 0.0087 (implicitly), now 0.018
    total_reward += forward_speed_reward
    components["forward_speed_reward"] = forward_speed_reward

    # 2. Contamination Penalty: Discourage going off-track
    # Sum of contamination across all wheels. Max value is 4.0.
    # Increased coefficient to more strongly penalize off-track driving.
    contamination_penalty = float(-0.07 * np.sum(wheel_contaminations)) # Was -0.0228 (average), now -0.07 * sum
    total_reward += contamination_penalty
    components["contamination_penalty"] = contamination_penalty

    # 3. Lateral Slide Penalty: Discourage excessive sideways motion (drifting/skidding)
    # `lateral_speed_norm` is already clipped and normalized.
    # Increased coefficient to encourage cleaner, more efficient cornering.
    lateral_slide_penalty = float(-0.08 * abs(lateral_speed_norm)) # Was -0.0011 (average), now -0.08 * |normalized_lat_speed|
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = lateral_slide_penalty

    # 4. Yaw Rate Penalty: Discourage jerky steering and high angular velocity
    # `yaw_rate_norm` is already clipped and normalized.
    # Kept similar coefficient as it seemed effective in promoting smooth turns.
    yaw_rate_penalty = float(-0.1 * abs(yaw_rate_norm)) # Was -0.0162 (average), now -0.1 * |normalized_yaw_rate|
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = yaw_rate_penalty

    # 5. Steering Angle Penalty: Encourage driving straight when appropriate
    # `steering_angle_norm` is already clipped and normalized.
    # Small penalty to encourage minimal steering input on straights.
    steering_angle_penalty = float(-0.025 * abs(steering_angle_norm)) # Was -0.0059 (average), now -0.025 * |normalized_steer_angle|
    total_reward += steering_angle_penalty
    components["steering_angle_penalty"] = steering_angle_penalty

    # 6. Action-specific rewards/penalties for discrete actions
    # Directly encourage using gas and penalize braking to improve speed.
    gas_reward = 0.0
    brake_penalty = 0.0
    if action == 3: # Gas action
        gas_reward = 0.15 # Stronger incentive to accelerate
    elif action == 4: # Brake action
        brake_penalty = -0.15 # Stronger penalty for braking
    
    total_reward += gas_reward
    components["gas_reward"] = gas_reward
    total_reward += brake_penalty
    components["brake_penalty"] = brake_penalty

    return total_reward, components