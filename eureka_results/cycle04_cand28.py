# cycle=4  candidate=28  fitness=0.4603

import numpy as np
import math
# car_dynamics_advanced and car_racing_advanced are already imported

def compute_reward(obs: np.ndarray, action, base_reward: float, car, env) -> tuple[float, dict]:
    total_reward = base_reward
    components = {"base_reward": base_reward}

    # Extract relevant observations (normalized values from obs vector)
    forward_speed_norm  = obs[16] # v_fwd / TELEMETRY_V_REF
    lateral_speed_norm  = obs[17] # v_lat / TELEMETRY_V_REF
    yaw_rate_norm       = obs[18] # hull.angularVelocity / TELEMETRY_YAW_REF
    steering_angle_norm = obs[19] # car.wheels[0].joint.angle / 0.4
    wheel_contamination_norm = obs[24:28] # FL, FR, RL, RR [0 = clean, 1 = dirty]

    # 1. Forward Speed Reward: Encourage faster driving. Only reward positive forward speed.
    #    The previous candidate's lap times were slow, so significantly increase this reward.
    speed_reward_coeff = 3.0
    forward_speed_reward = speed_reward_coeff * max(0.0, float(forward_speed_norm))
    total_reward += forward_speed_reward
    components["forward_speed_reward"] = forward_speed_reward

    # 2. Lateral Slide Penalty: Discourage skidding, which wastes energy and reduces control.
    #    Previous candidate's penalty was very small. Increase significantly.
    lateral_slide_penalty_coeff = -2.0
    lateral_slide_penalty = lateral_slide_penalty_coeff * abs(float(lateral_speed_norm))
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = lateral_slide_penalty

    # 3. Contamination Penalty: Discourage driving off-track, as contamination reduces grip.
    #    This is a direct measure of off-track consequences affecting vehicle dynamics.
    contamination_penalty_coeff = -1.0
    total_contamination = float(np.sum(wheel_contamination_norm)) # Sum contamination across all wheels (0 to 4.0)
    contamination_penalty = contamination_penalty_coeff * total_contamination
    total_reward += contamination_penalty
    components["contamination_penalty"] = contamination_penalty

    # 4. Steering Angle Penalty: Discourage excessively large steering angles.
    #    While turning is necessary, holding full lock when not needed is inefficient.
    steering_angle_penalty_coeff = -0.1
    steering_angle_penalty = steering_angle_penalty_coeff * abs(float(steering_angle_norm))
    total_reward += steering_angle_penalty
    components["steering_angle_penalty"] = steering_angle_penalty

    # 5. Yaw Rate Penalty: Discourage jerky or unstable turns, promoting smoother driving.
    yaw_rate_penalty_coeff = -0.2
    yaw_rate_penalty = yaw_rate_penalty_coeff * abs(float(yaw_rate_norm))
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = yaw_rate_penalty

    # 6. All-Wheels-Off-Track Penalty: Apply a strong, immediate penalty if all four wheels are off the road.
    #    This directly aligns with the `off_track_frac` metric in the evaluation function.
    all_wheels_off_track = True
    for wheel in car.wheels:
        if len(wheel.tiles) > 0: # Check if the wheel is touching any track tile
            all_wheels_off_track = False
            break
    
    off_track_penalty_value = -10.0 # Significant penalty to strongly discourage this state
    all_wheels_off_track_penalty = 0.0
    if all_wheels_off_track:
        all_wheels_off_track_penalty = off_track_penalty_value
    total_reward += all_wheels_off_track_penalty
    components["all_wheels_off_track_penalty"] = all_wheels_off_track_penalty

    return total_reward, components