# cycle=3  candidate=20  fitness=0.3533

import numpy as np
import math
# car_dynamics_advanced and car_racing_advanced are available globally

def compute_reward(obs: np.ndarray, action, base_reward: float, car, env) -> tuple[float, dict]:
    total_reward = base_reward
    components = {}

    # 1. Forward Speed Reward (emphasized for faster laps)
    # obs[16] is (forward speed / TELEMETRY_V_REF)
    # car_racing_advanced.TELEMETRY_V_REF = 80.0
    v_fwd = obs[16] * car_racing_advanced.TELEMETRY_V_REF
    # Reward positive forward speed, penalize backward motion implicitly by clipping at 0.
    # Scaled up to encourage significantly faster driving, targeting lap time improvement.
    forward_speed_reward = max(0.0, v_fwd * 0.04) # Previous mean was ~0.36, now this could be ~1.65 for typical speed
    total_reward += forward_speed_reward
    components["forward_speed_reward"] = float(forward_speed_reward)

    # 2. Strong Off-Track Penalty (all 4 wheels off-road)
    # This directly addresses the critical rule to "avoid all-4-wheels-off-road situations".
    # Check if all wheels are off-track by checking `len(w.tiles) == 0` for all wheels.
    all_wheels_off_track = all(len(w.tiles) == 0 for w in car.wheels)
    off_track_penalty = 0.0
    if all_wheels_off_track:
        off_track_penalty = -5.0 # A very significant penalty to strongly discourage this state.
    total_reward += off_track_penalty
    components["off_track_penalty"] = float(off_track_penalty)

    # 3. Contamination Penalty (any wheel is dirty)
    # obs[24-27] are wheel contaminations [0, 1]
    mean_contamination = np.mean([car.wheels[i].contamination for i in range(4)])
    # A moderate, continuous penalty for any contamination, scales with severity.
    # This helps keep the car on the road more consistently, preventing minor excursions.
    contamination_penalty = -mean_contamination * 0.5 # Max -0.5 for fully contaminated. Previous mean was ~-0.02.
    total_reward += contamination_penalty
    components["contamination_penalty"] = float(contamination_penalty)

    # 4. Lateral Slide Penalty
    # obs[17] is (lateral speed / TELEMETRY_V_REF)
    v_lat = obs[17] * car_racing_advanced.TELEMETRY_V_REF
    # Penalize large absolute lateral speed, which indicates sliding.
    # This promotes better grip and stability, crucial for control at higher speeds.
    lateral_slide_penalty = -abs(v_lat) * 0.01 # Max -0.8 for v_lat=80. Previous mean was ~-0.001.
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = float(lateral_slide_penalty)

    # 5. Yaw Rate Penalty (for smooth driving)
    # obs[18] is (yaw rate / TELEMETRY_YAW_REF)
    yaw_rate = obs[18] * car_racing_advanced.TELEMETRY_YAW_REF
    # Penalize large absolute yaw rate to encourage smoother turns and less jerky movements.
    # This directly addresses the "low yaw rate" part of smooth driving.
    yaw_rate_penalty = -abs(yaw_rate) * 0.1 # Max -0.4 for yaw_rate=4. Previous mean was ~-0.016.
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = float(yaw_rate_penalty)

    # 6. Steering Angle Penalty (for less aggressive steering)
    # car.wheels[0].joint.angle is the actual steering angle (in radians)
    steering_angle = car.wheels[0].joint.angle
    # Penalize large absolute steering angle to discourage constantly holding the wheel
    # at maximum deflection, promoting more controlled steering inputs.
    steering_angle_penalty = -abs(steering_angle) * 0.25 # Max -0.1 for angle=0.4. Previous mean was ~-0.006.
    total_reward += steering_angle_penalty
    components["steering_angle_penalty"] = float(steering_angle_penalty)
    
    return float(total_reward), components