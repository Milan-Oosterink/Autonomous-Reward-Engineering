# cycle=4  candidate=33  fitness=-0.1548

import numpy as np
import math
# car_dynamics_advanced and car_racing_advanced are already imported

def compute_reward(
    obs:          np.ndarray,    # 28-float vector (see above)
    action,                      # see ACTION SPACE above
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance; see car_dynamics_advanced.py
    env,                         # CarRacingAdvanced instance; see car_racing_advanced.py
) -> tuple[float, dict]:

    # Extract relevant information from obs and car/env objects
    # Lidar rays are obs[0:16]
    # Normalized telemetry from observation vector:
    forward_speed_norm = obs[16] # normalized forward speed (-2.0 to 2.0)
    lateral_speed_norm = obs[17] # normalized lateral speed (-2.0 to 2.0)
    yaw_rate_norm      = obs[18] # normalized yaw rate (-2.0 to 2.0)
    steering_angle_norm = obs[19] # normalized steering angle (-1.0 to 1.0)
    # wheel_omega_norm = obs[20:24]
    # contamination = obs[24:28]

    # Raw values from car object for more precision and direct access
    # (these are also used to generate the normalized obs vector, so consistent)
    car_speed = np.sqrt(car.hull.linearVelocity[0]**2 + car.hull.linearVelocity[1]**2)
    car_yaw_rate = car.hull.angularVelocity
    car_steering_angle = car.wheels[0].joint.angle # front-left wheel's steering angle, same as front-right

    # --- Reward Components ---

    # 1. Base Reward (already includes progress and -0.1/step time penalty)
    total_reward = base_reward
    components = {"base_reward": float(base_reward)}

    # 2. Forward Speed Reward
    # Reward for high overall speed to encourage faster lap times.
    # Scale by reference speed to keep it within reasonable bounds.
    # If the car achieves the reference speed (80 m/s), this component adds 0.8.
    forward_speed_reward = car_speed / car_racing_advanced.TELEMETRY_V_REF * 0.8
    total_reward += forward_speed_reward
    components["forward_speed_reward"] = float(forward_speed_reward)

    # 3. Off-track / Contamination Penalty
    # Penalize all-4-wheels-off-road situations heavily to prevent DNFs.
    # Contamination ranges from 0 (clean) to 1 (fully contaminated) per wheel.
    sum_contamination = sum(w.contamination for w in car.wheels)
    # Penalize quadratically for stronger impact as contamination increases.
    # Max sum_contamination is 4.0 (all wheels fully dirty).
    # Max penalty will be (4.0/4.0)^2 * 0.5 = -0.5, a significant deterrent.
    off_track_penalty = -(sum_contamination / 4.0)**2 * 0.5
    total_reward += off_track_penalty
    components["off_track_penalty"] = float(off_track_penalty)

    # 4. Lateral Slide Penalty
    # Discourage sliding to promote stable driving and maintain grip.
    # lateral_speed_norm is obs[17], which is v_lat / TELEMETRY_V_REF, ranging from -2.0 to 2.0.
    # Max penalty is -|2.0| * 0.1 = -0.2.
    lateral_slide_penalty = -abs(lateral_speed_norm) * 0.1
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = float(lateral_slide_penalty)

    # 5. Steering Angle Penalty
    # Discourage excessive steering to promote smoother and more efficient driving.
    # steering_angle_norm is obs[19], which is joint.angle / 0.4, ranging from -1.0 to 1.0.
    # Max penalty is -|1.0| * 0.05 = -0.05.
    steering_penalty = -abs(steering_angle_norm) * 0.05
    total_reward += steering_penalty
    components["steering_penalty"] = float(steering_penalty)

    # 6. Yaw Rate Penalty
    # Discourage high angular velocities to promote smoother turning and stability.
    # yaw_rate_norm is obs[18], which is hull.angularVelocity / TELEMETRY_YAW_REF, ranging from -2.0 to 2.0.
    # Max penalty is -|2.0| * 0.1 = -0.2.
    yaw_rate_penalty = -abs(yaw_rate_norm) * 0.1
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = float(yaw_rate_penalty)
    
    return total_reward, components