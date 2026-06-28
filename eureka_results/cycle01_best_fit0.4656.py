# cycle=1  fitness=0.4656
# completion=77.5%  lap=21.972s

import numpy as np
import math
# car_dynamics_advanced and car_racing_advanced are globally available

def compute_reward(
    obs:          np.ndarray,    # 28-float vector
    action,                      # discrete action (int)
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance
    env,                         # CarRacingAdvanced instance
) -> tuple[float, dict]:
    """
    Computes a shaped reward for the CarRacingAdvanced environment.

    The reward function aims to encourage track completion, minimise lap time,
    avoid going off-track, and promote smooth driving.

    Args:
        obs (np.ndarray): The observation vector from the environment.
        action (int): The discrete action taken by the agent.
        base_reward (float): The base reward provided by the environment,
                             including tile-visit rewards and the -0.1/step time penalty.
        car (car_dynamics_advanced.Car): The car object from the simulation.
        env (car_racing_advanced.CarRacingAdvanced): The environment object.

    Returns:
        tuple[float, dict]: A tuple containing the total reward (float) and
                            a dictionary of named reward components (str: float).
    """
    total_reward = base_reward
    components = {}

    # Extract relevant state from the car object
    hull_vel = car.hull.linearVelocity
    hull_angle = car.hull.angle

    # Car's forward and side (right) vectors in world coordinates
    # Box2D's GetWorldVector((0,1)) gives (-sin(angle), cos(angle)) for forward.
    # Box2D's GetWorldVector((1,0)) gives (cos(angle), sin(angle)) for right.
    hull_forward_vector = np.array([-math.sin(hull_angle), math.cos(hull_angle)])
    hull_side_vector = np.array([math.cos(hull_angle), math.sin(hull_angle)])

    # Project hull velocity onto car's body axes
    v_fwd = float(np.dot(hull_vel, hull_forward_vector))  # Longitudinal velocity
    v_lat = float(np.dot(hull_vel, hull_side_vector))     # Lateral velocity
    yaw_rate = float(car.hull.angularVelocity)            # Angular velocity (yaw rate)

    # 1. Forward Velocity Reward
    # Reward for moving forward. Scales with speed, up to 0.5 at TELEMETRY_V_REF.
    # This directly encourages faster lap times.
    speed_reward = 0.5 * (max(0.0, v_fwd) / car_racing_advanced.TELEMETRY_V_REF)
    total_reward += speed_reward
    components["speed_reward"] = speed_reward

    # 2. Off-Track Penalty
    # Penalize based on the number of wheels off-track. The maximum penalty is -1.0
    # when all four wheels are off. This addresses the 'off_track_frac' in the fitness.
    num_wheels_off_track = 0
    for w in car.wheels:
        if len(w.tiles) == 0:  # A wheel is off-track if it's not touching any road tile
            num_wheels_off_track += 1

    off_track_penalty = -1.0 * (num_wheels_off_track / 4.0)
    total_reward += off_track_penalty
    components["off_track_penalty"] = off_track_penalty

    # 3. Yaw Rate Penalty
    # Discourage high absolute yaw rates to promote smooth driving.
    # Max penalty is -0.5 when yaw_rate equals TELEMETRY_YAW_REF.
    # Scales proportionally if yaw_rate exceeds the reference.
    yaw_rate_penalty = -0.5 * (abs(yaw_rate) / car_racing_advanced.TELEMETRY_YAW_REF)
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = yaw_rate_penalty

    # 4. Lateral Slide Penalty
    # Penalize high absolute lateral velocity to discourage sliding,
    # which leads to loss of control and slower driving.
    # Max penalty is -0.5 when v_lat equals TELEMETRY_V_REF.
    lateral_slide_penalty = -0.5 * (abs(v_lat) / car_racing_advanced.TELEMETRY_V_REF)
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = lateral_slide_penalty

    # 5. Tyre Contamination Penalty
    # Encourage staying on the road by penalizing tyre contamination.
    # Contamination reduces grip, impacting performance. Max penalty is -0.5.
    total_contamination = sum(w.contamination for w in car.wheels)
    avg_contamination = total_contamination / 4.0
    
    contamination_penalty = -0.5 * avg_contamination
    total_reward += contamination_penalty
    components["contamination_penalty"] = contamination_penalty

    # Ensure all component values are plain Python floats
    for k, v in components.items():
        components[k] = float(v)

    return float(total_reward), components