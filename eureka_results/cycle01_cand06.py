# cycle=1  candidate=6  fitness=-0.4496

import numpy as np
import math

def compute_reward(
    obs:          np.ndarray,    # 28-float vector (see above)
    action,                      # see ACTION SPACE above
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance; see car_dynamics_advanced.py
    env,                         # CarRacingAdvanced instance; see car_racing_advanced.py
) -> tuple[float, dict]:
    """
    Computes a shaped reward for the autonomous car racing environment.

    The reward aims to encourage track completion, minimise lap time, avoid
    off-track situations, and promote smooth driving.

    Args:
        obs (np.ndarray): The observation vector (lidar rays + telemetry).
        action (int): The discrete action taken by the agent.
        base_reward (float): The default reward from the environment,
                             including +1000/N for new tiles and -0.1/step.
        car: The Car instance, providing direct access to physics state.
        env: The CarRacingAdvanced environment instance.

    Returns:
        tuple[float, dict]: A tuple containing the total shaped reward
                            and a dictionary of individual reward components.
    """

    total_reward = base_reward
    components = {"base_reward": base_reward}

    # 1. Reward for forward velocity
    # obs[16] is the normalized forward speed (positive for forward motion).
    # We reward positive forward speed to encourage movement and faster laps.
    # The max value for obs[16] is 2.0 (meaning 2 * TELEMETRY_V_REF).
    forward_speed_norm = obs[16]
    reward_speed_coeff = 0.2
    reward_speed = max(0.0, forward_speed_norm) * reward_speed_coeff
    total_reward += reward_speed
    components["reward_speed"] = reward_speed

    # 2. Penalty for driving off-track
    # Count how many of the four wheels are currently not touching a road tile.
    # A quadratic penalty is applied, increasing sharply with more wheels off-track.
    # This directly addresses the "avoid all-4-wheels-off-road situations" objective.
    num_off_track_wheels = sum(1 for w in car.wheels if len(w.tiles) == 0)
    # Penalty: 0 for 0 wheels off, -0.5 for 1, -2.0 for 2, -4.5 for 3, -8.0 for 4.
    penalty_off_track_coeff = 8.0
    penalty_off_track = - (num_off_track_wheels / 4.0)**2 * penalty_off_track_coeff
    total_reward += penalty_off_track
    components["penalty_off_track"] = penalty_off_track

    # 3. Penalty for high tyre contamination
    # obs[24:28] are the contamination levels for FL, FR, RL, RR wheels [0, 1].
    # High contamination reduces grip, so penalizing it encourages staying on track
    # and clean driving.
    avg_contamination = np.mean(obs[24:28])
    penalty_contamination_coeff = 0.5
    penalty_contamination = -avg_contamination * penalty_contamination_coeff
    total_reward += penalty_contamination
    components["penalty_contamination"] = penalty_contamination

    # 4. Penalty for high yaw rate
    # obs[18] is the normalized yaw rate. High absolute yaw rate indicates
    # sharp, potentially unstable turns or spinning. This promotes smooth driving.
    # The max value for obs[18] is 2.0 (meaning 2 * TELEMETRY_YAW_REF).
    abs_yaw_rate_norm = abs(obs[18])
    penalty_yaw_rate_coeff = 0.1
    penalty_yaw_rate = -abs_yaw_rate_norm * penalty_yaw_rate_coeff
    total_reward += penalty_yaw_rate
    components["penalty_yaw_rate"] = penalty_yaw_rate

    # 5. Penalty for high lateral slip (skidding)
    # obs[17] is the normalized lateral speed. High absolute lateral speed
    # means the car is sliding sideways, indicating loss of grip and inefficient
    # cornering. This also promotes smooth and controlled driving.
    # The max value for obs[17] is 2.0.
    abs_lateral_speed_norm = abs(obs[17])
    penalty_lateral_slip_coeff = 0.2
    penalty_lateral_slip = -abs_lateral_speed_norm * penalty_lateral_slip_coeff
    total_reward += penalty_lateral_slip
    components["penalty_lateral_slip"] = penalty_lateral_slip

    # Ensure all component values are plain Python floats for logging consistency
    for key, value in components.items():
        if isinstance(value, (np.float32, np.float64, np.ndarray)):
            # For numpy arrays, if it's a single element, convert to float.
            # Otherwise, it implies an error in calculation, but we handle it defensively.
            if isinstance(value, np.ndarray) and value.size == 1:
                components[key] = float(value.item())
            else:
                components[key] = float(value) # This might not be desirable for multi-element arrays
        # else: already a float or other Python type, no conversion needed

    return float(total_reward), components