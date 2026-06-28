# cycle=2  candidate=15  fitness=-0.4382

import numpy as np
import math # Although not explicitly used in this iteration, it's good practice to keep for potential future use or if a trigonometric function was needed.
import car_dynamics_advanced
import car_racing_advanced

def compute_reward(
    obs:          np.ndarray,    # 28-float vector
    action:       int,           # discrete action (0-4)
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance; see car_dynamics_advanced.py
    env,                         # CarRacingAdvanced instance; see car_racing_advanced.py
) -> tuple[float, dict]:
    total_reward = base_reward
    components = {}

    # Extract relevant values from observation vector
    forward_speed = obs[16] * car_racing_advanced.TELEMETRY_V_REF # Raw forward speed in world units/s
    lateral_speed = obs[17] * car_racing_advanced.TELEMETRY_V_REF # Raw lateral speed in world units/s
    yaw_rate = obs[18] * car_racing_advanced.TELEMETRY_YAW_REF    # Raw yaw rate in rad/s
    wheel_contaminations = obs[24:28]                              # Contamination for FL, FR, RL, RR wheels

    # --- 1. Reward for forward speed ---
    # The primary objective is to complete laps quickly.
    # Reward is proportional to the square of positive forward speed, normalized by half the telemetry reference speed (40 m/s).
    # This heavily encourages high speeds.
    speed_factor = (max(0.0, forward_speed) / (car_racing_advanced.TELEMETRY_V_REF / 2.0))
    speed_reward = 1.5 * (speed_factor ** 2)
    total_reward += speed_reward
    components["speed_reward"] = speed_reward

    # --- 2. Penalty for lateral sliding ---
    # Lateral sliding indicates loss of control and reduces effective forward progress.
    # Penalize based on the absolute lateral speed to encourage stable driving.
    lateral_slide_penalty = -0.075 * abs(lateral_speed)
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = lateral_slide_penalty

    # --- 3. Penalty for high yaw rate (encourages smoother turns) ---
    # High yaw rates can indicate aggressive or uncontrolled turning, or skidding.
    # Penalize the absolute yaw rate to encourage smoother, more controlled driving.
    yaw_rate_penalty = -0.075 * abs(yaw_rate)
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = yaw_rate_penalty

    # --- 4. Penalty for tyre contamination (discourages off-track driving) ---
    # Tyre contamination directly reduces grip and is a clear indicator of driving off the track.
    # This provides a continuous penalty for partial off-track excursions, encouraging the agent to stay on clean tarmac.
    avg_contamination = np.mean(wheel_contaminations)
    contamination_penalty = -1.5 * avg_contamination # Stronger penalty for contamination
    total_reward += contamination_penalty
    components["contamination_penalty"] = contamination_penalty

    # --- 5. Severe penalty for all four wheels completely off-track ---
    # This is a critical state that must be strongly avoided.
    # Although the environment does not terminate immediately for this during training,
    # a significant penalty is crucial to discourage such behavior.
    num_wheels_off_track = sum(1 for w in car.wheels if not w.tiles)
    all_wheels_off_penalty = 0.0
    if num_wheels_off_track == 4:
        all_wheels_off_penalty = -5.0 # Very large penalty for being completely off-road
    total_reward += all_wheels_off_penalty
    components["all_wheels_off_penalty"] = all_wheels_off_penalty

    # --- 6. Small penalty for braking at low forward speed ---
    # Discourage unnecessary braking, especially when already slow, to promote continuous progress.
    brake_penalty = 0.0
    if action == 4: # If brake action is applied
        if forward_speed < 10.0: # Arbitrary threshold for "low speed"
            brake_penalty = -0.1
    total_reward += brake_penalty
    components["brake_penalty"] = brake_penalty

    # Ensure all components and total_reward are plain Python floats
    return float(total_reward), {k: float(v) for k, v in components.items()}