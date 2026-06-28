# cycle=2  candidate=11  fitness=-0.4904

import numpy as np
import math

def compute_reward(
    obs:          np.ndarray,    # 28-float vector (see above)
    action,                      # see ACTION SPACE above
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance; see car_dynamics_advanced.py
    env,                         # CarRacingAdvanced instance; see car_racing_advanced.py
) -> tuple[float, dict]:
    components = {}

    # Reward shaping coefficients
    # Multiplier for actual forward speed (m/s). Increased to encourage faster laps.
    C_SPEED         = 0.007
    # Multiplier for normalized absolute lateral slide. Increased to strongly discourage sliding.
    C_LAT_SLIDE     = 0.15
    # Multiplier for normalized absolute yaw rate. Maintained for smooth driving.
    C_YAW_RATE      = 0.5
    # Multiplier for mean tyre contamination. Added to discourage even partial off-track driving.
    C_CONTAMINATION = 0.08
    # Multiplier for how well the car is centered on track. Added to encourage precise lane keeping.
    C_CENTERING     = 0.07


    # 1. Forward Speed Reward
    # obs[16] is forward speed normalized by car_racing_advanced.TELEMETRY_V_REF (80.0)
    # Convert to actual speed in world units (m/s)
    v_fwd_abs = float(obs[16] * car_racing_advanced.TELEMETRY_V_REF)
    reward_speed = v_fwd_abs * C_SPEED
    components["speed_reward"] = reward_speed

    # 2. Lateral Slide Penalty
    # obs[17] is lateral speed normalized by car_racing_advanced.TELEMETRY_V_REF (80.0)
    # Penalize large absolute lateral speed to encourage stable driving.
    penalty_lat_slide = -abs(float(obs[17])) * C_LAT_SLIDE
    components["lateral_slide_penalty"] = penalty_lat_slide

    # 3. Yaw Rate Penalty
    # obs[18] is yaw rate normalized by car_racing_advanced.TELEMETRY_YAW_REF (4.0)
    # Penalize large absolute yaw rate for smoother driving, reducing oscillations.
    penalty_yaw_rate = -abs(float(obs[18])) * C_YAW_RATE
    components["yaw_rate_penalty"] = penalty_yaw_rate

    # 4. Tyre Contamination Penalty
    # obs[24-27] are tyre contamination for FL, FR, RL, RR wheels [0 = clean, 1 = dirty]
    # Penalize average contamination. This serves as a proxy for being off-track,
    # even partially (e.g., driving on rumble strips or having some wheels on grass).
    avg_contamination = float(np.mean(obs[24:28]))
    penalty_contamination = -avg_contamination * C_CONTAMINATION
    components["contamination_penalty"] = penalty_contamination

    # 5. Lidar Centering Reward
    # obs[0-15] are lidar rays, normalized distances to track edges [0, 1].
    # Rays 0-7 cover the left side of the car, 8-15 cover the right side.
    # We want the car to stay centered, meaning minimum distances to left and right edges should be similar.
    min_left_dist = float(np.min(obs[0:8]))
    min_right_dist = float(np.min(obs[8:16]))
    
    # Calculate the absolute difference between the closest left and right edge distances.
    # A value of 0 means the car is perfectly centered between the nearest edges.
    dist_diff = abs(min_left_dist - min_right_dist)
    
    # Reward is higher when dist_diff is small (car is centered).
    # (1.0 - dist_diff) will be 1.0 when perfectly centered, and 0.0 when fully off to one side.
    reward_centering = (1.0 - dist_diff) * C_CENTERING
    components["centering_reward"] = reward_centering

    # The base_reward already includes the tile-visit rewards and the -0.1/step time penalty.
    # We add our custom shaping components to it.
    total_reward = base_reward + sum(components.values())

    return total_reward, components