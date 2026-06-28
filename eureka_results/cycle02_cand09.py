# cycle=2  candidate=9  fitness=-0.1750

import numpy as np

def compute_reward(
    obs:          np.ndarray,    # 28-float vector (see above)
    action,                      # see ACTION SPACE above
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance; see car_dynamics_advanced.py
    env,                         # CarRacingAdvanced instance; see car_racing_advanced.py
) -> tuple[float, dict]:
    total_reward = base_reward
    components = {}

    # 1. Forward Speed Reward: Encourage faster driving.
    # obs[16] is forward speed / TELEMETRY_V_REF. This value is normalized.
    # We want to reward positive forward speed to maximize lap time.
    # The previous candidate was somewhat slow, so this coefficient is increased.
    K_SPEED = 0.30
    forward_speed_norm = obs[16]
    speed_reward = max(0.0, forward_speed_norm) * K_SPEED
    total_reward += speed_reward
    components["speed_reward"] = speed_reward

    # 2. Yaw Rate Penalty: Discourage sharp turns and instability (for smoothness).
    # obs[18] is yaw rate / TELEMETRY_YAW_REF. This value is normalized.
    # High yaw rates indicate aggressive turning or skidding. The previous candidate
    # already showed good smoothness, so a slight increase reinforces this.
    K_YAW_RATE = 0.65
    yaw_rate_norm = abs(obs[18])
    yaw_rate_penalty = -yaw_rate_norm * K_YAW_RATE
    total_reward += yaw_rate_penalty
    components["yaw_rate_penalty"] = yaw_rate_penalty

    # 3. Lateral Slide Penalty: Discourage sliding sideways (for better control and grip).
    # obs[17] is lateral speed / TELEMETRY_V_REF. This value is normalized.
    # Sliding wastes energy and reduces control. A moderate penalty is applied.
    K_LAT_SLIDE = 0.20
    lateral_speed_norm = abs(obs[17])
    lateral_slide_penalty = -lateral_speed_norm * K_LAT_SLIDE
    total_reward += lateral_slide_penalty
    components["lateral_slide_penalty"] = lateral_slide_penalty

    # 4. Off-track Penalty: Discourage any wheels leaving the track.
    # The evaluation metric penalizes 'all 4 wheels off-road'. However,
    # penalizing 'any wheel off-road' during training should lead to a more
    # robust policy that stays strictly on track, thus also avoiding the
    # 'all 4 wheels off-road' situation.
    all_wheels_on_track = all(len(w.tiles) > 0 for w in car.wheels)
    off_track_penalty = 0.0
    if not all_wheels_on_track:
        K_OFF_TRACK = 0.3  # Increased penalty to strongly discourage off-track driving.
        off_track_penalty = -K_OFF_TRACK
    total_reward += off_track_penalty
    components["off_track_penalty"] = off_track_penalty

    # 5. Contamination Penalty: Discourage dirty wheels which reduce grip.
    # obs[24-27] are wheel contamination values, ranging from 0 (clean) to 1 (dirty).
    # Contamination is a direct consequence of driving off-track and reduces performance.
    K_CONTAMINATION = 0.15  # Slightly increased to reinforce staying on clean track.
    avg_contamination = np.mean(obs[24:28])
    contamination_penalty = -avg_contamination * K_CONTAMINATION
    total_reward += contamination_penalty
    components["contamination_penalty"] = contamination_penalty

    # Ensure all returned component values are plain Python floats, not numpy scalars.
    return float(total_reward), {k: float(v) for k, v in components.items()}