# cycle=5  candidate=37  fitness=-0.1402

import numpy as np

def compute_reward(obs: np.ndarray, action, base_reward: float, car, env) -> tuple[float, dict]:
    # Extract relevant info from obs (normalized values from -2.0 to 2.0 or 0.0 to 1.0)
    forward_speed_norm = obs[16] # normalized forward speed (positive = moving forward)
    lateral_speed_norm = obs[17] # normalized lateral speed (positive = sliding right)
    yaw_rate_norm      = obs[18] # normalized yaw rate (positive = turning left/CCW)
    steering_angle_norm = obs[19] # normalized steering angle (+-1 at joint limits)
    contamination_levels = obs[24:28] # tyre contamination FL, FR, RL, RR [0 = clean, 1 = dirty]

    # 1. Base reward:
    # This already includes tile visitation reward and -0.1 per step.
    # It's fundamental for track completion and time penalty.

    # 2. Forward Speed Reward:
    # Encourage high forward speed. Clip to avoid rewarding reverse speed (though obs[16] is usually 0 or positive for forward).
    # obs[16] is already normalized by TELEMETRY_V_REF=80.0, so values between 0.0 and 1.0 correspond to up to 80 m/s.
    # Increasing the coefficient from 0.5 to 0.7 to further incentivize faster lap times.
    reward_forward_speed = 0.7 * np.clip(forward_speed_norm, 0.0, 1.0)

    # 3. Lateral Slide Penalty:
    # Discourage sideways sliding, which indicates loss of grip or inefficient turning.
    # Increasing the penalty magnitude slightly from the previous generation's effective mean to discourage excessive sliding.
    penalty_lateral_slide = -0.02 * np.abs(lateral_speed_norm)

    # 4. Yaw Rate Penalty:
    # Discourage excessive rotation, promoting smoother turns and stability.
    # Increasing the penalty magnitude slightly to encourage tighter, more controlled turns.
    penalty_yaw_rate = -0.1 * np.abs(yaw_rate_norm)

    # 5. Contamination Penalty:
    # Penalise wheels being contaminated, as this reduces grip and can lead to sliding.
    # Increasing the magnitude slightly as the previous penalty was very small, though off-track fraction was 0.0%.
    penalty_contamination = -0.005 * np.mean(contamination_levels)

    # 6. Off-track Penalty (all 4 wheels off-road):
    # Apply a significant, discrete penalty if all wheels are off the track.
    # This is a stronger deterrent for completely leaving the road, as the episode doesn't terminate during training.
    # The previous mean penalty was very low, so this makes it more impactful when it occurs.
    all_wheels_off_track = all(len(w.tiles) == 0 for w in car.wheels)
    penalty_off_track = -0.1 if all_wheels_off_track else 0.0

    # 7. Stable Driving Reward (low steering angle):
    # Reward for keeping the steering angle close to center. This encourages stable driving on straights
    # and smooth, minimal steering input for turns, aligning with "drive smoothly".
    # Increasing the coefficient slightly to give more weight to stable steering.
    reward_stable_driving = 0.15 * (1.0 - np.abs(steering_angle_norm))

    # Sum all components for the total reward
    total_reward = (
        base_reward
        + reward_forward_speed
        + penalty_lateral_slide
        + penalty_yaw_rate
        + penalty_contamination
        + penalty_off_track
        + reward_stable_driving
    )

    # Store components in a dictionary for logging and analysis
    components = {
        "base_reward": base_reward,
        "forward_speed_reward": float(reward_forward_speed),
        "lateral_slide_penalty": float(penalty_lateral_slide),
        "yaw_rate_penalty": float(penalty_yaw_rate),
        "contamination_penalty": float(penalty_contamination),
        "off_track_penalty": float(penalty_off_track),
        "stable_driving_reward": float(reward_stable_driving),
    }

    return float(total_reward), components