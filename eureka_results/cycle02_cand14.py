# cycle=2  candidate=14  fitness=-0.1323

import numpy as np

# car_dynamics_advanced and car_racing_advanced are already imported globally

def compute_reward(
    obs:          np.ndarray,    # 28-float vector (see above)
    action,                      # see ACTION SPACE above
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance; see car_dynamics_advanced.py
    env,                         # CarRacingAdvanced instance; see car_racing_advanced.py
) -> tuple[float, dict]:
    # Extract relevant values from the observation vector.
    # These are already normalized as described in the OBSERVATION VECTOR section.
    forward_speed_norm  = obs[16] # longitudinal speed / TELEMETRY_V_REF, range [-2, 2]
    lateral_speed_norm  = obs[17] # lateral speed / TELEMETRY_V_REF, range [-2, 2]
    yaw_rate_norm       = obs[18] # yaw rate / TELEMETRY_YAW_REF, range [-2, 2]
    # Sum of contamination for all 4 wheels. Each wheel's contamination is [0, 1].
    # So, the sum ranges from 0 (all clean) to 4 (all fully contaminated).
    contamination_sum   = np.sum(obs[24:28])

    # --- Reward Components ---
    # 1. Speed Reward: Encourage high forward speed for faster lap times.
    #    The previous candidate's lap times were relatively high. Increasing this
    #    coefficient encourages the agent to drive more aggressively.
    #    A coefficient of 0.7 means that if forward speed is at TELEMETRY_V_REF (obs[16]=1.0),
    #    the reward is +0.7. If it reaches 2x TELEMETRY_V_REF (obs[16]=2.0), reward is +1.4.
    #    This creates a strong positive signal for velocity.
    speed_reward = 0.7 * forward_speed_norm

    # 2. Yaw Rate Penalty: Penalize high absolute yaw rate for smoother driving.
    #    The previous candidate already showed good performance on yaw rate.
    #    Keeping a strong penalty ensures the agent maintains smooth turns and avoids erratic steering.
    #    A coefficient of -0.5 means a yaw rate at TELEMETRY_YAW_REF (obs[18]=1.0)
    #    incurs a penalty of -0.5. At 2x TELEMETRY_YAW_REF, it's -1.0.
    yaw_rate_penalty = -0.5 * abs(yaw_rate_norm)

    # 3. Lateral Slide Penalty: Penalize high absolute lateral speed to discourage drifting.
    #    Reducing lateral sliding promotes efficient cornering and helps maintain grip,
    #    contributing to faster lap times. This was a relatively minor penalty in the
    #    previous elite, so its contribution is increased to be more impactful.
    #    A coefficient of -0.2 means a lateral speed at TELEMETRY_V_REF (obs[17]=1.0)
    #    incurs a penalty of -0.2.
    lateral_slide_penalty = -0.2 * abs(lateral_speed_norm)

    # 4. Contamination Penalty: Penalize accumulated tire contamination.
    #    This is a direct signal to strongly discourage going off-track, even partially.
    #    The previous candidate had 0.0% off-track fraction, but this penalty explicitly
    #    reinforces staying on the clean road and handles cases where only a few wheels
    #    might be off, which still increases contamination.
    #    A coefficient of -0.15 means that if all wheels are fully contaminated (sum=4.0),
    #    the penalty is -0.6.
    contamination_penalty = -0.15 * contamination_sum

    # Combine all reward components with the base reward provided by the environment.
    # The base_reward already includes the -0.1/step time penalty and tile-visit rewards.
    total_reward = (
        base_reward
        + speed_reward
        + yaw_rate_penalty
        + lateral_slide_penalty
        + contamination_penalty
    )

    # Store components for logging and reflection, ensuring they are plain Python floats.
    components = {
        "base_reward": float(base_reward),
        "speed_reward": float(speed_reward),
        "yaw_rate_penalty": float(yaw_rate_penalty),
        "lateral_slide_penalty": float(lateral_slide_penalty),
        "contamination_penalty": float(contamination_penalty),
    }

    return float(total_reward), components