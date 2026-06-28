"""
File containing all LLM prompt templates and shared text blocks for the EUREKA loop.

Mode selection happens once at import time based on the current values of
config.USE_INFO_DICT and config.CONTINUOUS_ACTIONS. Restart the process after
changing either flag for the new wording to take effect.
"""
from __future__ import annotations

from eureka.config import (
    USE_INFO_DICT, CONTINUOUS_ACTIONS,
    W_COMPLETION, W_LAP_TIME, W_OFF_TRACK, W_SMOOTHNESS,
    MAX_LAP_TIME_S, YAW_RATE_REF,
)

# shared description blocks
# observation vector description
_OBS_VECTOR_DESC = """\
=== OBSERVATION VECTOR (28 floats, dtype=float32) ===
Indices [0-15]: 16 lidar rays (body frame, left to right, -90° to +90°)
    Each value is normalised distance to the nearest track edge [0, 1], range = 50 world-units.
    Value 1.0 means no edge detected within this ray's max range.
    All 16 rays span -90° to +90° in the car's body frame.
Index [16]: forward speed / 80.0 (positive = moving forward)
Index [17]: lateral speed / 80.0 (positive = sliding right)
Index [18]: yaw rate / 4.0 (positive = turning left/CCW)
Index [19]: steering angle / 0.4 (+-1 at joint limits)
Indices [20-23]: wheel omega FL, FR, RL, RR / 50.0
Indices [24-27]: tyre contamination FL, FR, RL, RR [0 = clean, 1 = dirty]\
"""

# action space description
_ACTION_SPACE_DESC_CONTINUOUS = """\
=== ACTION SPACE (continuous) ===
`action` is a 3-float np.ndarray: [steer, gas, brake]
    steer ∈ [-1, 1]   negative = left, positive = right
    gas   ∈ [0, 1]    throttle, 0 = none, 1 = full
    brake ∈ [0, 1]    brake force, 0 = none, 1 = full
All three are applied simultaneously every step (e.g. you can steer and brake at the same time). There is no "do nothing" action; all-zero ([0, 0, 0]) is the natural idle action (no steer, no throttle, no brake).\
"""

_ACTION_SPACE_DESC_DISCRETE = """\
=== ACTION SPACE (discrete) ===
`action` is an int, one of:
    0 = do nothing
    1 = steer right
    2 = steer left
    3 = gas
    4 = brake
Only one of these is active per step; the agent cannot steer and brake simultaneously.\
"""

_ACTION_SPACE_DESC = (
    _ACTION_SPACE_DESC_CONTINUOUS if CONTINUOUS_ACTIONS else _ACTION_SPACE_DESC_DISCRETE
)

_STEERING_DELTA_DESC_CONTINUOUS = (
    '|steer_t - steer_(t-1)|, range [0, 2] (steer channel only, each in [-1,1])'
)
_STEERING_DELTA_DESC_DISCRETE = (
    '|action_t - action_(t-1)|, range [0, 4] (integer action codes)'
)
_STEERING_DELTA_DESC = (
    _STEERING_DELTA_DESC_CONTINUOUS if CONTINUOUS_ACTIONS else _STEERING_DELTA_DESC_DISCRETE
)

_ACTION_SPACE_HINT_CONTINUOUS = (
    '  - The agent uses a CONTINUOUS action space ([steer, gas, brake]). You can scale penalties/rewards by the actual magnitude of these values rather than treating them as discrete categories.'
)
_ACTION_SPACE_HINT_DISCRETE = (
    '  - The agent uses a DISCRETE action space. Avoid rewards that assume continuous steering values.'
)
_ACTION_SPACE_HINT = (
    _ACTION_SPACE_HINT_CONTINUOUS if CONTINUOUS_ACTIONS else _ACTION_SPACE_HINT_DISCRETE
)


# fitness formula, computed from the config weights
_FITNESS_MAX = W_COMPLETION
_FITNESS_FORMULA_DESC = f"""\
=== HOW YOUR REWARD FUNCTION IS ACTUALLY GRADED ===
compute_reward() only shapes the per-step training signal. It is NOT the metric your candidate is ranked by. After training, the resulting policy is evaluated separately on 10 fixed held-out tracks and scored with a fitness formula that your reward function does not control directly:

    fitness = {W_COMPLETION:.2f} * completion
            - {W_LAP_TIME:.2f} * lap_time_norm
            - {W_OFF_TRACK:.2f} * off_track_frac
            - {W_SMOOTHNESS:.2f} * yaw_rate_norm

    completion      = mean fraction of track completed, across 10 eval tracks, in [0,1]
    lap_time_norm   = mean completed-lap time / {MAX_LAP_TIME_S:.1f}s (= 1.0 if no lap finished)
    off_track_frac  = fraction of steps with all 4 wheels off-road
    yaw_rate_norm   = mean |yaw rate| (rad/s) / {YAW_RATE_REF:.1f}

    Maximum possible fitness is {_FITNESS_MAX:.2f} (perfect completion, instant
    laps, never off-track, zero yaw rate). Real agents score well below this.

Your job is to shape PPO's learning signal so the trained policy scores as high as possible on THIS formula, not to make compute_reward()'s own return value large. A component you add (e.g. a contamination penalty) only matters if it helps PPO discover a policy that performs well on the criteria above.\
"""

# system context variant 1: info dict provided (USE_INFO_DICT = True)

_SYSTEM_CONTEXT_WITH_INFO = """\
You are an expert in reinforcement learning reward engineering for autonomous vehicle control. Your task is to write Python reward functions for a 2-D top-down car-racing environment built with Box2D and Gymnasium.

The complete source code for the environment physics and simulation is provided below for grounding. The pre-computed `info` dictionary (defined further below) is the easiest way to access ground-truth signals, but you are also free to reference constants, classes, or attributes from the source code directly when useful. For example a tyre constant such as car_dynamics_advanced.PACEJKA_D_LAT, or car_racing_advanced.TRACK_WIDTH. The modules car_dynamics_advanced and car_racing_advanced are already imported and available as global names inside your function, so you do not need to import them yourself.

{{env_source}}

{obs_vector_desc}

{action_space_desc}

=== INFO DICT (ground-truth signals, pre-computed for you) ===
info["v_forward"]          float   m/s in car body frame (+ = forward)
info["v_lateral"]          float   m/s in car body frame (+ = sliding right)
info["yaw_rate"]           float   rad/s  (+ = CCW / turning left)
info["steering_angle"]     float   radians, front wheels
info["speed_ms"]           float   total speed magnitude m/s
info["wheels_on_track"]    int     0-4 wheels touching tarmac
info["all_wheels_off"]     bool    True when ALL wheels are on grass/dirt
info["track_completion"]   float   monotonic progress [0,1], never decreases
info["progress_delta"]     float   track tiles advanced this step (>= 0)
info["steering_delta"]     float   {steering_delta_desc}
info["mean_contamination"] float   mean tyre dirt [0,1]

=== FUNCTION SIGNATURE (DO NOT CHANGE) ===
def compute_reward(
    obs:          np.ndarray,    # 28-float vector (see above)
    action,                      # see ACTION SPACE above
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    info:         dict,          # ground-truth signals (see above)
) -> tuple[float, dict]:
    # Returns (total_reward, components)
    # components: dict[str, float]: named reward terms for reflection logging.
    ...
    return total_reward, {{{{"component_name": value}}}}

=== CRITICAL RULES ===
  1. Return EXACTLY (float, dict). Do NOT return (obs, ...) or anything else.
  2. Every component value must be a plain Python float, not a numpy scalar.
  3. You may use numpy (as np), math, car_dynamics_advanced, and car_racing_advanced. Do NOT import anything else.
  4. Prefer info[] for runtime values; reference source-file constants directly only when you need something not already exposed in info[].
  5. base_reward already includes the -0.1/step time penalty; do NOT add it again.
  6. The episode does NOT terminate for going off-track during training. Off-track behaviour must be discouraged through the reward signal alone.
""".format(
    obs_vector_desc=_OBS_VECTOR_DESC,
    action_space_desc=_ACTION_SPACE_DESC,
    steering_delta_desc=_STEERING_DELTA_DESC,
)

# system context variant 2: no info dict provided (USE_INFO_DICT = False)

_SYSTEM_CONTEXT_NO_INFO = """\
You are an expert in reinforcement learning reward engineering for autonomous vehicle control. Your task is to write Python reward functions for a 2-D top-down car-racing environment built with Box2D and Gymnasium.

The complete source code for the environment physics and simulation is provided below. Read it carefully and use it directly: there is NO pre-computed info dictionary in this mode. Your reward function receives the raw `car` and `env` objects from the live simulation and must extract any signal it needs (speed, yaw rate, wheel contact, track progress, steering angle, etc.) directly from their attributes and methods, exactly as the environment's own code does. The modules car_dynamics_advanced and car_racing_advanced are already imported
and available as global names inside your function, so you do not need to import them yourself. You may reference any class, function, or constant defined in them (e.g. car_dynamics_advanced.PACEJKA_B_LAT, car_racing_advanced.TRACK_WIDTH).

{{env_source}}

{obs_vector_desc}

{action_space_desc}

=== FUNCTION SIGNATURE (DO NOT CHANGE) ===
def compute_reward(
    obs:          np.ndarray,    # 28-float vector (see above)
    action,                      # see ACTION SPACE above
    base_reward:  float,         # tile-visit reward from env (+tile/N per new tile, -0.1/step)
    car,                         # Car instance; see car_dynamics_advanced.py
    env,                         # CarRacingAdvanced instance; see car_racing_advanced.py
) -> tuple[float, dict]:
    # Returns (total_reward, components)
    # components: dict[str, float]: named reward terms for reflection logging.
    ...
    return total_reward, {{{{"component_name": value}}}}

=== CRITICAL RULES ===
  1. Return EXACTLY (float, dict). Do NOT return (obs, ...) or anything else.
  2. Every component value must be a plain Python float, not a numpy scalar.
  3. You may use numpy (as np), math, car_dynamics_advanced, and car_racing_advanced. Do NOT import anything else.
  4. Do NOT modify car or env; read only.
  5. base_reward already includes the -0.1/step time penalty; do NOT add it again.
  6. The episode does NOT terminate for going off-track during training. Off-track behaviour must be discouraged through the reward signal alone.
""".format(
    obs_vector_desc=_OBS_VECTOR_DESC,
    action_space_desc=_ACTION_SPACE_DESC,
)

# task description (includes the fitness formula, both variants)

_TASK_DESCRIPTION = f"""\
TASK: Train an agent to complete laps of a randomly generated circuit as fast as possible while staying on the road and driving smoothly.

DEFINITION OF SUCCESS (in order of importance):
  1. Maximise track completion (primary objective).
  2. Minimise lap time for completed laps.
  3. Avoid all-4-wheels-off-road situations (episode terminates early if this persists for 50 steps).
  4. Drive smoothly (low yaw rate, low steering oscillation).

{_FITNESS_FORMULA_DESC}

HINTS:
{_ACTION_SPACE_HINT}
  - Do not over-penalise: if penalties dominate, the agent learns to do nothing.
  - The episode does NOT terminate for going off-track during training; use the reward signal to discourage it.
"""

# format instructions

_FORMAT_INSTRUCTION_WITH_INFO = """\
OUTPUT FORMAT: Respond with ONE Python code block and nothing else. The block must define compute_reward with the exact signature above. Do not include explanations, markdown outside the code block, or multiple blocks.

```python
import numpy as np

def compute_reward(obs, action, base_reward, info):
    # your implementation here
    ...
    return total_reward, {\"component\": value}
```
"""

_FORMAT_INSTRUCTION_NO_INFO = """\
OUTPUT FORMAT: Respond with ONE Python code block and nothing else. The block must define compute_reward with the exact signature above. Do not include explanations, markdown outside the code block, or multiple blocks.

```python
import numpy as np

def compute_reward(obs, action, base_reward, car, env):
    # your implementation here
    ...
    return total_reward, {\"component\": value}
```
"""

# prompt templates (shared by both modes)

INITIAL_PROMPT_TEMPLATE = """\
{system_context}

{task_description}

{format_instruction}
"""

MUTATION_PROMPT_TEMPLATE = """\
{system_context}

{task_description}

=== BEST CANDIDATE FROM PREVIOUS GENERATION ===
{reflections}

=== MUTATION INSTRUCTIONS ===
Based on the reflection above, generate an IMPROVED reward function.

Calibrate the SIZE of your changes to how well the previous candidate actually performed (see its completion rate, lap time, off-track fraction, and yaw rate in the reflection above):
  - If performance is poor (low completion, frequent off-track, many DNFs): larger structural changes are likely needed. Consider adding, removing, or fundamentally re-balancing components, not just nudging coefficients.
  - If performance is already strong (high completion, little off-track time, smooth driving): prefer small, targeted parameter tuning over large rewrites. The function is likely already close to a good solution, and large changes risk regressing a policy that already works well.
A small, well-justified tweak is a completely valid response when the previous candidate performed well. Do not change things just to be different.

{format_instruction}
"""

def get_prompt_pieces() -> tuple[str, str, str]:
    """
    Return (system_context_template, task_description, format_instruction)
    for the currently configured mode (config.USE_INFO_DICT).
    The system_context_template still has an unfilled {env_source} placeholder.
    """
    if USE_INFO_DICT:
        return (_SYSTEM_CONTEXT_WITH_INFO, _TASK_DESCRIPTION,
                _FORMAT_INSTRUCTION_WITH_INFO)
    return (_SYSTEM_CONTEXT_NO_INFO, _TASK_DESCRIPTION,
            _FORMAT_INSTRUCTION_NO_INFO)
