import numpy as np
 
_prev_action = [0]
 
def compute_reward(obs, action, base_reward, car, env):
    forward = car.hull.GetWorldVector((0, 1))
    velocity = car.hull.linearVelocity
    v_fwd = float(forward[0] * velocity[0] + forward[1] * velocity[1])
    speed_reward = float(np.clip(v_fwd / 80.0, 0.0, 1.0)) * 0.05
 
    wheels_off = sum(1 for w in car.wheels if len(w.tiles) == 0)
    off_track_penalty = wheels_off * 0.05
 
    jitter_penalty = abs(int(action) - int(_prev_action[0])) * 0.01
    _prev_action[0] = action
 
    total_reward = base_reward + speed_reward - off_track_penalty - jitter_penalty
 
    return total_reward, {
        "base": base_reward,
        "speed": speed_reward,
        "off_track": -off_track_penalty,
        "jitter": -jitter_penalty,
    }
 
