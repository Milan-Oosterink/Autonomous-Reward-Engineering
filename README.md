# Autonomous Reward Engineering for 2D Vehicle Control

### An Evolutionary Approach Using Large Language Models

Accompanying code for the paper _"Autonomous Reward Engineering for 2D Vehicle
Control: An Evolutionary Approach Using Large Language Models"_ created by Milan Oosterink, submitted to
TScIT 45, University of Twente, 2026.

---

## Overview

This repository implements an Eureka-style evolutionary reward engineering
framework in which a Large Language Model (LLM) iteratively generates,
evaluates, and refines reward functions for a reinforcement learning agent in a
custom 2D car racing environment. The raw physics source code of the environment
is provided to the LLM as context, allowing it to reason about vehicle dynamics
when designing reward functions.

The framework is compared against a human-engineered baseline and a zero-shot
LLM baseline (the best reward function from the first generation, without any
iterative refinement), and evaluated under both in-distribution and
out-of-distribution conditions.

---

## Repository Structure

```
.
├── car_racing_advanced.py      # Custom Gymnasium environment (main)
├── car_dynamics_advanced.py    # Pacejka tyre model, weight transfer, contamination
├── car_racing_advanced_ood.py  # OOD environment variant
├── car_dynamics_ood.py         # OOD physics (reduced grip)
├── reward_baseline.py          # Human-engineered baseline reward function
├── run_eureka.py               # Main entry point: runs the full reward loop
├── train_baseline.py           # Trains a single agent on a given reward function
├── test_ood.py                 # Evaluates a trained model under OOD conditions
├── requirements.txt
└── eureka/
    ├── config.py               # All tunable parameters (edit this before running)
    ├── prompts.py              # All LLM prompt templates
    ├── loop.py                 # EurekaLoop: orchestrates training + reflection + mutation
    ├── llm_client.py           # Gemini API client with infinite retry
    ├── reward_wrapper.py       # Gymnasium wrapper that applies LLM reward functions
    ├── evaluator.py            # Evaluation harness + fitness computation
    ├── reflection.py           # Builds the reflection report from evaluation results
    └── llm_client.py           # Gemini API wrapper
```

---

## Requirements

- Python 3.10 or later
- A [Google AI Studio](https://aistudio.google.com/) API key for Gemini 2.5 Flash

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## Configuration

All parameters are in `eureka/config.py`. Key settings to review before running:

| Parameter            | Default                              | Description                                                                         |
| -------------------- | ------------------------------------ | ----------------------------------------------------------------------------------- |
| `GEMINI_API_KEY`     | env var                              | Set via `GEMINI_API_KEY` environment variable                                       |
| `N_CYCLES`           | `5`                                  | Number of generate → train → reflect → mutate cycles                                |
| `K`                  | `16`                                 | Candidate reward functions requested per cycle                                      |
| `TRAINING_STEPS`     | `1_500_000`                          | Environment steps per candidate                                                     |
| `N_ENVS`             | `64`                                 | Parallel training environments                                                      |
| `N_STEPS`            | `1_000`                              | PPO rollout length per environment                                                  |
| `USE_INFO_DICT`      | `False`                              | If `True`, LLM receives a pre-computed info dict instead of raw `car`/`env` objects |
| `CONTINUOUS_ACTIONS` | `False`                              | If `True`, uses continuous `[steer, gas, brake]` action space                       |
| `INTERMEDIATE_EVAL`  | `True`                               | Evaluate at 20/40/60/80/100% of training budget                                     |
| `EVAL_SEEDS`         | `[0,7,13,42,99,137,256,512,777,999]` | Fixed seeds for evaluation tracks                                                   |

> **Reproducing the paper:** the default values in `config.py` are the same as used in the main experiment in the paper, so they do not need to be changed.

---

## Reproducing the Paper's Experiments

### 1. Set your API key

```bash
# Linux / macOS
export GEMINI_API_KEY="your-key-here"

# Windows CMD
set GEMINI_API_KEY=your-key-here

# Windows PowerShell
$env:GEMINI_API_KEY="your-key-here"
```

### 2. Run the evolutionary reward loop

This reproduces the main experiment: 5 generations, 16 candidates each,
1.5M training steps per candidate, 64 parallel environments.

```bash
python run_eureka.py
```

Results are written to `eureka_results/`:

```
eureka_results/
    checkpoint.json              # Resumable state (saved after each cycle)
    prompts/                     # Full text of every prompt sent to the LLM
    logs/                        # Per-candidate evaluation logs
    models/                      # Saved PPO model weights (.zip)
    videos/                      # Evaluation rollout recordings
```

To resume an interrupted run:

```bash
python run_eureka.py --resume eureka_results/checkpoint.json
```

To do a quick end-to-end test of the pipeline before committing to a full run:

```bash
python run_eureka.py --dry-run
```

This runs 1 cycle with 1 candidate and 10,000 training steps.

### 3. Train the human-engineered baseline

```bash
python train_baseline.py --reward-file human_reward.py
```

This uses the same training configuration as the evolutionary loop and produces
the same intermediate evaluation logs and videos. The output model is saved to
`eureka_results/baseline/baseline.zip`.

### 4. Evaluate a trained model under OOD conditions

Replace the model path with whichever `.zip` file you want to evaluate:

```bash
# Evaluate the evolved best (from the paper):
python test_ood.py --model eureka_results/models/cycle04_cand31_fit+0.5866.zip

# Evaluate the human baseline:
python test_ood.py --model eureka_results/baseline/baseline_fit-0.1565.zip

# Evaluate the zero-shot candidate (best of generation 1):
python test_ood.py --model eureka_results/models/cycle01_cand03_fit+0.4656.zip
```

OOD results are saved to `eureka_results/ood/<model_name>/`.

---

## Key CLI Options

### `run_eureka.py`

| Flag                     | Description                                           |
| ------------------------ | ----------------------------------------------------- |
| `--cycles N`             | Number of evolutionary cycles                         |
| `--candidates N`         | Candidates requested per cycle (K)                    |
| `--steps N`              | Training steps per candidate                          |
| `--no-video`             | Disable video recording (faster)                      |
| `--no-intermediate-eval` | Only evaluate at 100% of training budget              |
| `--resume PATH`          | Resume from a checkpoint file                         |
| `--dry-run`              | Quick pipeline test (1 cycle, 1 candidate, 10k steps) |
| `--verbose`              | Enable debug logging                                  |

### `train_baseline.py`

| Flag                 | Description                                           |
| -------------------- | ----------------------------------------------------- |
| `--reward-file PATH` | Path to a `.py` file containing `compute_reward(...)` |
| `--out-dir PATH`     | Output directory for logs, model, and videos          |
| `--steps N`          | Override training steps                               |

### `test_ood.py`

| Flag             | Description                         |
| ---------------- | ----------------------------------- |
| `--model PATH`   | Path to a trained `.zip` model file |
| `--out-dir PATH` | Output directory for OOD results    |

---

## Writing a Custom Reward Function

Reward functions must define a `compute_reward` function with the following
signature (when `USE_INFO_DICT = False`, the default):

```python
import numpy as np

def compute_reward(
    obs:         np.ndarray,  # 28-float observation vector
    action:      int,         # discrete: 0=idle 1=right 2=left 3=gas 4=brake
    base_reward: float,       # tile-visit reward from the environment
    car,                      # Car object (see car_dynamics_advanced.py)
    env,                      # CarRacingAdvanced instance
) -> tuple[float, dict]:
    # Return (total_reward, components)
    # components: named dict of reward terms, used for reflection logging
    speed = max(0.0, float(car.hull.GetWorldVector((0,1))[1]))
    return base_reward + speed * 0.01, {"speed": speed * 0.01}
```

If `USE_INFO_DICT = True` in `config.py`, the signature is instead:

```python
def compute_reward(obs, action, base_reward, info: dict) -> tuple[float, dict]:
```

where `info` contains pre-computed values: `v_forward`, `v_lateral`,
`yaw_rate`, `wheels_on_track`, `all_wheels_off`, `progress_delta`,
`steering_delta`, `mean_contamination`, and others.

Note that, though fully implemented and supported, use of the info dictionary has not been tested thouroughly and is not used in the paper, but remains in the codebase for potential future work.

---

## Environment Details

The custom environment extends CarRacing-v3 with:

- **Pacejka Magic Formula tyre model** - lateral and longitudinal tyre forces
  as a function of slip ratio and slip angle
- **Dynamic weight transfer** - load redistribution across tyres during
  acceleration, braking, and cornering
- **Tyre contamination** - friction reduction upon returning to the track after
  driving on grass, recovering gradually over time
- **Vector observation space** - 28-dimensional vector (16 distance sensor
  readings + 12 telemetry scalars) replacing the default 96×96 pixel image
- **Physics sub-stepping** - Box2D world stepped at 200 Hz within each 50 Hz
  control step for numerical stability

The **OOD environment** (`car_racing_advanced_ood.py`) reduces the on-track
friction coefficient from 0.75 to 0.50, giving 33% less lateral and
longitudinal grip.

---

## Fitness Score

All agents are ranked by a scalar fitness score computed after evaluation on
10 fixed held-out tracks:

```
F = 1.00 × completion
  − 0.50 × lap_time_norm
  − 0.30 × off_track_frac
  − 0.20 × yaw_rate_norm
```

- `completion` - mean fraction of track completed (1.0 = full lap)
- `lap_time_norm` - mean lap time / 20.0 s (1.0 if no lap completed)
- `off_track_frac` - fraction of steps with all 4 wheels off the road
- `yaw_rate_norm` - mean |yaw rate| / 2.0 rad s⁻¹

Maximum achievable fitness is **1.00**. Weights and reference values can be
adjusted in `eureka/config.py`.

---

## Paper Results

| Agent                         | Fitness | Completion | Laps | Off-track |
| ----------------------------- | ------- | ---------- | ---- | --------- |
| Human baseline                | −0.157  | 44.6%      | 0/10 | 15.5%     |
| Zero-shot LLM (Gen 1, Cand 3) | +0.466  | 77.5%      | 5/10 | 0.0%      |
| Evolved LLM (Gen 4, Cand 31)  | +0.587  | 95.6%      | 8/10 | 0.0%      |

OOD evaluation (grip −33%):

| Agent          | OOD Fitness | OOD Completion | Δ Fitness |
| -------------- | ----------- | -------------- | --------- |
| Human baseline | −0.198      | 39.0% (0/10)   | −0.041    |
| Zero-shot LLM  | +0.158      | 59.0% (2/10)   | −0.307    |
| Evolved LLM    | +0.577      | 94.5% (7/10)   | −0.010    |

---

## License

This codebase was developed for academic research purposes as part of a
TCS Research Project at the University of Twente. The environment is based on
CarRacing-v3 from the Gymnasium library (MIT License). See individual file
headers for attributions.
