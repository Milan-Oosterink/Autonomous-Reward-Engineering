"""
Configuration file for the EUREKA loop. All hyperparameters and paths are set here.
"""
from __future__ import annotations
import os

# ---------- LLM ----------
# set the env variable before running:  export GEMINI_API_KEY="..."
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
# model to use for reward-function generation, passed directly to google-genai
GEMINI_MODEL = "gemini-2.5-flash"
# sampling temperature for reward-function generation
LLM_TEMPERATURE = 0.9
# max candidates to request from the LLM in a single API call (8 for 2.5 flash)
MAX_CANDIDATES_PER_REQUEST = 8
# whether the LLM gets an info dictionary with some precomputed environment information
# this info dict has been fully implemented and experimented with, but was not used in
# the paper due to time constraints
USE_INFO_DICT = False

# ----- Reward Reflection loop -----
# number of reward reflection loop generations
# internally called cycles to disambiguate from LLM generations
N_CYCLES = 5
# population size per cycle
K = 16

# ----- Training (per candidate) -----
# (approximate) number of total training steps per candidate (all envs combined)
# the actual number of steps has to be a multiple of N_ENVS * N_STEPS, so it will
# be rounded to the nearest multiple
TRAINING_STEPS = 1_500_000
# number of parallel environments
# actual hardware parallelism through the multiprocessing package
N_ENVS = 64
# number of steps per training environment; how long an agent spends on a
# given generated track
N_STEPS = 1000

# ----- PPO Hyperparameters -----
# mostly defaults from stable-baselines3, apart from entropy and batch size
# more info in the paper
PPO_LR = 3e-4
PPO_BATCH = 256
PPO_EPOCHS = 10
PPO_GAMMA = 0.99
PPO_GAE = 0.95
PPO_CLIP = 0.2
PPO_ENT = 0.01

# Generalized State-Dependent Exploration (gSDE).
# only used during testing for the continuous action space
PPO_SDE_SAMPLE_FREQ = 4

# ----- Evaluation -----
# fixed track seeds used for evaluation
EVAL_SEEDS = [0, 7, 13, 42, 99, 137, 256, 512, 777, 999]
# maximum number of steps per eval episode
MAX_EVAL_STEPS = 2000
# fraction of track needed to count as a completed lap
LAP_COMPLETE_PCT = 0.95
# how long the agent is allowed to be off-track with all wheels before the 
# evaluation episode is terminated
OFF_TRACK_TERMINATE_STEPS = 50  # ~0.6 s at 50 FPS
# whether to run intermediate evaluation checkpoints during training
# used for the pilot run in the paper
# evaluation fractions can be changed in the PeriodicEvalCallback class in loop.py
INTERMEDIATE_EVAL = False

# ----- Fitness function weights -----
W_COMPLETION = 1.00
W_LAP_TIME = 0.50
W_OFF_TRACK = 0.30
W_SMOOTHNESS = 0.20
# reference values for observation normalisation
# worst-case lap time
MAX_LAP_TIME_S = MAX_EVAL_STEPS / 50.0
# yaw rate usually does not exceed this
YAW_RATE_REF = 2.0

# ----- Environment -----
ENV_ID = "CarRacingAdvanced-v0"
ENV_ENTRY_POINT = "car_racing_advanced:CarRacingAdvanced"
FPS = 50
# can be used to switch to a continuous action space
# has been experimented with, but was not used in the paper due to time constraints
CONTINUOUS_ACTIONS = False

# ----- Paths -----
# general results directory; also where the generated reward functions
# and checkpoint are saved
RESULTS_DIR = "eureka_results"
# dynamically written before each training run
ACTIVE_REWARD_FILE = "_active_reward_fn.py"
# where evaluation videos are saved
VIDEO_DIR = "eureka_results/videos"
# where evaluation logs are saved
LOG_DIR = "eureka_results/logs"
# where the saved PPO weights (.zip) are stored per candidate
MODEL_DIR = "eureka_results/models"
# where the full text of every prompt sent to the LLM is saved
PROMPT_LOG_DIR = "eureka_results/prompts"
