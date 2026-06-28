"""
Entry point for the EUREKA loop.

Usage
    # Full run with defaults from eureka/config.py
    python run_eureka.py

    # Override any config values on the command line
    python run_eureka.py --cycles 3 --candidates 2 --steps 200000

    # Resume from a previous checkpoint
    python run_eureka.py --resume eureka_results/checkpoint.json

    # Dry-run: test the pipeline with one candidate, 10k steps, no video
    python run_eureka.py --dry-run

Environment
    Set your Gemini API key before running:
        export GEMINI_API_KEY="your-key-here"   (Linux / macOS)
        set GEMINI_API_KEY=your-key-here        (Windows CMD)
        $env:GEMINI_API_KEY="your-key-here"     (Windows PowerShell)
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

# logging setup
def _setup_logging(log_dir: str, verbose: bool) -> None:
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"eureka_{int(time.time())}.log")
    level = logging.DEBUG if verbose else logging.INFO
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_path, encoding="utf-8"),
    ]
    logging.basicConfig(
        level = level,
        format = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt = "%H:%M:%S",
        handlers = handlers,
    )
    logging.getLogger("stable_baselines3").setLevel(logging.WARNING)
    logging.getLogger("gymnasium").setLevel(logging.WARNING)

# all cli options
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="EUREKA LLM reward-optimisation loop for CarRacingAdvanced."
    )
    p.add_argument("--cycles", type=int, default=None,
                   help="Override N_CYCLES from config")
    p.add_argument("--candidates", type=int, default=None,
                   help="Override K (candidates per cycle) from config")
    p.add_argument("--steps", type=int, default=None,
                   help="Override TRAINING_STEPS per candidate")
    p.add_argument("--no-video", action="store_true",
                   help="Disable video recording (faster)")
    p.add_argument("--no-intermediate-eval", action="store_true",
                   help="Skip 20/40/60/80%% checkpoints; only final eval runs")
    p.add_argument("--resume", type=str, default=None,
                   help="Path to checkpoint.json to resume from")
    p.add_argument("--dry-run", action="store_true",
                   help="Quick smoke test: 1 cycle, 1 candidate, 10k steps")
    p.add_argument("--verbose", action="store_true",
                   help="Enable DEBUG logging")
    return p.parse_args()

def _apply_overrides(args: argparse.Namespace) -> None:
    """Mutate eureka.config at module level to apply CLI overrides."""
    import eureka.config as cfg

    if args.dry_run:
        cfg.N_CYCLES = 1
        cfg.K = 1
        cfg.TRAINING_STEPS = 10_000
        cfg.N_ENVS = 2
        logging.info("DRY-RUN mode: 1 cycle, 1 candidate, 10k steps, 2 envs")

    if args.cycles : cfg.N_CYCLES  = args.cycles
    if args.candidates : cfg.K = args.candidates
    if args.steps : cfg.TRAINING_STEPS = args.steps
    if args.no_intermediate_eval : cfg.INTERMEDIATE_EVAL = False


# I like the name pre-flight checks
def _preflight_checks() -> None:
    import eureka.config as cfg

    # API key
    if not cfg.GEMINI_API_KEY:
        sys.exit(
            "\n[ERROR] GEMINI_API_KEY is not set.\n"
        )

    # environment files
    for fname in ("car_racing_advanced.py", "car_dynamics_advanced.py"):
        if not os.path.isfile(fname):
            sys.exit(f"\n[ERROR] Required file not found: {fname}\n"
                     "Run this script from the directory containing those files.\n")

    # config
    logging.info("Preflight OK, %d cycles * %d candidates (1 carried-over best + %d new)",
                 cfg.N_CYCLES, cfg.K, cfg.K - 1)
    logging.info("Intermediate eval: %s",
                 "enabled (20/40/60/80/100%%)" if cfg.INTERMEDIATE_EVAL
                 else "disabled (100%% only)")
    logging.info("Training budget: %d steps per candidate",
                 cfg.TRAINING_STEPS)
    logging.info("Eval seeds: %s", cfg.EVAL_SEEDS)
    logging.info("Model: %s", cfg.GEMINI_MODEL)


# summary printer
def _print_final_summary(best, history) -> None:
    from eureka.reflection import build_reflection

    sep = "═" * 64
    print(f"\n{sep}")
    print(" EUREKA COMPLETE")
    print(sep)
    print(f"  Best candidate : #{best.candidate_id}")
    print(f"  Best fitness   : {best.fitness:+.4f}")
    print(f"  Completion     : {best.mean_completion*100:.1f}%")
    if best.mean_lap_time_s:
        print(f"  Lap time       : {best.mean_lap_time_s:.1f}s")
    else:
        print( "  Lap time       : DNF")
    print(f"  Off-track frac : {best.off_track_frac*100:.1f}%")

    print(f"\n  Fitness progression across cycles:")
    for record in history:
        print(f"    Cycle {record.cycle:>2d}, best fitness = {record.best_fitness:+.4f}")

    print(f"\n  Best reward function saved to:")
    print(f"    eureka_results/  (look for cycle*_best_fit*.py files)")

    print(f"\n  Full reflection for best candidate:")
    print()
    for line in build_reflection(best).splitlines():
        print("    " + line)
    print(sep + "\n")


# main loop
def main() -> None:
    args = _parse_args()

    # config must be imported after arg parsing so overrides take effect
    from eureka.config import LOG_DIR, RESULTS_DIR
    _setup_logging(LOG_DIR, args.verbose)
    _apply_overrides(args)

    _preflight_checks()

    logging.info("Output directory: %s/", RESULTS_DIR)

    from eureka.loop import EurekaLoop, NoValidCandidatesError
    loop = EurekaLoop(
        record_videos = not args.no_video,
        resume_from   = args.resume,
    )

    t_start = time.time()
    try:
        best = loop.run()
    except KeyboardInterrupt:
        logging.warning("Interrupted by user, saving checkpoint …")
        if loop.history:
            loop._save_checkpoint(loop.history[-1].cycle)
        sys.exit(0)
    except NoValidCandidatesError as exc:
        logging.error("FATAL: %s", exc)
        if loop.history:
            loop._save_checkpoint(loop.history[-1].cycle)
            logging.info("Checkpoint saved for the cycles completed so far.")
        sys.exit(
            "\n[STOPPED] The LLM produced zero usable reward functions in a "
            "generation step. No fallback reward function is used by design, "
            "so the run cannot continue.\n"
            "Check the prompt log under eureka_results/prompts/ for the exact "
            "request, and the console output above for why each response was "
            "rejected (parse failure vs. validation failure).\n"
        )

    elapsed = time.time() - t_start
    logging.info("Total wall time: %.0f minutes", elapsed / 60)

    _print_final_summary(best, loop.history)

if __name__ == "__main__":
    main()
