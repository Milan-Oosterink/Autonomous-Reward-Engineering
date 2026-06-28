"""
Builds textual reflection reports for the LLM from CandidateResults.
"""
from __future__ import annotations

import numpy as np

from eureka.evaluator import CandidateResult, EpisodeResult
from eureka.config import MAX_LAP_TIME_S, YAW_RATE_REF


def build_reflection(c: CandidateResult) -> str:
    """
    Build a plaintext reflection for one candidate
    """
    lines: list[str] = []
    w = lines.append

    w(f"=== Candidate {c.candidate_id} | fitness = {c.fitness:+.4f} ===")
    w("")

    # overall performance summary
    w("PERFORMANCE SUMMARY")
    w(f"  Track completion  : {c.mean_completion*100:.1f}%  "
      f"({c.n_laps_completed}/{len(c.episode_results)} laps fully completed)")
    if c.mean_lap_time_s is not None:
        w(f"  Mean lap time     : {c.mean_lap_time_s:.1f}s  "
          f"(best possible ≈ {_est_min_lap(c):.1f}s)")
    else:
        w("  Mean lap time     : - (no lap completed)")
    w(f"  Off-track fraction: {c.off_track_frac*100:.1f}% of steps "
      f"(all 4 wheels off road)")
    w(f"  Mean forward speed: {_mean_speed(c):.1f} m/s  "
      f"({_mean_speed(c)*3.6:.1f} km/h)")
    w(f"  Mean |yaw rate|   : {c.mean_yaw_rate:.3f} rad/s  "
      f"(ref = {YAW_RATE_REF} rad/s)")

    # detail per episode
    w("")
    w("PER-TRACK BREAKDOWN  (seed | steps | completion | lap_time | off_frac)")
    for e in c.episode_results:
        lap_str = f"{e.lap_time_s:.1f}s" if e.lap_time_s else "DNF"
        off_pct = e.off_track_steps / max(e.steps, 1) * 100
        w(f"  seed={e.seed:<5d}  {e.steps:>5d} steps  "
          f"  {e.completion*100:>5.1f}%  {lap_str:>7}  {off_pct:>5.1f}% off")

    # reward component analysis
    w("")
    w("REWARD COMPONENT STATISTICS  (mean ± std per step, averaged across seeds)")
    comp_agg = _aggregate_components_across_episodes(c.episode_results)
    if comp_agg:
        for name, (mean, std) in sorted(comp_agg.items()):
            w(f"  {name:<30s}: {mean:+.4f} ± {std:.4f}")
    else:
        w("  (no component data)")

    return "\n".join(lines)


def build_elite_summary(candidates: list[CandidateResult]) -> str:
    lines = ["GENERATION RANKING"]
    for rank, c in enumerate(
        sorted(candidates, key=lambda x: x.fitness, reverse=True), 1
    ):
        lap = f"{c.mean_lap_time_s:.1f}s" if c.mean_lap_time_s else "DNF"
        lines.append(
            f"  #{rank}  cand={c.candidate_id}  "
            f"fitness={c.fitness:+.4f}  "
            f"completion={c.mean_completion*100:.0f}%  "
            f"lap={lap}  "
            f"off={c.off_track_frac*100:.1f}%"
        )
    return "\n".join(lines)


# helpers

def _mean_speed(c: CandidateResult) -> float:
    speeds = [e.mean_speed_ms for e in c.episode_results]
    return float(np.mean(speeds)) if speeds else 0.0

def _est_min_lap(c: CandidateResult) -> float:
    # not very accurate
    spd = _mean_speed(c) * 1.5
    if spd < 1.0:
        return MAX_LAP_TIME_S
    return c.mean_completion * MAX_LAP_TIME_S / max(spd / 5.0, 1.0)


def _aggregate_components_across_episodes(
    episodes: list[EpisodeResult],
) -> dict[str, tuple[float, float]]:
    all_means: dict[str, list[float]] = {}
    for ep in episodes:
        for name, val in ep.component_means.items():
            all_means.setdefault(name, []).append(val)
    return {
        name: (float(np.mean(vals)), float(np.mean(
            [ep.component_stds.get(name, 0.0) for ep in episodes]
        )))
        for name, vals in all_means.items()
    }
