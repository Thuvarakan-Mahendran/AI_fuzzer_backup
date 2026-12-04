"""
reward.py – Reward computation for the DL Seed Optimizer.

Reward formula (matches adaptive-fuzzer/c_mutator/aggregator.c):

    R = norm_cov + LAMBDA_CRASH * I_crash + LAMBDA_NOVELTY * I_novel

Where:
    norm_cov  = delta_coverage_bits / log(e + total_execs)
    I_crash   = 1 if new crash found, else 0
    I_novel   = 1 if delta_coverage > 0, else 0

Weights:
    LAMBDA_CRASH   = 10.0  (matches aggregator.c line 22)
    LAMBDA_NOVELTY =  1.0  (matches aggregator.c line 23)

This module computes rewards in Python independently of the C aggregator.
It uses identical coefficients for cross-module consistency.
"""

from __future__ import annotations

import math
from typing import Optional

# Reward coefficients — MUST match aggregator.c and ppo_scheduler/config.py
LAMBDA_CRASH: float = 10.0
LAMBDA_NOVELTY: float = 1.0

# REW-1: Paper Eq. 1 default (False: unnormalized delta_cov) vs time-decay (True)
USE_TIME_DECAY: bool = False


def compute_dl_reward(
    prev_total_edges: int,
    curr_total_edges: int,
    prev_crashes: int,
    curr_crashes: int,
    total_execs: int,
    use_time_decay: Optional[bool] = None,
    found_new_bug: int = 0,
    reward_mode: str = "crash_only",
) -> float:
    """Compute seed-level reward after one fuzzing round.

    When `reward_mode == 'crash_only'` (default, paper-aligned):
        R = norm_cov + LAMBDA_CRASH * I_crash + LAMBDA_NOVELTY * I_novel
    When `reward_mode == 'generalized_fault'` (ENV-3):
        I_fault = 1.0 if (curr_crashes > prev_crashes or found_new_bug > 0) else 0.0
        R = norm_cov + LAMBDA_CRASH * I_fault + LAMBDA_NOVELTY * I_novel
    """
    if total_execs < 0:
        raise ValueError(f"total_execs must be >= 0, got {total_execs}")
    if reward_mode not in ("crash_only", "generalized_fault"):
        raise ValueError(
            f"reward_mode must be 'crash_only' or 'generalized_fault', got {reward_mode!r}"
        )

    delta_cov = max(0, curr_total_edges - prev_total_edges)

    # REW-1: Log-normalization (time decay) vs raw coverage delta (Paper Eq. 1)
    decay_flag = USE_TIME_DECAY if use_time_decay is None else use_time_decay
    if decay_flag:
        norm_cov: float = delta_cov / math.log(math.e + total_execs)
    else:
        norm_cov = float(delta_cov)

    has_crash = curr_crashes > prev_crashes
    has_bug = int(found_new_bug) > 0
    if reward_mode == "generalized_fault":
        i_fault: float = 1.0 if (has_crash or has_bug) else 0.0
    else:
        i_fault = 1.0 if has_crash else 0.0
    i_novel: float = 1.0 if delta_cov > 0 else 0.0

    return norm_cov + LAMBDA_CRASH * i_fault + LAMBDA_NOVELTY * i_novel


def compute_dl_reward_from_snapshot(
    prev_snapshot: dict,
    curr_snapshot: dict,
    total_execs: int,
    use_time_decay: Optional[bool] = None,
) -> float:
    """Convenience wrapper accepting snapshot dicts.

    Snapshot dict keys: 'total_edges' (int), 'crashes' (int).

    Args:
        prev_snapshot: State before fuzzing (keys: 'total_edges', 'crashes').
        curr_snapshot: State after fuzzing (keys: 'total_edges', 'crashes').
        total_execs:   Total campaign execution count.
        use_time_decay: Optional time decay flag.

    Returns:
        Scalar reward float.
    """
    return compute_dl_reward(
        prev_total_edges=int(prev_snapshot["total_edges"]),
        curr_total_edges=int(curr_snapshot["total_edges"]),
        prev_crashes=int(prev_snapshot["crashes"]),
        curr_crashes=int(curr_snapshot["crashes"]),
        total_execs=int(total_execs),
        use_time_decay=use_time_decay,
    )


def normalize_reward(reward: float, running_mean: float, running_std: float,
                     epsilon: float = 1e-8) -> float:
    """Optionally normalize a reward using running statistics.

    Not used by default but provided for experimentation.

    Args:
        reward:       Raw reward value.
        running_mean: Exponential moving average of reward.
        running_std:  Exponential moving standard deviation.
        epsilon:      Numerical stability term.

    Returns:
        Normalized reward: (reward - mean) / (std + epsilon).
    """
    return (reward - running_mean) / (running_std + epsilon)
