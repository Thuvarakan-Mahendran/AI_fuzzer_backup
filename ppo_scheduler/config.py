"""
config.py – Central configuration for the PPO mutation-strategy scheduler.

All hyperparameters and state-layout constants are defined here.
No values are hard-coded in other modules.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

DEFAULT_ACTION_DIM: int = 14
"""Shared operator action-space size matching TOTAL_OPERATORS in operators.h."""

PPO_STATE_SCHEMA_VERSION: int = 2
"""Live 192-D PPO state schema version (DOC-1 enriched 4x16 history blocks)."""


@dataclasses.dataclass
class PPOConfig:
    """Validated PPO + state configuration.

    Design choices (not specified by the paper):
    - STATE_DIM = 192 with exact slice layout is our project-level contract.
    - ACTION_DIM defaults to 14 (matching live C mutator TOTAL_OPERATORS),
      configurable for unit tests (2 ≤ K ≤ 16).
    - GAMMA / GAE_LAMBDA / CLIP_EPSILON follow standard PPO recommendations.
    - ENABLE_KL_EARLY_STOPPING / TARGET_KL implement §IV-G early stopping.
    - Separate actor/critic learning rates for finer control.
    - LAMBDA_CRASH = 10.0 and LAMBDA_NOVELTY = 1.0 reflect the paper's
      conceptual reward formula weighting crash discoveries heavily.
    """

    # ---- State layout (§4 – fixed contract) --------------------------------
    STATE_DIM: int = 192
    """Total state dimension.  Must always equal 192."""

    STATE_SCHEMA_VERSION: int = PPO_STATE_SCHEMA_VERSION
    """State feature layout schema version (2 = DOC-1 enriched 4x16 blocks)."""

    # ---- Action space -------------------------------------------------------
    ACTION_DIM: int = DEFAULT_ACTION_DIM
    """Number of mutation strategies (K).  Must satisfy 2 ≤ K ≤ 16."""

    # ---- Discount and GAE ---------------------------------------------------
    GAMMA: float = 0.95
    """Discount factor γ.  Chosen following the paper (§16)."""

    GAE_LAMBDA: float = 0.95
    """GAE λ.  Same value as GAMMA per the paper's recommendation."""

    # ---- PPO clipping & KL early stopping -----------------------------------
    CLIP_EPSILON: float = 0.2
    """PPO clip parameter ε.  Standard value; kept at 0.2 per §17."""

    ENABLE_KL_EARLY_STOPPING: bool = True
    """Enable epoch-end approximate KL divergence early stopping (PPO-7)."""

    TARGET_KL: float = 0.02
    """Direct KL divergence stopping threshold per rollout update (PPO-7)."""

    # ---- Learning rates -----------------------------------------------------
    ACTOR_LR: float = 3e-4
    """Adam learning rate for the actor network."""

    CRITIC_LR: float = 1e-3
    """Adam learning rate for the critic network (larger to speed up value
    convergence relative to the policy)."""

    # ---- Rollout / update schedule -----------------------------------------
    ROLLOUT_LENGTH: int = 128
    """Number of environment steps per rollout before a PPO update."""

    PPO_EPOCHS: int = 10
    """Maximum number of gradient epochs over each completed rollout."""

    MINIBATCH_SIZE: int = 32
    """Size of each randomly shuffled minibatch within a PPO epoch."""

    # ---- Loss coefficients --------------------------------------------------
    VALUE_COEF: float = 0.5
    """Coefficient on the critic (value) loss term."""

    ENTROPY_COEF: float = 0.01
    """Coefficient on the entropy bonus; retained at 0.01 (PPO-9)."""

    MAX_GRAD_NORM: float = 0.5
    """Maximum gradient norm for gradient clipping."""

    # ---- Reward weights (used by mock environment) --------------------------
    LAMBDA_CRASH: float = 10.0
    """Weight on the crash-indicator term in the reward formula (§15)."""

    LAMBDA_NOVELTY: float = 1.0
    """Weight on the novelty-indicator term in the reward formula (§15)."""

    # ---- Coverage window (used by mock environment) -------------------------
    COVERAGE_WINDOW: int = 100
    """Rolling window length W for differential coverage bits (§5.2)."""

    # ---- Checkpointing & Misc -----------------------------------------------
    DEVICE: Optional[str] = None
    """Target device.  None = auto-detect (CUDA if available, else CPU)."""

    LOG_INTERVAL: int = 10
    """Log training statistics every this many rollout updates."""

    SEED: int = 42
    """Global random seed for reproducibility."""

    CHECKPOINT_DIR: str = "mock_checkpoints"
    """Directory for saving/loading mock-environment checkpoints (PPO-12)."""

    CHECKPOINT_INTERVAL_SECONDS: float = 300.0
    """Periodic live checkpoint save interval in seconds (PPO-11; default 5 min)."""

    CHECKPOINT_RETENTION_COUNT: int = 3
    """Number of periodic versioned checkpoints to retain per campaign (PPO-11)."""

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        """Raise ValueError for invalid hyperparameter combinations."""
        if self.STATE_DIM != 192:
            raise ValueError(f"STATE_DIM must be 192, got {self.STATE_DIM}")

        if self.STATE_SCHEMA_VERSION < 1:
            raise ValueError(
                f"STATE_SCHEMA_VERSION must be >= 1, got {self.STATE_SCHEMA_VERSION}"
            )

        if self.ACTION_DIM <= 1:
            raise ValueError(f"ACTION_DIM must be > 1, got {self.ACTION_DIM}")
        if self.ACTION_DIM > 16:
            raise ValueError(
                f"ACTION_DIM must be ≤ 16 (state layout reserves only 16 "
                f"operator slots), got {self.ACTION_DIM}"
            )

        if not (0 < self.GAMMA <= 1.0):
            raise ValueError(f"GAMMA must be in (0, 1], got {self.GAMMA}")
        if not (0.0 <= self.GAE_LAMBDA <= 1.0):
            raise ValueError(
                f"GAE_LAMBDA must be in [0, 1], got {self.GAE_LAMBDA}"
            )
        if self.CLIP_EPSILON <= 0:
            raise ValueError(
                f"CLIP_EPSILON must be > 0, got {self.CLIP_EPSILON}"
            )
        if self.TARGET_KL <= 0:
            raise ValueError(
                f"TARGET_KL must be > 0, got {self.TARGET_KL}"
            )
        if self.ENTROPY_COEF < 0:
            raise ValueError(
                f"ENTROPY_COEF must be >= 0, got {self.ENTROPY_COEF}"
            )
        if self.ROLLOUT_LENGTH <= 0:
            raise ValueError(
                f"ROLLOUT_LENGTH must be > 0, got {self.ROLLOUT_LENGTH}"
            )
        if self.PPO_EPOCHS <= 0:
            raise ValueError(
                f"PPO_EPOCHS must be > 0, got {self.PPO_EPOCHS}"
            )
        if self.MINIBATCH_SIZE <= 0:
            raise ValueError(
                f"MINIBATCH_SIZE must be > 0, got {self.MINIBATCH_SIZE}"
            )
        if self.CHECKPOINT_INTERVAL_SECONDS <= 0:
            raise ValueError(
                f"CHECKPOINT_INTERVAL_SECONDS must be > 0, got {self.CHECKPOINT_INTERVAL_SECONDS}"
            )
        if self.CHECKPOINT_RETENTION_COUNT < 1:
            raise ValueError(
                f"CHECKPOINT_RETENTION_COUNT must be >= 1, got {self.CHECKPOINT_RETENTION_COUNT}"
            )

    def resolve_device(self) -> str:
        """Return the device string to use (auto-detects CUDA)."""
        import torch

        if self.DEVICE is not None:
            return self.DEVICE
        return "cuda" if torch.cuda.is_available() else "cpu"
