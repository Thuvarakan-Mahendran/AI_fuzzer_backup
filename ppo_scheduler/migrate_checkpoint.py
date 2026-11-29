#!/usr/bin/env python3
"""
migrate_checkpoint.py – Trusted one-time legacy v1 -> v2 PPO checkpoint migrator (PPO-10 Step 7).

Usage:
    python3 -m ppo_scheduler.migrate_checkpoint \
        --input legacy_v1.pt \
        --output migrated_v2.pt \
        --environment mock

Security notice:
    ONLY run this tool on trusted checkpoints created by this project.
    Normal runtime loading in PPOAgent.load() strictly enforces `weights_only=True`.
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict

import numpy as np
import torch

from ppo_scheduler.agent import (
    CHECKPOINT_VERSION,
    VALID_ENVIRONMENTS,
    _validate_and_decode_normalizer,
)
from ppo_scheduler.config import PPO_STATE_SCHEMA_VERSION
from ppo_scheduler.state_preprocessor import StatePreprocessor


def _sanitize_primitives(raw_cfg: Dict[str, Any]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    for k, v in raw_cfg.items():
        if isinstance(v, np.generic):
            v = v.item()
        if not isinstance(v, (int, float, bool, str, type(None))):
            raise TypeError(f"Unsupported legacy config value type for '{k}': {type(v)}")
        clean[str(k)] = v
    return clean


def migrate_legacy_checkpoint(
    input_path: str,
    output_path: str,
    environment: str,
    state_schema_version: int = PPO_STATE_SCHEMA_VERSION,
) -> Dict[str, Any]:
    """Migrate a trusted v1 PPO checkpoint to weights_only=True v2 format."""
    if environment not in VALID_ENVIRONMENTS:
        raise ValueError(f"environment must be one of {VALID_ENVIRONMENTS}, got {environment!r}")

    abs_in = os.path.abspath(input_path)
    abs_out = os.path.abspath(output_path)
    if abs_in == abs_out:
        raise ValueError("output_path must differ from input_path to protect the original file.")
    if not os.path.isfile(abs_in):
        raise FileNotFoundError(f"Legacy checkpoint not found: {abs_in}")

    legacy = torch.load(abs_in, map_location="cpu", weights_only=False)
    if not isinstance(legacy, dict):
        raise ValueError(f"Legacy checkpoint must be a dict, got {type(legacy)}")

    norm_raw = legacy.get("normalizer")
    if not isinstance(norm_raw, dict):
        raise ValueError("Legacy checkpoint missing 'normalizer' dict.")

    mean_arr = np.asarray(norm_raw["mean"], dtype=np.float64).copy()
    m2_arr   = np.asarray(norm_raw["M2"],   dtype=np.float64).copy()
    n_val    = int(norm_raw["n"].item() if isinstance(norm_raw["n"], np.generic) else norm_raw["n"])
    dim_val  = int(norm_raw["dim"].item() if isinstance(norm_raw["dim"], np.generic) else norm_raw["dim"])

    encoded_norm = {
        "n":    n_val,
        "dim":  dim_val,
        "mean": torch.from_numpy(mean_arr),
        "M2":   torch.from_numpy(m2_arr),
    }

    step_val = int(legacy.get("step", 0))
    ppo_epochs_cfg = int(legacy.get("config", {}).get("PPO_EPOCHS", 10))
    global_ep = int(legacy.get("global_epoch", step_val * ppo_epochs_cfg))

    migrated = {
        "checkpoint_version":   CHECKPOINT_VERSION,
        "version":              CHECKPOINT_VERSION,
        "state_schema_version": int(state_schema_version),
        "environment":          str(environment),
        "state_dim":            int(legacy["state_dim"]),
        "action_dim":           int(legacy["action_dim"]),
        "step":                 step_val,
        "policy_version":       step_val,
        "global_epoch":         global_ep,
        "actor_state":          legacy["actor_state"],
        "critic_state":         legacy["critic_state"],
        "actor_opt":            legacy["actor_opt"],
        "critic_opt":           legacy["critic_opt"],
        "normalizer":           encoded_norm,
        "config":               _sanitize_primitives(legacy.get("config", {})),
    }

    os.makedirs(os.path.dirname(abs_out), exist_ok=True)
    tmp_out = f"{abs_out}.tmp.{os.getpid()}"
    torch.save(migrated, tmp_out)
    os.replace(tmp_out, abs_out)

    # Mandatory verification under restricted loader (`weights_only=True`) before returning
    verified = torch.load(abs_out, map_location="cpu", weights_only=True)
    _validate_and_decode_normalizer(
        verified["normalizer"], expected_dim=StatePreprocessor.CONTINUOUS_DIM
    )
    return verified


def main() -> None:
    p = argparse.ArgumentParser(description="Migrate trusted legacy v1 PPO checkpoint to v2 format")
    p.add_argument("--input", required=True, help="Path to trusted legacy v1 checkpoint")
    p.add_argument("--output", required=True, help="Destination path for migrated v2 checkpoint")
    p.add_argument("--environment", required=True, choices=list(VALID_ENVIRONMENTS))
    p.add_argument("--state-schema-version", type=int, default=PPO_STATE_SCHEMA_VERSION)
    args = p.parse_args()

    verified = migrate_legacy_checkpoint(
        input_path=args.input,
        output_path=args.output,
        environment=args.environment,
        state_schema_version=args.state_schema_version,
    )
    print(
        f"[migrate] Successfully migrated -> {args.output} "
        f"(version={verified['checkpoint_version']}, env={verified['environment']}, "
        f"action_dim={verified['action_dim']}, step={verified['step']})"
    )


if __name__ == "__main__":
    main()
