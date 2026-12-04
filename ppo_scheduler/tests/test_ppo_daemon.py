"""
tests/test_ppo_daemon.py – Unit tests for synchronous PPO daemon, telemetry CSVs,
                           1,280-step operator monitoring, and periodic checkpoints.
"""

import csv
import json
import os
import struct
import threading

import numpy as np
import pytest

from ppo_scheduler.agent import PPOAgent
from ppo_scheduler.config import PPOConfig
from ppo_scheduler.plot_metrics import generate_training_dynamics_plot
from ppo_scheduler.ppo_daemon import (
    MONITOR_WINDOW_DECISIONS,
    PPOMetricsRecorder,
    PeriodicCheckpointManager,
    decode_state,
    handle_client,
    validate_update_metrics,
)
from server_python.socket_server import (
    MSG_MUT_REQ,
    MSG_MUT_RESP,
    MUT_REQ_FMT,
    MUT_RESP_SIZE,
    unpack_mut_resp,
)


class MockConnection:
    """In-memory mock socket connection for testing handle_client deterministically."""

    def __init__(self, requests):
        self.requests = list(requests)
        self.responses = []
        self.closed = False

    def recv(self, bufsize):
        if self.requests:
            return self.requests.pop(0)
        return b""

    def send(self, data):
        self.responses.append(data)
        return len(data)

    def close(self):
        self.closed = True


def make_raw_mut_req(
    reward=0.1,
    queue_cur_changed=0,
    delta_edges=0,
    found_crash=0,
    found_new_bug=0,
    last_op=2,
):
    """Build a 308-byte binary Schema v3 MSG_MUT_REQ datagram."""
    cov = bytes([0xAA] * 16)  # 16 bytes = 128 bits
    hist = [0.0] * 70
    hist[0] = 0.05   # bounded usage EMA [0:18]
    hist[18] = 0.02  # success EMA [18:36]
    if last_op is not None and 0 <= last_op < 18:
        hist[36 + last_op] = 1.0  # last_op [36:54]
    hist[54] = 0.1   # telemetry cov density [54:70]
    return struct.pack(
        MUT_REQ_FMT,
        MSG_MUT_REQ,
        float(reward),
        cov,
        *hist,
        int(queue_cur_changed),
        int(delta_edges),
        int(found_crash),
        int(found_new_bug),
    )


def test_decode_schema_v3_198d_state():
    cov_bytes = bytes([0x01] + [0x00] * 15)  # first byte is 0b00000001
    hist = tuple([0.0] * 70)
    state = decode_state(cov_bytes, hist, action_dim=18)

    assert state.shape == (198,)
    assert state.dtype == np.float32
    assert state[7] == 1.0
    assert np.all(state[128:] == 0.0)


def test_validate_update_metrics_rejects_missing_or_nan():
    valid = {
        "policy_loss": -0.02,
        "value_loss": 0.45,
        "entropy": 2.51,
        "total_loss": 0.18,
    }
    validate_update_metrics(valid)

    with pytest.raises(KeyError):
        validate_update_metrics({"policy_loss": 0.0, "value_loss": 0.1, "entropy": 2.0})

    with pytest.raises(ValueError):
        bad = dict(valid)
        bad["total_loss"] = float("nan")
        validate_update_metrics(bad)


def test_handle_client_single_step_inference_only():
    config = PPOConfig(ACTION_DIM=18, ROLLOUT_LENGTH=128, DEVICE="cpu")
    agent = PPOAgent(config)

    reqs = [make_raw_mut_req(reward=0.0), make_raw_mut_req(reward=0.25), make_raw_mut_req(reward=0.50)]
    conn = MockConnection(reqs)
    summary = handle_client(conn, agent, config, enable_training=False, verbose=False)

    assert conn.closed
    assert len(conn.responses) == 3
    assert summary["completed_rollouts"] == 0
    assert agent.policy_version == 0

    for resp in conn.responses:
        assert len(resp) == MUT_RESP_SIZE
        unpacked = unpack_mut_resp(resp)
        assert unpacked["msg_type"] == MSG_MUT_RESP
        assert 0 <= unpacked["action"] < 18


def test_synchronous_rollout_update_csv_and_plot(tmp_path):
    """129 requests complete 1 synchronous 128-step rollout before issuing action #129 (PPO-5/6/8)."""
    config = PPOConfig(
        ACTION_DIM=18,
        ROLLOUT_LENGTH=128,
        PPO_EPOCHS=4,
        MINIBATCH_SIZE=32,
        ENABLE_KL_EARLY_STOPPING=False,
        DEVICE="cpu",
    )
    agent = PPOAgent(config)
    recorder = PPOMetricsRecorder(str(tmp_path / "metrics"))

    reqs = [
        make_raw_mut_req(reward=float(i % 3), delta_edges=(i % 2), found_crash=0)
        for i in range(129)
    ]
    conn = MockConnection(reqs)
    summary = handle_client(
        conn,
        agent,
        config,
        enable_training=True,
        metrics_recorder=recorder,
    )

    assert len(conn.responses) == 129
    assert summary["completed_rollouts"] == 1
    assert summary["successful_updates"] == 1
    assert summary["failed_updates"] == 0
    assert agent.policy_version == 1
    assert agent.normalizer_version == 1
    assert agent.global_epoch == 4

    # Verify structured CSV outputs (PPO-8 Step 6)
    with open(recorder.epoch_csv_path, "r", encoding="utf-8") as f:
        epoch_rows = list(csv.DictReader(f))
    with open(recorder.rollout_csv_path, "r", encoding="utf-8") as f:
        rollout_rows = list(csv.DictReader(f))

    assert len(epoch_rows) == 4
    assert [int(r["global_epoch"]) for r in epoch_rows] == [1, 2, 3, 4]
    assert len(rollout_rows) == 1
    assert int(rollout_rows[0]["epochs_completed"]) == 4

    # Verify Figure 5 plot generation (PPO-8 Step 7)
    out_plot = generate_training_dynamics_plot(
        recorder.epoch_csv_path, str(tmp_path / "metrics" / "ppo_loss.svg")
    )
    assert os.path.isfile(out_plot)
    assert os.path.getsize(out_plot) > 100


def test_action_monitoring_1280_window_and_outcome_attribution(tmp_path):
    """Verify 1,280-decision monitoring window, outcome attribution, and None for unexecuted ops (PPO-9)."""
    config = PPOConfig(
        ACTION_DIM=18,
        ROLLOUT_LENGTH=128,
        PPO_EPOCHS=2,
        MINIBATCH_SIZE=32,
        DEVICE="cpu",
    )
    agent = PPOAgent(config)
    recorder = PPOMetricsRecorder(str(tmp_path / "mon_metrics"))

    reqs = [
        make_raw_mut_req(
            reward=2.0 if (i % 5 == 0) else 0.0,
            delta_edges=1 if (i % 5 == 0) else 0,
            found_crash=1 if (i == 50) else 0,
            found_new_bug=1 if (i == 60) else 0,
        )
        for i in range(MONITOR_WINDOW_DECISIONS + 5)
    ]
    conn = MockConnection(reqs)
    handle_client(conn, agent, config, enable_training=False, metrics_recorder=recorder)

    with open(recorder.action_jsonl_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    # 1 interval record at 1280 decisions + 1 session_end_flush record for trailing 5 decisions
    assert len(records) == 2
    first = records[0]
    second = records[1]

    assert first["flush_reason"] == "interval_1280"
    assert first["sampled_decisions"] == 1280
    assert first["confirmed_executions"] == 1279  # Request 1 had no prior pending action
    assert sum(first["sampled_counts"]) == 1280
    assert sum(first["executed_counts"]) == 1279
    assert first["collection_entropy"] is not None
    assert len(first["mean_probabilities"]) == 18
    assert sum(op["crash_count"] for op in first["per_operator_outcomes"]) == 1
    assert sum(op["new_bug_count"] for op in first["per_operator_outcomes"]) == 1
    # Under default reward_mode="crash_only", only confirmed crashes count as training faults
    assert sum(op["fault_count"] for op in first["per_operator_outcomes"]) == 1
    assert all("operator_name" in op for op in first["per_operator_outcomes"])

    # Under generalized_fault mode, both crashes and non-crashing new bugs count toward fault_count
    cfg_gf = PPOConfig(ACTION_DIM=18, REWARD_MODE="generalized_fault", DEVICE="cpu")
    rec_gf = PPOMetricsRecorder(str(tmp_path / "mon_metrics_gf"))
    reqs_gf = [
        make_raw_mut_req(reward=0.0, found_crash=(1 if i == 5 else 0), found_new_bug=(1 if i == 6 else 0))
        for i in range(10)
    ]
    handle_client(MockConnection(reqs_gf), PPOAgent(cfg_gf), cfg_gf, enable_training=False, metrics_recorder=rec_gf)
    with open(rec_gf.action_jsonl_path, "r", encoding="utf-8") as f_gf:
        rec_gf_last = json.loads(f_gf.readline())
    assert sum(op["fault_count"] or 0 for op in rec_gf_last["per_operator_outcomes"]) == 2

    # Trailing window attributes decision #1280's delayed feedback on request #1281!
    assert second["flush_reason"] == "session_end_flush"
    assert second["sampled_decisions"] == 5
    assert second["confirmed_executions"] == 5

    # Operators with 0 executions in the small 5-step window MUST report None (not 0.0)
    unexecuted = [op for op in second["per_operator_outcomes"] if op["executed_count"] == 0]
    assert len(unexecuted) > 0
    for op in unexecuted:
        assert op["mean_reward"] is None
        assert op["cov_success_rate"] is None


def test_periodic_checkpoint_retention_and_final_save(tmp_path):
    """Verify periodic checkpoint retention (latest 3) + final checkpoint save (PPO-11)."""
    config = PPOConfig(
        ACTION_DIM=18,
        ROLLOUT_LENGTH=8,
        PPO_EPOCHS=1,
        MINIBATCH_SIZE=4,
        CHECKPOINT_INTERVAL_SECONDS=1e-6,
        CHECKPOINT_RETENTION_COUNT=3,
        DEVICE="cpu",
    )
    agent = PPOAgent(config)
    final_ckpt = str(tmp_path / "ckpts" / "ppo_final.pt")
    mgr = PeriodicCheckpointManager(final_ckpt, config)

    # 5 rollouts of 8 transitions -> 41 requests
    reqs = [make_raw_mut_req(reward=0.5, delta_edges=1) for _ in range(41)]
    conn = MockConnection(reqs)
    stop_evt = threading.Event()
    summary = handle_client(
        conn,
        agent,
        config,
        enable_training=True,
        ckpt_manager=mgr,
        stop_event=stop_evt,
    )
    assert summary["successful_updates"] == 5
    assert mgr.save_final(agent) is True

    ckpt_files = sorted(os.listdir(tmp_path / "ckpts"))
    versioned = [f for f in ckpt_files if f.startswith("ppo_update_")]
    assert len(versioned) == 3
    assert versioned == ["ppo_update_0003.pt", "ppo_update_0004.pt", "ppo_update_0005.pt"]
    assert "ppo_latest.pt" in ckpt_files
    assert "ppo_final.pt" in ckpt_files
