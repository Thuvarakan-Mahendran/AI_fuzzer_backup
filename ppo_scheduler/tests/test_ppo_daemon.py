"""
tests/test_ppo_daemon.py – Unit tests for PPO daemon and single-step MDP execution.
"""

import os
import struct
import numpy as np
import pytest

from ppo_scheduler.config import PPOConfig
from ppo_scheduler.agent import PPOAgent
from ppo_scheduler.buffer import RolloutBuffer
from ppo_scheduler.ppo_daemon import BackgroundTrainer, decode_192d_state, handle_client
from server_python.socket_server import (
    MSG_MUT_REQ,
    MSG_MUT_RESP,
    MSG_SEED_QUERY,
    MUT_REQ_FMT,
    MUT_RESP_SIZE,
    unpack_mut_resp,
)


class MockConnection:
    """Mock socket connection for testing handle_client."""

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


def make_raw_mut_req(reward=0.1, queue_cur_changed=0):
    """Build a raw binary MSG_MUT_REQ datagram."""
    cov = bytes([0xAA] * 16)  # 16 bytes = 128 bits
    hist = [0.0] * 64
    hist[0] = 0.5  # usage
    hist[32 + 2] = 1.0  # last_op = 2
    return struct.pack(MUT_REQ_FMT, MSG_MUT_REQ, reward, cov, *hist, queue_cur_changed)


def test_decode_192d_state():
    cov_bytes = bytes([0x01] + [0x00] * 15)  # first byte is 0b00000001
    hist = tuple([0.0] * 64)
    state = decode_192d_state(cov_bytes, hist, action_dim=14)

    assert state.shape == (192,)
    assert state.dtype == np.float32
    # np.unpackbits unpacks MSB to LSB: 0x01 -> [0, 0, 0, 0, 0, 0, 0, 1]
    assert state[7] == 1.0
    assert np.all(state[128:] == 0.0)


def test_handle_client_single_step_response():
    config = PPOConfig(ACTION_DIM=14, ROLLOUT_LENGTH=128)
    agent = PPOAgent(config)

    # 3 consecutive mutation requests
    req1 = make_raw_mut_req(reward=0.0)
    req2 = make_raw_mut_req(reward=0.25)
    req3 = make_raw_mut_req(reward=0.50)

    conn = MockConnection([req1, req2, req3])
    handle_client(conn, agent, config, trainer=None, verbose=False)

    assert conn.closed
    assert len(conn.responses) == 3

    for resp in conn.responses:
        assert len(resp) == MUT_RESP_SIZE  # Strictly 3 bytes
        unpacked = unpack_mut_resp(resp)
        assert unpacked["msg_type"] == MSG_MUT_RESP
        assert 0 <= unpacked["action"] < 14


def test_handle_client_rollout_submission():
    # Test that exactly 128 transitions trigger buffer submission
    config = PPOConfig(ACTION_DIM=14, ROLLOUT_LENGTH=128)
    agent = PPOAgent(config)

    class MockTrainer:
        def __init__(self):
            self.submissions = []

        def submit(self, buf):
            self.submissions.append(buf)

    trainer = MockTrainer()
    # Provide 129 requests to fill 128 transitions (since first request only sets last_state)
    reqs = [make_raw_mut_req(reward=0.1) for _ in range(129)]
    conn = MockConnection(reqs)

    handle_client(conn, agent, config, trainer=trainer, verbose=False)

    assert len(conn.responses) == 129
    assert len(trainer.submissions) == 1
    submitted_buf = trainer.submissions[0]
    assert submitted_buf.is_full()
    assert len(submitted_buf._states) == 128
