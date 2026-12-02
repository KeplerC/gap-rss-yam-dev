"""The bridge agent's safety rules, against a scripted server. No hardware, no sockets."""

from __future__ import annotations

import time

import numpy as np
import pytest

from robots_realtime.agents.client import yam_gap_client_agent as mod
from robots_realtime.agents.client.yam_gap_client_agent import YamGapClientAgent


class ScriptedClient:
    """Stands in for SyncMsgpackNumpyClient: replies with whatever the test queued."""

    instances: list["ScriptedClient"] = []

    def __init__(self, host: str = "", port: int = 0) -> None:
        self.requests: list[dict] = []
        self.replies: list = []
        self.closed = False
        ScriptedClient.instances.append(self)

    def send_request(self, data: dict) -> dict:
        self.requests.append(data)
        if not self.replies:
            return {}
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def agent(monkeypatch):
    ScriptedClient.instances.clear()
    monkeypatch.setattr(mod, "SyncMsgpackNumpyClient", ScriptedClient)
    return YamGapClientAgent(arms=("right", "left"), rate_hz=100.0, max_joint_speed=1.0, max_gripper_speed=2.0)


def _obs(right=(0.0,) * 6, left=(0.0,) * 6, grip=1.0) -> dict:
    return {
        "timestamp": time.time(),
        "right": {"joint_pos": np.asarray(right), "gripper_pos": np.array([grip])},
        "left": {"joint_pos": np.asarray(left), "gripper_pos": np.array([grip])},
    }


def _reply(right, left, grip=1.0, stamp=None) -> dict:
    return {
        b"timestamp": time.time() if stamp is None else stamp,
        b"right": {b"joint_pos": list(right), b"gripper": grip},
        b"left": {b"joint_pos": list(left), b"gripper": grip},
    }


def test_nothing_is_commanded_until_both_arms_report(agent):
    assert agent.act({"right": {"joint_pos": np.zeros(6), "gripper_pos": np.array([1.0])}}) == {}
    assert ScriptedClient.instances[0].requests == []


def test_holds_at_the_measured_pose_when_the_server_is_silent(agent):
    measured = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
    action = agent.act(_obs(right=measured, grip=0.7))
    assert action["right"]["pos"].tolist() == pytest.approx([*measured, 0.7])
    assert action["left"]["pos"].tolist() == pytest.approx([0.0] * 6 + [0.7])
    # The request carried both arms as 7-vectors.
    request = ScriptedClient.instances[0].requests[-1]
    assert request["right"]["joint_pos"].shape == (7,)


def test_follows_the_server_within_the_speed_ceiling(agent):
    client = ScriptedClient.instances[0]
    # 1 rad/s at 100 Hz is 0.01 rad per tick; the server asks for 0.1 at once.
    client.replies.append(_reply(right=[0.1] + [0.0] * 5, left=[0.0] * 6, grip=0.0))
    action = agent.act(_obs())
    assert action["right"]["pos"][0] == pytest.approx(0.01)
    # The gripper closes at most 2.0 fractions/s, i.e. 0.02 per tick.
    assert action["right"]["pos"][6] == pytest.approx(0.98)
    # With no new reply the last command is repeated, not the measured pose.
    action = agent.act(_obs())
    assert action["right"]["pos"][0] == pytest.approx(0.01)


def test_a_stale_reply_is_a_hold(agent):
    client = ScriptedClient.instances[0]
    client.replies.append(_reply(right=[0.5] * 6, left=[0.5] * 6, stamp=time.time() - 5.0))
    action = agent.act(_obs())
    assert action["right"]["pos"].tolist() == pytest.approx([0.0] * 6 + [1.0])


def test_a_partial_or_non_finite_reply_is_a_hold(agent):
    client = ScriptedClient.instances[0]
    client.replies.append({b"timestamp": time.time(), b"right": {b"joint_pos": [0.5] * 6}})
    action = agent.act(_obs())
    assert action["right"]["pos"].tolist() == pytest.approx([0.0] * 6 + [1.0])
    client.replies.append(_reply(right=[float("nan")] * 6, left=[0.0] * 6))
    action = agent.act(_obs())
    assert action["right"]["pos"].tolist() == pytest.approx([0.0] * 6 + [1.0])


def test_a_lost_connection_holds_and_reconnects_later(agent):
    client = ScriptedClient.instances[0]
    client.replies.append(ConnectionResetError("gone"))
    action = agent.act(_obs(right=(0.2,) * 6))
    assert client.closed
    assert action["right"]["pos"][:6].tolist() == pytest.approx([0.2] * 6)
    # Reconnection is rate limited, so the very next tick still holds...
    agent.act(_obs(right=(0.2,) * 6))
    assert len(ScriptedClient.instances) == 1
    # ...and after the period a fresh client is opened.
    agent._last_connect_attempt = 0.0
    agent.act(_obs(right=(0.2,) * 6))
    assert len(ScriptedClient.instances) == 2


def test_a_stale_arm_is_reported_and_not_commanded(agent):
    client = ScriptedClient.instances[0]
    obs = _obs()
    obs["_stamps"] = {"right": time.time() - 5.0, "left": time.time()}
    client.replies.append(_reply(right=[0.5] * 6, left=[0.5] * 6))
    action = agent.act(obs)
    assert "right" not in action and "left" in action
    request = client.requests[-1]
    assert request["right"]["stamp"] == pytest.approx(obs["_stamps"]["right"])
    assert request["left"]["stamp"] == pytest.approx(obs["_stamps"]["left"])
