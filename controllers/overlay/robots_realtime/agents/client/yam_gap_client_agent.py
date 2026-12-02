"""The hardware end of the YAM <-> graph-as-policy bridge.

Runs inside an rr-session ``AgentNode`` (see ``configs/yam/yam_bimanual_gap_client.yaml``).
Every tick it packs both arms' measured joints into one msgpack request, sends it
to the graph process's TCP server -- ``gap.envs.msgpack_bridge.MsgpackNumpyServer``,
the same server ``gap.envs.franka_real_env`` runs, hosted on the RoboSimStudio
side by ``robosimstudio_gap.real.bridge.YamBridge`` -- and publishes whatever
joint targets come back as the arms' commands.

Wire format (msgpack + msgpack_numpy; the reply arrives with ``bytes`` keys
because the client unpacks with ``raw=True``):

    request  (this -> graph):  {"timestamp": t, "<arm>": {"joint_pos": f32[7], "stamp": t_arm}}
                               7 = joint1..joint6 [rad] + gripper 0 (closed) .. 1 (open);
                               stamp = when that arm's state was published
    reply    (graph -> this):  {"timestamp": t, "<arm>": {"joint_pos": [6 rad], "gripper": float}}

**Every safety rule lives here, on the hardware side**, so nothing the far end
does -- an empty reply, a stale one, a crash, an IK solution a metre away -- can
move an arm faster or further than this file allows:

* until the first valid reply the arms hold their *measured* pose;
* an arm whose state has gone stale -- its robot node died, its bus dropped --
  is reported with its old stamp and is not commanded, so the far end can
  see it and stop, and nothing here drives an arm nobody is reading;
* an empty, partial or stale reply repeats the last command (hold);
* a lost connection repeats the last command and reconnects in the background;
* per-tick joint deltas are clamped to ``max_joint_speed`` [rad/s] and the
  gripper to ``max_gripper_speed`` [fraction/s];
* arm joint limits are still enforced downstream by ``SafeMotorChainRobot``.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Sequence

import numpy as np

from robots_realtime.agents.agent import Agent
from robots_realtime.utils.server_client_utils import SyncMsgpackNumpyClient


class YamGapClientAgent(Agent):
    """Forward measured joints to the graph server, return its (rate-limited) targets.

    Args:
        arms: The observation keys this agent bridges, as ``state_topics`` names
            them. Both must be present before anything is commanded.
        client_host: Where the graph process's msgpack server listens.
        client_port: Its port.
        rate_hz: The ``AgentNode``'s ``poll_freq``; the per-tick clamps are
            derived from it.
        max_joint_speed: Largest arm joint speed this agent will command [rad/s].
        max_gripper_speed: Largest gripper speed [fraction of stroke / s].
        stale_after_s: A reply whose timestamp is older than this is treated as
            no reply (hold).
        reconnect_period_s: How often to retry a lost connection.
        log_period_s: How often to print a one-line heartbeat.
    """

    use_joint_state_as_action: bool = False

    def __init__(
        self,
        *,
        arms: Sequence[str] = ("right", "left"),
        client_host: str = "127.0.0.1",
        client_port: int = 9000,
        rate_hz: float = 100.0,
        max_joint_speed: float = 1.0,
        max_gripper_speed: float = 2.0,
        stale_after_s: float = 0.5,
        reconnect_period_s: float = 1.0,
        log_period_s: float = 5.0,
    ) -> None:
        self.arms = tuple(str(a) for a in arms)
        self.client_host = str(client_host)
        self.client_port = int(client_port)
        self.rate_hz = float(rate_hz)
        self.max_joint_speed = float(max_joint_speed)
        self.max_gripper_speed = float(max_gripper_speed)
        self.stale_after_s = float(stale_after_s)
        self.reconnect_period_s = float(reconnect_period_s)
        self.log_period_s = float(log_period_s)

        self._client: Optional[SyncMsgpackNumpyClient] = None
        self._stamps: Dict[str, float] = {}
        self._last_connect_attempt = 0.0
        self._last_cmd: Dict[str, np.ndarray] = {}
        self._n_ticks = 0
        self._n_replies = 0
        self._n_holds = 0
        self._n_clamped = 0
        self._stale_reported: list = []
        self._last_log = time.time()
        self._connect()

    # ------------------------------------------------------------ connection
    def _connect(self) -> bool:
        now = time.time()
        if now - self._last_connect_attempt < self.reconnect_period_s:
            return False
        self._last_connect_attempt = now
        try:
            self._client = SyncMsgpackNumpyClient(host=self.client_host, port=self.client_port)
            print(f"[yam_gap_client] connected to {self.client_host}:{self.client_port}")
            return True
        except OSError as exc:
            self._client = None
            print(f"[yam_gap_client] graph server not reachable ({exc}); holding, will retry")
            return False

    def _drop_client(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001 -- closing a dead socket must not raise
                pass

    def close(self) -> None:
        self._drop_client()

    # ------------------------------------------------------------- measured
    def _measured(self, obs: Dict[str, Any]) -> Optional[Dict[str, np.ndarray]]:
        """Both arms' ``[joint1..6, gripper]`` from the bus, or ``None`` if either is missing."""
        out: Dict[str, np.ndarray] = {}
        stamps = obs.get("_stamps") or {}
        self._stamps = {arm: float(stamps[arm]) for arm in self.arms if stamps.get(arm) is not None}
        for arm in self.arms:
            data = obs.get(arm)
            if not isinstance(data, dict) or data.get("joint_pos") is None:
                return None
            joints = np.asarray(data["joint_pos"], dtype=np.float64).reshape(-1)
            gripper = data.get("gripper_pos")
            if gripper is not None:
                grip = float(np.asarray(gripper, dtype=np.float64).reshape(-1)[0])
            elif joints.size >= 7:
                grip = float(joints[6])
            else:
                grip = 0.0
            if joints.size < 6:
                return None
            out[arm] = np.concatenate([joints[:6], [np.clip(grip, 0.0, 1.0)]])
        return out

    # -------------------------------------------------------------- exchange
    def _exchange(self, measured: Dict[str, np.ndarray]) -> dict:
        if self._client is None and not self._connect():
            return {}
        now = time.time()
        request: Dict[str, Any] = {"timestamp": now}
        for arm, vec in measured.items():
            request[arm] = {"joint_pos": vec.astype(np.float32), "stamp": float(self._stamps.get(arm, now))}
        try:
            reply = self._client.send_request(request)  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001 -- any socket failure means "hold and reconnect"
            print(f"[yam_gap_client] exchange failed ({exc}); holding, will reconnect")
            self._drop_client()
            return {}
        return reply if isinstance(reply, dict) else {}

    @staticmethod
    def _field(mapping: Any, key: str) -> Any:
        """A key that may arrive as ``str`` or ``bytes``."""
        if not isinstance(mapping, dict):
            return None
        if key in mapping:
            return mapping[key]
        return mapping.get(key.encode())

    def _target(self, reply: dict, arm: str) -> Optional[np.ndarray]:
        """The reply's ``[joint1..6, gripper]`` for *arm*, or ``None`` to hold."""
        stamp = self._field(reply, "timestamp")
        if stamp is not None:
            try:
                if time.time() - float(stamp) > self.stale_after_s:
                    return None
            except (TypeError, ValueError):
                return None
        block = self._field(reply, arm)
        joints = self._field(block, "joint_pos")
        if joints is None:
            return None
        joints = np.asarray(joints, dtype=np.float64).reshape(-1)
        if joints.size < 6 or not np.all(np.isfinite(joints[:6])):
            return None
        gripper = self._field(block, "gripper")
        if gripper is None:
            return None
        gripper = float(gripper)
        if not np.isfinite(gripper):
            return None
        return np.concatenate([joints[:6], [np.clip(gripper, 0.0, 1.0)]])

    # -------------------------------------------------------------------- act
    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        measured = self._measured(obs)
        if measured is None:
            # Nothing to command until both arms report; an empty action
            # publishes nothing, so the robot nodes keep their own hold.
            return {}
        for arm, vec in measured.items():
            self._last_cmd.setdefault(arm, vec.copy())

        reply = self._exchange(measured)
        self._n_ticks += 1
        got_reply = False
        limit = np.full(7, self.max_joint_speed / self.rate_hz)
        limit[6] = self.max_gripper_speed / self.rate_hz

        now = time.time()
        stale = [arm for arm in self.arms if arm in self._stamps and now - self._stamps[arm] > self.stale_after_s]
        if stale and stale != self._stale_reported:
            print(f"[yam_gap_client] arm state STALE for {stale}: holding them, not commanding")
        self._stale_reported = stale
        action: Dict[str, Any] = {}
        for arm in self.arms:
            if arm in stale:
                continue
            prev = self._last_cmd[arm]
            want = self._target(reply, arm)
            if want is None:
                self._n_holds += 1
                want = prev
            else:
                got_reply = True
            delta = want - prev
            clamped = np.clip(delta, -limit, limit)
            if np.any(np.abs(delta) > limit + 1e-9):
                self._n_clamped += 1
            cmd = prev + clamped
            self._last_cmd[arm] = cmd
            action[arm] = {"pos": cmd.astype(np.float32)}
        if got_reply:
            self._n_replies += 1

        now = time.time()
        if now - self._last_log >= self.log_period_s:
            self._last_log = now
            state = "connected" if self._client is not None else "DISCONNECTED"
            print(
                f"[yam_gap_client] {state} ticks={self._n_ticks} replies={self._n_replies} "
                f"holds={self._n_holds} clamped_ticks={self._n_clamped}"
            )
        return action

    def action_spec(self) -> Any:  # pragma: no cover -- protocol completeness
        return {arm: 7 for arm in self.arms}
