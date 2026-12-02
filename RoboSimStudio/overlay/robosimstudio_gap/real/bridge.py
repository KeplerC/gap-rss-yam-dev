# SPDX-License-Identifier: Apache-2.0
"""The graph-side end of the YAM bridge: measured joints in, joint targets out.

Hosts the msgpack-over-TCP server ``gap.envs.msgpack_bridge`` provides -- the
one ``gap.envs.franka_real_env`` runs -- so the hardware side is the stock
``robots_realtime`` client pattern. ``YamGapClientAgent`` (in the controllers
checkout) connects, sends both arms' measured joints every tick and receives
the latest targets.

Wire format (the server unpacks with ``raw=True``, so keys arrive as ``bytes``):

    observation (agent -> here):  {b"timestamp": t, b"<arm>": {b"joint_pos": f32[7], b"stamp": t_arm}}
                                  7 = joint1..joint6 [rad] + gripper 0 (closed) .. 1 (open);
                                  stamp = when that arm's state was published (optional)
    action      (here -> agent):  {"timestamp": t, "<arm>": {"joint_pos": [6 rad], "gripper": float}}

**Hold is the default.** ``latest_action`` stays empty until :meth:`seed_hold`
copies the first measured pose into the targets, so the arms are never told to
go anywhere they are not already. A background republisher re-stamps the
targets at ``republish_hz``; the agent treats a stale stamp as "hold", so a
graph process that stalls stops the arms rather than leaving them chasing an
old target.

**Dry run** (``armed=False``) keeps everything the same on the wire -- the
reply is a hold -- while :meth:`joints` answers with the last *commanded*
targets, so the twin moves and the arms do not.

**A stale arm stops everything.** Each arm's state carries the stamp its
robot node published it with; an arm whose stamp is older than
``stale_after_s`` -- its node died, its bus dropped -- makes :meth:`measured`
answer ``None`` and appear in :meth:`stale_arms`, and a run that sees that
ends. The alternative was measured: a CAN adapter fell off USB mid-run, the
node died, the bus kept its last message, and the run carried on against an
arm that had not reported for a minute.

**A hold is a frozen pose, never the live one.** The disarmed reply is the
pose captured when the hold was seeded (:meth:`seed_hold`, :meth:`set_armed`),
not whatever the encoders read this tick. Replying with the live pose reads
as a hold and is not one: a position servo told to go where it already is
applies no correcting effort, so under gravity the arm sags, the target
follows the sag, and over minutes the arm lies down. Measured, on a bench
left disarmed for twenty minutes.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["FakeBridge", "YamBridge"]

ARM_DOF = 6


def _field(mapping: Any, key: str) -> Any:
    if not isinstance(mapping, dict):
        return None
    if key in mapping:
        return mapping[key]
    return mapping.get(key.encode())


def parse_observation(raw: dict | None, arms: tuple[str, ...]) -> dict[str, np.ndarray] | None:
    """Both arms' ``[joint1..6, gripper]`` from a wire observation, or ``None`` if incomplete."""
    if not isinstance(raw, dict):
        return None
    out: dict[str, np.ndarray] = {}
    for arm in arms:
        block = _field(raw, arm)
        joints = _field(block, "joint_pos")
        if joints is None:
            return None
        vec = np.asarray(joints, dtype=np.float64).reshape(-1)
        if vec.size < ARM_DOF + 1 or not np.all(np.isfinite(vec[: ARM_DOF + 1])):
            return None
        out[arm] = vec[: ARM_DOF + 1].copy()
    return out


def parse_stamps(raw: dict | None, arms: tuple[str, ...]) -> dict[str, float]:
    """Each arm's state stamp from a wire observation; arms without one are absent."""
    out: dict[str, float] = {}
    if not isinstance(raw, dict):
        return out
    for arm in arms:
        stamp = _field(_field(raw, arm), "stamp")
        if stamp is not None:
            try:
                out[arm] = float(stamp)
            except (TypeError, ValueError):
                continue
    return out


class YamBridge:
    """The msgpack server plus the target slots the facade writes.

    Args:
        host: Interface to listen on. Loopback, unless rr-session runs elsewhere.
        port: The port ``YamGapClientAgent`` dials.
        arms: The arm keys on the wire, in any order.
        republish_hz: How often the targets are re-stamped for the agent.
        armed: ``False`` never sends a target that differs from the measured
            pose (dry run); the twin follows the commands instead.
        stale_after_s: An arm whose state stamp is older than this is stale.
        joint_offsets: Per wire key, six radians with ``q_model = q_encoder +
            offset`` -- the per-arm encoder-zero correction a calibration fits
            against its arm model. Applied at the wire and nowhere else: every
            pose this class hands out or accepts is in the model's coordinates.
    """

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 9000,
        arms: tuple[str, ...] = ("right", "left"),
        republish_hz: float = 100.0,
        armed: bool = True,
        stale_after_s: float = 0.5,
        joint_offsets: dict[str, Any] | None = None,
    ) -> None:
        from gap.envs.msgpack_bridge import MsgpackNumpyServer, start_server_in_background  # noqa: PLC0415

        self.arms = tuple(arms)
        self.armed = bool(armed)
        self.stale_after_s = float(stale_after_s)
        self.joint_offsets = {
            arm: np.asarray(offset, dtype=np.float64).reshape(ARM_DOF)
            for arm, offset in (joint_offsets or {}).items()
            if offset is not None
        }
        self._stale: list[str] = []
        self._stale_logged: list[str] = []
        self.server = MsgpackNumpyServer(host=host, port=int(port))
        self.server.latest_action = {}
        self._lock = threading.Lock()
        self._targets: dict[str, np.ndarray] = {}
        self._virtual: dict[str, np.ndarray] = {}
        self._hold: dict[str, np.ndarray] = {}
        self._measured_at = 0.0
        self._last_measured: dict[str, np.ndarray] | None = None
        self.command_count = 0
        self._stop = threading.Event()
        start_server_in_background(self.server)
        self._republish_period = 1.0 / float(republish_hz)
        self._thread = threading.Thread(target=self._republish_loop, name="yam-bridge-republish", daemon=True)
        self._thread.start()
        logger.info("YamBridge listening on %s:%d (armed=%s)", host, port, self.armed)

    # ------------------------------------------------------------ measured
    @property
    def connected(self) -> bool:
        return self.server.latest_observation is not None

    def measured(self) -> dict[str, np.ndarray] | None:
        """What the arms report right now; ``None`` before the first observation or while any arm is stale."""
        raw = self.server.latest_observation
        parsed = parse_observation(raw, self.arms)
        if parsed is None:
            return None
        now = time.time()
        stamps = parse_stamps(raw, self.arms)
        self._ages = {arm: now - stamp for arm, stamp in stamps.items()}
        stale = sorted(arm for arm, age in self._ages.items() if age > self.stale_after_s)
        if stale != self._stale:
            self._stale = stale
            if stale:
                # An error once the arms have reported; before that it is the
                # session still coming up (a robot node's first message
                # predates its control loop by the gripper's self-calibration).
                level = logger.error if self._measured_at else logger.info
                level("arm state STALE for %s: %s", stale, ", ".join(f"{a} {self._ages[a]:.1f} s" for a in stale))
            else:
                logger.info("arm state fresh again")
        if stale:
            return None
        for arm, offset in self.joint_offsets.items():
            if arm in parsed:
                parsed[arm][:ARM_DOF] += offset
        self._last_measured = parsed
        self._measured_at = now
        return parsed

    def stale_arms(self) -> list[str]:
        """Arms whose state has stopped arriving, by wire key. Empty when all is well."""
        self.measured()
        return list(self._stale)

    def ages(self) -> dict[str, float]:
        """How old each arm's last state is [s], by wire key."""
        return dict(getattr(self, "_ages", {}))

    def joints(self) -> dict[str, np.ndarray] | None:
        """What the twin should show: the measured pose, or the commanded one when disarmed."""
        measured = self.measured()
        if not self.armed and self._virtual:
            return {arm: self._virtual[arm].copy() for arm in self.arms if arm in self._virtual}
        return measured

    def wait_for_observation(self, timeout: float = 60.0, *, poll: float = 0.05) -> bool:
        deadline = time.time() + float(timeout)
        while time.time() < deadline:
            if self.measured() is not None:
                return True
            time.sleep(poll)
        return False

    # ------------------------------------------------------------- targets
    def seed_hold(self) -> dict[str, np.ndarray]:
        """Make the targets the measured pose. The first thing to do after connecting."""
        measured = self.measured()
        if measured is None:
            raise RuntimeError("the bridge has no observation yet; wait_for_observation first")
        with self._lock:
            for arm, vec in measured.items():
                self._targets[arm] = vec.copy()
                self._virtual[arm] = vec.copy()
                self._hold[arm] = vec.copy()
        return measured

    def set_armed(self, armed: bool) -> None:
        """Arm or disarm, re-seeding the targets from the measured pose either way.

        A preview leaves the virtual targets wherever the twin went; arming
        with those in place would make them the arms' first real target.
        """
        measured = self.measured()
        with self._lock:
            self.armed = bool(armed)
            self._virtual.clear()
            self._targets.clear()
            if measured is not None:
                for arm, vec in measured.items():
                    self._targets[arm] = vec.copy()
                    self._virtual[arm] = vec.copy()
                    self._hold[arm] = vec.copy()
        logger.info("YamBridge %s", "ARMED: targets reach the arms" if self.armed else "disarmed: targets reach the twin only")

    def hold(self) -> dict[str, np.ndarray]:
        """The frozen pose a disarmed bridge replies with."""
        with self._lock:
            return {arm: vec.copy() for arm, vec in self._hold.items()}

    def command(self, arm: str, joints: Any, gripper: float) -> None:
        """Set one arm's target: six joint radians and an open fraction."""
        vec = np.zeros(ARM_DOF + 1, dtype=np.float64)
        vec[:ARM_DOF] = np.asarray(joints, dtype=np.float64).reshape(-1)[:ARM_DOF]
        vec[ARM_DOF] = float(np.clip(gripper, 0.0, 1.0))
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"non-finite target for {arm!r}: {vec}")
        with self._lock:
            self._targets[arm] = vec
            self._virtual[arm] = vec.copy()
            self.command_count += 1

    def targets(self) -> dict[str, np.ndarray]:
        with self._lock:
            return {arm: vec.copy() for arm, vec in self._targets.items()}

    # ---------------------------------------------------------- republish
    def _action(self) -> dict[str, Any]:
        source = self.targets() if self.armed else self.hold()
        if any(arm not in source for arm in self.arms):
            # Nothing seeded yet: an empty reply, which the agent treats as
            # "hold your last command" -- the pose it first measured.
            return {}
        action: dict[str, Any] = {"timestamp": time.time()}
        for arm in self.arms:
            vec = source[arm]
            joints = vec[:ARM_DOF] - self.joint_offsets.get(arm, 0.0)
            action[arm] = {"joint_pos": [float(v) for v in joints], "gripper": float(vec[ARM_DOF])}
        return action

    def _republish_loop(self) -> None:
        while not self._stop.is_set():
            self.measured()  # keeps the observation age current; never feeds the reply
            action = self._action()
            if action:
                self.server.latest_action = action
            time.sleep(self._republish_period)

    def stats(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "armed": self.armed,
            "commands": self.command_count,
            "obs_age_s": (time.time() - self._measured_at) if self._measured_at else None,
            "arm_ages_s": self.ages(),
            "stale_arms": list(self._stale),
        }

    def close(self) -> None:
        self._stop.set()
        try:
            self.server.stop()
        except Exception:  # noqa: BLE001 -- shutdown is best effort
            pass


class FakeBridge:
    """No hardware at all: the arms are wherever they were last commanded.

    For exercising the whole real-run path -- twin, facade, graph, cameras or
    rendered stand-ins -- on a machine with no robot attached.
    """

    armed = False

    def __init__(self, initial: dict[str, np.ndarray], *, arms: tuple[str, ...] = ("right", "left")) -> None:
        self.arms = tuple(arms)
        self._state = {arm: np.asarray(initial[arm], dtype=np.float64).copy() for arm in self.arms}
        self.command_count = 0

    @property
    def connected(self) -> bool:
        return True

    def measured(self) -> dict[str, np.ndarray]:
        return {arm: vec.copy() for arm, vec in self._state.items()}

    def joints(self) -> dict[str, np.ndarray]:
        return self.measured()

    def wait_for_observation(self, timeout: float = 0.0, **_: Any) -> bool:
        return True

    def seed_hold(self) -> dict[str, np.ndarray]:
        return self.measured()

    def set_armed(self, armed: bool) -> None:
        del armed  # nothing to arm

    def command(self, arm: str, joints: Any, gripper: float) -> None:
        vec = self._state[arm]
        vec[:ARM_DOF] = np.asarray(joints, dtype=np.float64).reshape(-1)[:ARM_DOF]
        vec[ARM_DOF] = float(np.clip(gripper, 0.0, 1.0))
        self.command_count += 1

    def targets(self) -> dict[str, np.ndarray]:
        return self.measured()

    def stale_arms(self) -> list[str]:
        return []

    def ages(self) -> dict[str, float]:
        return {arm: 0.0 for arm in self.arms}

    def stats(self) -> dict[str, Any]:
        return {"connected": True, "armed": False, "commands": self.command_count, "fake": True}

    def close(self) -> None:
        pass
