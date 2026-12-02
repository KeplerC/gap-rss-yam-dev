# SPDX-License-Identifier: Apache-2.0
"""The env surface over a kinematic twin and real arms.

:class:`RealYamFacade` is :class:`~robosimstudio_gap.facade.GapEnvFacade` with
its two simulator touches replaced. Where the sim facade steps physics, this
one sends the arms' joint targets over the bridge, waits one control period
of wall clock, copies the encoders into the twin's ``joint_q`` and runs
forward kinematics. Where the sim facade reads rendered frames, this one reads
the cameras and stamps each frame with the twin's calibrated camera pose.
Everything else -- the observation dict's layout, the hold semantics, blocking
moves, trajectory streaming, the gripper as an open fraction -- is inherited,
which is the point: the graph cannot tell.

**A "step" is one control period of wall clock.** The graph's plans are dense
joint trajectories fed one waypoint per step, tuned at the task's control rate;
ticking at that rate is what makes the arm move at the speed the graph was
measured at.

**The twin never physics-steps.** Its objects stay wherever the episode draw
put them; nothing reads them under ``--no-privileged`` and the graph's
perception comes from the cameras. Its *arms* are the real arms, refreshed
every tick.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import newton
import numpy as np

from robosimstudio.core.bus import SimBus, SimSnapshot
from robosimstudio.core.math import quat_xyzw_to_wxyz, xform_from_matrix
from robosimstudio_gap.facade import GapEnvFacade

logger = logging.getLogger(__name__)

__all__ = ["RealYamFacade", "real_gripper_fraction", "settled", "sim_gripper_fraction"]

ARM_DOF = 6


def settled(errors: list[float], window: int, epsilon: float) -> bool:
    """Whether a converging error has stopped changing: its last *window* samples span less than *epsilon*.

    The real arm's arrival test. A sim arm reaches the graph's tolerance; a
    real one under gravity stops a little short of it and stays there, and a
    wait that only ends inside the tolerance ends at its timeout. Once the
    error has not moved by *epsilon* for a whole window, waiting longer
    changes nothing.
    """
    window = max(2, int(window))
    if len(errors) < window:
        return False
    recent = errors[-window:]
    return (max(recent) - min(recent)) < float(epsilon)


def real_gripper_fraction(sim_fraction: float, *, sim_span_m: float, real_open_width_m: float | None) -> float:
    """The real hand's 0..1 open fraction for the sim hand's, equal jaw gap.

    Both hands report 1.0 as "as open as I get"; if that is a different gap on
    the two, equal fractions are unequal widths. ``real_open_width_m`` is the
    real hand's gap at 1.0; ``None`` says it matches the sim hand's span.
    """
    if not real_open_width_m or real_open_width_m <= 0.0:
        return float(np.clip(sim_fraction, 0.0, 1.0))
    return float(np.clip(sim_fraction * sim_span_m / real_open_width_m, 0.0, 1.0))


def sim_gripper_fraction(real_fraction: float, *, sim_span_m: float, real_open_width_m: float | None) -> float:
    """The inverse of :func:`real_gripper_fraction`."""
    if not real_open_width_m or real_open_width_m <= 0.0:
        return float(np.clip(real_fraction, 0.0, 1.0))
    return float(np.clip(real_fraction * real_open_width_m / sim_span_m, 0.0, 1.0))


@dataclass(frozen=True)
class _ArmCoords:
    """Where one arm lives in the twin's ``joint_q``."""

    arm: tuple[int, ...]
    fingers: tuple[int, ...]
    open_q: np.ndarray
    closed_q: np.ndarray
    span_m: float
    home_q: np.ndarray


class RealYamFacade(GapEnvFacade):
    """The runtime's env surface, over the twin and the bridge.

    Args:
        env: The task's environment, used as a kinematic twin.
        bus: The bus the graph's worker threads reach the twin through.
        bridge: Where joint targets go and measured joints come from
            (:class:`~robosimstudio_gap.real.bridge.YamBridge` or a fake).
        rig: Where pixels come from (:class:`~robosimstudio_gap.real.cameras.RealSenseRig`
            or the twin's renderer).
        arm_keys: Task arm name -> the bridge's key for it.
        camera_streams: Task camera name -> the rig's stream name. Cameras of
            the task's rig that are not named here are simply absent from the
            observation.
        control_hz: Wall-clock tick rate; the task's own unless overridden.
        gripper_open_width_m: See :func:`real_gripper_fraction`.
        gripper_cranks: Per task arm name, a
            :class:`~robosimstudio_gap.real.crank.CrankJaw`: that arm's real hand
            is a crank and its fraction is mapped through the crank law, by jaw
            gap, instead of :func:`real_gripper_fraction`'s linear scale.
        connect_timeout_s: How long :meth:`reset` waits for the arms.
        max_steps: Step budget the runtime reads; 0 uses the task's.
        home_q: The arms' home posture, six joint angles for every arm, in
            place of the embodiment's. What :meth:`home_targets` answers,
            and through it the graph's ``robot.go_home``.
    """

    def __init__(
        self,
        env: Any,
        bus: SimBus,
        *,
        bridge: Any,
        rig: Any,
        arm_keys: dict[str, str],
        camera_streams: dict[str, str],
        control_hz: float,
        gripper_open_width_m: float | None = None,
        gripper_cranks: dict[str, Any] | None = None,
        connect_timeout_s: float = 120.0,
        max_steps: int = 0,
        settle_window_s: float = 0.25,
        settle_epsilon_rad: float = 0.002,
        home_q: Any = None,
        max_corrections: int = 3,
        bias_max_rad: float = 0.15,
        max_joint_speed: float = 0.0,
        max_tcp_speed: float = 0.1,
        min_move_s: float = 0.8,
    ) -> None:
        super().__init__(env, bus, max_steps=max_steps)
        self.bridge = bridge
        self.rig = rig
        self.control_hz = float(control_hz)
        self.connect_timeout_s = float(connect_timeout_s)
        self._dt = 1.0 / self.control_hz
        self.settle_ticks = max(3, int(round(float(settle_window_s) * self.control_hz)))
        self.settle_epsilon_rad = float(settle_epsilon_rad)
        self.max_corrections = int(max_corrections)
        self.bias_max_rad = float(bias_max_rad)
        self.max_joint_speed = float(max_joint_speed)
        self.max_tcp_speed = float(max_tcp_speed)
        self.min_move_s = float(min_move_s)
        self._fk: Any = None
        self._fk_lock = threading.Lock()
        self.corrections = 0
        """How many steady-state corrections this facade has applied; a run's own tally."""
        self._next_tick: float | None = None
        self._last_frames: dict[str, dict[str, np.ndarray]] = {}
        self._gripper_open_width_m = gripper_open_width_m
        self._cranks = dict(gripper_cranks or {})
        self._camera_streams = {str(k): str(v) for k, v in camera_streams.items()}
        self._arm_keys: dict[str, str] = {}
        self._coords: dict[str, _ArmCoords] = {}
        for name in self.arm_names:
            if name not in arm_keys:
                raise ValueError(f"the rig names no bridge key for arm {name!r}; it has {sorted(arm_keys)}")
            self._arm_keys[name] = str(arm_keys[name])
            handle = env.handles.arms[name]
            gripper = self._gripper(name)
            fingers = tuple(gripper.coords) if gripper is not None else tuple(handle.gripper_coords)
            open_q = np.asarray(gripper.open_q if gripper is not None else handle.gripper_open_q, dtype=np.float32)
            closed_q = np.asarray(
                gripper.closed_q if gripper is not None else handle.gripper_closed_q, dtype=np.float32
            )
            home = (
                np.asarray(home_q, dtype=np.float64).reshape(-1)[:ARM_DOF].copy()
                if home_q is not None
                else np.asarray(handle.home_q, dtype=np.float64).copy()
            )
            self._coords[name] = _ArmCoords(
                arm=tuple(int(c) for c in handle.arm_coords),
                fingers=tuple(int(c) for c in fingers),
                open_q=open_q,
                closed_q=closed_q,
                span_m=float(gripper.span if gripper is not None else handle.gripper_span),
                home_q=home,
            )
        self._q_host = np.asarray(env.state.joint_q.numpy(), dtype=np.float32).copy()
        self.ticks = 0
        self.late_ticks = 0
        self.on_tick: Callable[[RealYamFacade], None] | None = None
        """Called at the end of every tick, on the owner thread. A viewer's hook."""
        self.recording: list[dict[str, np.ndarray]] | None = None
        """When a list, every tick appends the bridge's targets: the run's command tape."""

    # ------------------------------------------------------------ helpers
    def _gripper(self, name: str):
        embodiment = self.env.scene.embodiment
        return embodiment.grippers.get(name) if embodiment is not None else None

    def _to_real_fraction(self, name: str, sim_fraction: float) -> float:
        crank = self._cranks.get(name)
        if crank is not None:
            gap = float(np.clip(sim_fraction, 0.0, 1.0)) * self._coords[name].span_m
            return crank.fraction_for_width(gap)
        return real_gripper_fraction(
            sim_fraction, sim_span_m=self._coords[name].span_m, real_open_width_m=self._gripper_open_width_m
        )

    def _to_sim_fraction(self, name: str, real_fraction: float) -> float:
        crank = self._cranks.get(name)
        if crank is not None:
            gap = crank.width_for_fraction(real_fraction)
            return float(np.clip(gap / self._coords[name].span_m, 0.0, 1.0))
        return sim_gripper_fraction(
            real_fraction, sim_span_m=self._coords[name].span_m, real_open_width_m=self._gripper_open_width_m
        )

    @property
    def dt(self) -> float:
        return self._dt

    # --------------------------------------------------------------- twin
    def sync_twin(self, measured: dict[str, np.ndarray] | None = None) -> bool:
        """Copy the arms into the twin and refresh its body poses. Owner thread."""
        if measured is None:
            measured = self.bridge.joints()
        if measured is None:
            return False
        env = self.env
        q = self._q_host
        for name in self.arm_names:
            vec = measured.get(self._arm_keys[name])
            if vec is None:
                continue
            coords = self._coords[name]
            q[list(coords.arm)] = np.asarray(vec[:ARM_DOF], dtype=np.float32)
            if coords.fingers:
                closed = 1.0 - self._to_sim_fraction(name, float(vec[ARM_DOF]))
                q[list(coords.fingers)] = coords.open_q + (coords.closed_q - coords.open_q) * closed
        env.state.joint_q.assign(q)
        newton.eval_fk(env.model, env.state.joint_q, env.state.joint_qd, env.state)
        return True

    def _tick(self) -> None:
        """One control period: pace, refresh the twin, count the step, publish."""
        now = time.perf_counter()
        if self._next_tick is None:
            self._next_tick = now
        wait = self._next_tick - now
        if wait > 0.0:
            time.sleep(wait)
        elif wait < -self._dt:
            self.late_ticks += 1
        # Never let lag accumulate past one period: a slow tool call should
        # cost the graph time, not a burst of catch-up ticks afterwards.
        self._next_tick = max(self._next_tick + self._dt, time.perf_counter() - self._dt)
        self.sync_twin()
        env = self.env
        env.step_count += 1
        env.pipeline.sim_time += self._dt
        self.ticks += 1
        self.publish_step(0.0, False, False, {})
        if self.recording is not None:
            self.recording.append(self.bridge.targets())
        if self.on_tick is not None:
            self.on_tick(self)

    # ------------------------------------------------------------ commands
    def _send(self, name: str) -> None:
        """This arm's held joint target and gripper command, onto the bridge."""
        arm_id = self.arm_names.index(name)
        held = self._held.get(arm_id)
        if held is None:
            measured = self.bridge.measured() or {}
            vec = measured.get(self._arm_keys[name])
            if vec is None:
                return
            held = np.asarray(vec[:ARM_DOF], dtype=np.float32)
            self._held[arm_id] = held.copy()
        gripper = self._gripper(name)
        sim_open = 1.0 - float(gripper.command) if gripper is not None else 1.0
        self.bridge.command(self._arm_keys[name], held[:ARM_DOF], self._to_real_fraction(name, sim_open))

    def _send_all(self) -> None:
        for name in self.arm_names:
            self._send(name)

    def apply_joint_action(self, joints: np.ndarray, arm_id: int = 0) -> None:
        """Command one arm's joint targets, holding the others. Owner thread."""
        values = np.asarray(joints, dtype=np.float32).reshape(-1)
        self._held[int(arm_id)] = values.copy()
        self._send_all()
        self._tick()

    def apply_multi_joint_action(self, frame: dict[int, np.ndarray]) -> None:
        """Command several arms' joint targets in one step. Owner thread."""
        for arm_id, values in frame.items():
            self._held[int(arm_id)] = np.asarray(values, dtype=np.float32).reshape(-1).copy()
        self._send_all()
        self._tick()

    def _step_holding(self) -> None:
        """Re-issue every arm's last command and advance one period."""
        self._send_all()
        self._tick()

    def step_hold(self) -> None:
        """The driver loop's step: hold and tick, on the owner thread."""
        self._step_holding()

    # ------------------------------------------------------ timed streaming
    def _setpoint(self, arm_id: int) -> np.ndarray:
        """The arm's last COMMANDED joints (measured only before the first command).

        Moves start here, not from the measured pose: under gravity the arm
        sits below its setpoint, and restarting each move from where it sags to
        snaps the setpoint down and ramps it out again, once per move -- the
        saw-tooth grasp-anything-agent's yam_backend documents.
        """
        held = self._held.get(int(arm_id))
        if held is not None:
            return np.asarray(held, dtype=np.float64)[:ARM_DOF].copy()
        measured = self.bridge.joints() or {}
        vec = measured.get(self._arm_keys[self._arm(arm_id)])
        return np.asarray(vec[:ARM_DOF], dtype=np.float64).copy()

    def _tcp_path(self, arm_id: int, q_path: np.ndarray) -> np.ndarray | None:
        """Tool-centre positions along a joint path, from a separate copy of the twin's model."""
        with self._fk_lock:
            if self._fk is None:
                try:
                    from .plan_fk import PlanFK  # noqa: PLC0415

                    self._fk = PlanFK(self.env)
                except Exception:  # noqa: BLE001 -- no Cartesian cap then, the joint one still holds
                    logger.warning("no FK for timed streaming; capping joint speed only", exc_info=True)
                    self._fk = False
            if not self._fk:
                return None
            name = self._arm(arm_id)
            return np.array([self._fk.chain(name, q)[1] for q in q_path])

    def stream_timed(self, waypoints: Any, arm_id: int = 0) -> float:
        """Follow a joint path as ONE timed trajectory; returns its duration [s].

        Ported from grasp-anything-agent (``yam_control/yam_backend.py``
        ``stream_joint_path`` and ``agent/primitives.py``'s timing): each hop
        lasts the longer of its tool-centre distance over ``max_tcp_speed`` and
        its largest joint change over ``max_joint_speed``, the whole move at
        least ``min_move_s``; one minimum-jerk progress profile runs over the
        whole piecewise-linear path (smooth start and stop, no stop-and-go at
        waypoints); one setpoint per control tick; the path starts from the
        arm's last commanded setpoint.
        """
        q_path = np.asarray(waypoints, dtype=np.float64).reshape(len(waypoints), -1)[:, :ARM_DOF]
        q_path = np.vstack([self._setpoint(arm_id), q_path[1:] if len(q_path) > 1 else q_path])
        jhop = np.abs(np.diff(q_path, axis=0)).max(axis=1) / max(self.max_joint_speed, 1.0e-3)
        durations = jhop
        tcp = self._tcp_path(arm_id, q_path)
        if tcp is not None:
            durations = np.maximum(durations, np.linalg.norm(np.diff(tcp, axis=0), axis=1) / max(self.max_tcp_speed, 1.0e-3))
        total = float(durations.sum())
        if total < self.min_move_s:
            durations = durations * (self.min_move_s / max(total, 1.0e-6)) if total > 0 else np.full(len(durations), self.min_move_s / max(len(durations), 1))
            total = self.min_move_s
        knots = np.concatenate([[0.0], np.cumsum(durations)])
        n = max(1, int(np.ceil(total * self.control_hz)))
        # Peak speeds of the timed path: the minimum-jerk profile peaks at 1.875x
        # its mean rate, on the hop that has the least time per unit motion.
        peak_q = float((np.abs(np.diff(q_path, axis=0)).max(axis=1) / np.maximum(durations, 1e-9)).max()) * 1.875
        peak_v = (float((np.linalg.norm(np.diff(tcp, axis=0), axis=1) / np.maximum(durations, 1e-9)).max()) * 1.875
                  if tcp is not None else float("nan"))
        logger.info(
            "timed move, arm %d: %d waypoints over %.2f s; peak joint %.2f rad/s, peak hand %.3f m/s",
            arm_id, len(q_path), total, peak_q, peak_v,
        )
        for i in range(1, n + 1):
            tau = i / n
            v = total * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)  # minimum-jerk progress
            k = min(int(np.searchsorted(knots, v, side="right")) - 1, len(q_path) - 2)
            a = (v - knots[k]) / max(knots[k + 1] - knots[k], 1e-9)
            self.bus.call(self.apply_joint_action, (1 - a) * q_path[k] + a * q_path[k + 1], arm_id)
        return total

    def stream_joint_trajectory(
        self,
        waypoints: list[list[float]],
        *,
        settle_tolerance: float = 0.01,
        settle_max_steps: int = 60,
        arm_id: int = 0,
    ) -> None:
        """Timed (see :meth:`stream_timed`) when the rig sets ``max_joint_speed``; the sim's per-tick feed otherwise."""
        if self.max_joint_speed <= 0.0 or not waypoints:
            super().stream_joint_trajectory(
                waypoints, settle_tolerance=settle_tolerance, settle_max_steps=settle_max_steps, arm_id=arm_id
            )
            return
        self.stream_timed(waypoints, arm_id)
        self.move_to_joints_blocking(
            np.asarray(waypoints[-1], dtype=np.float64), tolerance=settle_tolerance, max_steps=settle_max_steps,
            arm_id=arm_id,
        )

    def move_to_joints_blocking(
        self,
        target: np.ndarray,
        *,
        tolerance: float = 0.01,
        max_steps: int = 120,
        arm_id: int = 0,
    ) -> None:
        """Drive one arm to a joint target until it arrives or settles.

        The sim facade's loop, plus the real arm's second exit: the joint
        error has stopped changing for a settle window (see :func:`settled`).
        ``max_steps == 0`` is the runtime's fire-and-forget contract.
        """
        goal = np.asarray(target, dtype=np.float64).reshape(-1)
        if max_steps == 0:
            self.bus.call(self.apply_joint_action, goal, arm_id)
            return
        # A long direct move (go_home, a joint target) is timed like a streamed
        # one instead of being left to the hardware's per-joint speed clamp,
        # which bends the path whenever it binds.
        if self.max_joint_speed > 0.0 and float(np.abs(goal[:ARM_DOF] - self._setpoint(arm_id)).max()) > 0.02:
            self.stream_timed([self._setpoint(arm_id), goal[:ARM_DOF]], arm_id)
        name = self._arm(arm_id)
        command = goal.copy()
        bias = np.zeros_like(goal)
        corrections = 0
        errors: list[float] = []
        for step in range(int(max_steps)):
            self.bus.call(self.apply_joint_action, command, arm_id)
            residual = self.bus.call(self._joint_residual, name, goal)
            error = float(np.linalg.norm(residual))
            errors.append(error)
            if step > 0 and error < tolerance:
                return
            if settled(errors, self.settle_ticks, self.settle_epsilon_rad):
                if corrections >= self.max_corrections or not np.all(np.isfinite(residual)):
                    return
                # Settled short of the goal: the servo's steady-state error.
                # Push the command by it -- bounded -- and settle again. The
                # corrected command is what apply_joint_action holds, so the
                # arm keeps the goal after this returns.
                bias = np.clip(bias - residual[: len(bias)], -self.bias_max_rad, self.bias_max_rad)
                command = goal + bias
                corrections += 1
                self.corrections += 1
                errors.clear()

    def _joint_residual(self, arm: str, goal: np.ndarray) -> np.ndarray:
        """Measured minus goal, per joint [rad]. Owner thread."""
        measured = self.bridge.joints() or {}
        vec = measured.get(self._arm_keys[arm])
        n = min(ARM_DOF, len(goal))
        if vec is None:
            return np.full(n, np.inf)
        return np.asarray(vec[:n], dtype=np.float64) - np.asarray(goal[:n], dtype=np.float64)

    @property
    def stale_arms(self) -> list[str]:
        """Arms whose state has stopped arriving, by wire key."""
        stale = getattr(self.bridge, "stale_arms", None)
        return list(stale()) if callable(stale) else []

    def _joint_error(self, arm: str, goal: np.ndarray) -> float:
        measured = self.bridge.joints() or {}
        vec = measured.get(self._arm_keys[arm])
        if vec is None:
            return float("inf")
        n = min(ARM_DOF, len(goal))
        return float(np.linalg.norm(np.asarray(vec[:n], dtype=np.float64) - np.asarray(goal[:n], dtype=np.float64)))

    def _write_gripper(self, arm_id: int) -> None:
        name = self._arm(arm_id)
        gripper = self._gripper(name)
        if gripper is not None:
            gripper.command = 1.0 - self._gripper_fraction.get(int(arm_id), 1.0)
            gripper.apply(self.env.control.joint_target_q)
        self._send(name)

    def ease_to(
        self,
        arm_targets: dict[int, np.ndarray],
        seconds: float,
        *,
        settle_s: float = 2.0,
        tolerance: float = 0.02,
        stop: threading.Event | None = None,
    ) -> dict[int, float]:
        """Move every named arm to its target along a straight joint-space line.

        For homing and other moves the graph did not plan: a step input would
        have the arms lunge at the bridge's speed ceiling. Owner thread, and
        deliberately not through the bus, so it still works on the exit path
        after the graph's bus has closed.

        Returns:
            Each arm's remaining joint error [rad] when the settle ended.
        """
        seconds = max(float(seconds), self._dt)
        count = max(2, int(round(seconds / self._dt)))
        starts: dict[int, np.ndarray] = {}
        goals: dict[int, np.ndarray] = {}
        for arm_id, target in arm_targets.items():
            start = self._held.get(int(arm_id))
            if start is None:
                measured = self.bridge.joints() or {}
                vec = measured.get(self._arm_keys[self._arm(int(arm_id))])
                if vec is None:
                    continue
                start = vec[:ARM_DOF]
            starts[int(arm_id)] = np.asarray(start, dtype=np.float64)[:ARM_DOF]
            goals[int(arm_id)] = np.asarray(target, dtype=np.float64)[:ARM_DOF]
        if not goals:
            return {}
        for alpha in np.linspace(0.0, 1.0, count)[1:]:
            if (stop is not None and stop.is_set()) or self.stale_arms:
                break
            self.apply_multi_joint_action(
                {arm_id: starts[arm_id] + (goals[arm_id] - starts[arm_id]) * alpha for arm_id in goals}
            )
        errors: dict[int, float] = {}
        for _ in range(max(1, int(settle_s / self._dt))):
            if (stop is not None and stop.is_set()) or self.stale_arms:
                break
            self._step_holding()
            errors = {arm_id: self._joint_error(self._arm(arm_id), goal) for arm_id, goal in goals.items()}
            if all(err < tolerance for err in errors.values()):
                break
        return errors

    def replay(
        self,
        tape: list[dict[str, np.ndarray]],
        *,
        ease_in_s: float = 5.0,
        stop: threading.Event | None = None,
    ) -> int:
        """Re-issue a recorded command tape, one frame per tick. Owner thread.

        The tape is what :attr:`recording` collected: per tick, every arm's
        ``[joint1..6, gripper]`` target as the bridge saw it. The arms are
        first eased to the tape's first frame, so a tape recorded from a
        different starting pose does not begin with a jump.

        Returns:
            How many frames were issued (fewer than the tape's length if stopped).
        """
        if not tape:
            return 0
        first = tape[0]
        self.ease_to(
            {
                arm_id: np.asarray(first[self._arm_keys[name]][:ARM_DOF], dtype=np.float64)
                for arm_id, name in enumerate(self.arm_names)
                if self._arm_keys[name] in first
            },
            ease_in_s,
            stop=stop,
        )
        issued = 0
        for frame in tape:
            if (stop is not None and stop.is_set()) or self.stale_arms:
                break
            for arm_id, name in enumerate(self.arm_names):
                vec = frame.get(self._arm_keys[name])
                if vec is None:
                    continue
                self._held[arm_id] = np.asarray(vec[:ARM_DOF], dtype=np.float32)
                gripper = self._gripper(name)
                if gripper is not None:
                    gripper.command = 1.0 - self._to_sim_fraction(name, float(vec[ARM_DOF]))
                    gripper.apply(self.env.control.joint_target_q)
            self._send_all()
            self._tick()
            issued += 1
        return issued

    def home_targets(self) -> dict[int, np.ndarray]:
        """Every arm's home posture by runtime arm id: the rig's ``home_q``, else the embodiment's."""
        return {arm_id: self._coords[name].home_q.copy() for arm_id, name in enumerate(self.arm_names)}

    def rewind(self) -> dict[str, Any]:
        """Start the step count over without re-seeding from the arms.

        For the moment after a start-posture ease: the holds and the gripper
        already say where the arms were sent, and on a disarmed bridge the twin
        is *there* while the arms are not -- re-seeding would snap the twin
        back to the arms and hand the graph the pose it was meant to leave.
        """
        env = self.env
        env.step_count = 0
        env.pipeline.sim_time = 0.0
        env.termination_request = None
        self._sim_step_count = 0
        self._current_done = False
        self._last_reward = 0.0
        self._next_tick = None
        self._camera_frames(refresh=True)
        return {}

    # ---------------------------------------------------------- observation
    def _proprioception(self, obs: Any = None) -> dict[str, Any]:
        del obs
        env = self.env
        proprio = env.scene.embodiment.observe(env.state) if env.scene.embodiment is not None else {}
        out: dict[str, Any] = {}
        for arm_id, name in enumerate(self.arm_names):
            joints = np.asarray(proprio.get(f"{name}/joint_q", np.zeros(0)), dtype=np.float64)
            grip_closed = float(proprio.get(f"{name}/gripper", 0.0))
            out[f"robot_joint_pos_{arm_id}"] = np.append(joints, 1.0 - grip_closed)
            pose = np.asarray(proprio.get(f"{name}/ee_pose", np.zeros(7)), dtype=np.float64)
            out[f"robot_cartesian_pos_{arm_id}"] = np.concatenate([pose[:3], quat_xyzw_to_wxyz(pose[3:7])])
        return out

    def _camera_frames(self, refresh: bool) -> dict[str, dict[str, np.ndarray]]:
        if refresh or not self._last_frames:
            frames = self.rig.frames()
            self._last_frames = {
                camera: frames[stream] for camera, stream in self._camera_streams.items() if stream in frames
            }
            self.env.frames = dict(self._last_frames)
        return self._last_frames

    def _observation(self, *, refresh_cameras: bool = False) -> dict[str, Any]:
        env = self.env
        out = self._proprioception()
        frames = self._camera_frames(refresh_cameras)
        body_q = np.asarray(env.state.body_q.numpy(), dtype=np.float64) if frames else None
        for spec in env.cameras:
            frame = frames.get(spec.name)
            if frame is None:
                continue
            block: dict[str, Any] = {"images": {"rgb": frame.get("rgb")}}
            depth = frame.get("depth")
            if depth is not None:
                # Both keys, for the same reason the sim facade sets both: the
                # runtime's CameraFrame reads images.depth, the wire convention
                # is depth_data, and a block with only one of them fails late.
                block["images"]["depth"] = depth
                block["depth_data"] = depth
            block["intrinsics"] = np.asarray(self.rig.intrinsics(self._camera_streams[spec.name]), dtype=np.float64)
            xform = xform_from_matrix(spec.pose_on_body(body_q))
            block["pose"] = np.concatenate([xform[:3], quat_xyzw_to_wxyz(xform[3:7])])
            out[spec.name] = block
        out["instruction"] = str(getattr(env.episode, "instruction", "") or "")
        return out

    def publish_step(self, reward: float, terminated: bool, truncated: bool, info: dict[str, Any]) -> None:
        env = self.env
        self._sim_step_count = env.step_count
        self._last_reward = float(reward)
        self._current_done = bool(terminated or truncated)
        self.bus.publish(
            SimSnapshot(
                step=env.step_count,
                sim_time=env.sim_time,
                obs=self._observation(),
                body_q=np.asarray(env.state.body_q.numpy(), dtype=np.float64),
                info=dict(info),
                frames=dict(self._last_frames),
            )
        )

    # ------------------------------------------------------------ lifecycle
    def reset(self, episode_id: int | None = None) -> dict[str, Any]:
        """Take the arms where they are as the start. No scene reset: the bench is what it is."""
        del episode_id
        if not self.bridge.wait_for_observation(timeout=self.connect_timeout_s):
            raise RuntimeError(f"no observation from the arms within {self.connect_timeout_s:.0f} s")
        measured = self.bridge.seed_hold()
        env = self.env
        for arm_id, name in enumerate(self.arm_names):
            vec = measured[self._arm_keys[name]]
            self._held[arm_id] = np.asarray(vec[:ARM_DOF], dtype=np.float32)
            sim_open = self._to_sim_fraction(name, float(vec[ARM_DOF]))
            self._gripper_fraction[arm_id] = sim_open
            gripper = self._gripper(name)
            if gripper is not None:
                gripper.command = 1.0 - sim_open
                gripper.apply(env.control.joint_target_q)
        self.sync_twin(measured)
        env.step_count = 0
        env.pipeline.sim_time = 0.0
        env.termination_request = None
        self._sim_step_count = 0
        self._current_done = False
        self._last_reward = 0.0
        self._next_tick = None
        self._last_frames = {}
        self._camera_frames(refresh=True)
        return {}

    def compute_reward(self) -> float:
        return 0.0

    def task_completed(self) -> bool:
        """Nothing on the bench scores itself; a graph reads False and decides for itself."""
        return False

    def close(self) -> None:
        self.bus.close()
