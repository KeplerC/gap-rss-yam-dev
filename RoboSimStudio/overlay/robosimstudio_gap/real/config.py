# SPDX-License-Identifier: Apache-2.0
"""The rig file: everything about one physical cell that the code must not know.

Which arm is on which wire key and CAN interface, which camera serial plays
which role in the task's rig, where the controllers checkout is and which
session it should run, how fast to tick, whether to home on exit. One YAML
per bench, in ``configs/real/``; the code reads it and nothing else names a
serial number.

.. code-block:: yaml

    controllers_dir: ../controllers            # relative to this file
    session_config: configs/yam/yam_bimanual_gap_client.yaml   # relative to controllers_dir
    session_env: {YAM_RIGHT_CAN: can0, YAM_LEFT_CAN: can1}     # exported to rr-session
    bridge: {host: 127.0.0.1, port: 9000, republish_hz: 100}
    control_hz: null                           # null = the task's own control rate
    arms:
      - {name: right, bridge_key: right, can_interface: can_follow_r, adapter_serial: "..."}
      - {name: left,  bridge_key: left,  can_interface: can_follow_l, adapter_serial: "..."}
    cameras:
      - {name: overhead,    serial: "...", width: 1280, height: 720, fps: 15, depth: {min_m: 0.1, max_m: 0.75, gain: auto}}
      - {name: right_wrist, serial: "...", width: 640,  height: 480, fps: 15, depth: {min_m: 0.05, max_m: 0.6}}
    gripper: {open_width_m: null}              # jaw gap at fraction 1.0 on the real hand
    motion:                                    # when a real move counts as done
      settle_window_s: 0.25                    # error stopped changing for this long = settled
      settle_epsilon_rad: 0.002                # ...by less than this (joint moves)
      settle_epsilon_m: 0.0005                 # ...by less than this (Cartesian servo)
      arrival_tolerance_m: 0.015               # a settled servo this close counts as reached
    stale_after_s: 0.5                         # an arm silent this long stops the run
    homing:
      at_start: true                           # ease to home before a run
      on_exit: true                            # ease to home after a run
      seconds: 5.0
      home_q: [0, 0, 0, 0, 0, 0]               # THE home: robot.go_home, run start and end; null = the embodiment's

``arms[].name`` and ``cameras[].name`` are the *task's* names -- the arms the
embodiment declares and the cameras its rig declares -- which is how a graph
that asks for ``right_wrist`` gets the right physical camera.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["ArmConfig", "CameraConfig", "GripperConfig", "HomingConfig", "MotionConfig", "RigConfig", "load_rig_config"]


@dataclass(frozen=True)
class ArmConfig:
    """One arm: the task's name for it, and how the hardware side addresses it."""

    name: str
    bridge_key: str = ""
    can_interface: str = ""
    adapter_serial: str = ""
    joint_offsets_deg: tuple[float, ...] | None = None
    """``q_model = q_encoder + offset`` per joint [deg]: the encoder-zero correction
    a calibration fitted against the twin's arm model. ``None`` is all zeros."""

    def __post_init__(self) -> None:
        if not self.bridge_key:
            object.__setattr__(self, "bridge_key", self.name)


@dataclass(frozen=True)
class CameraConfig:
    """One camera: the task rig's name for it, and the physical stream behind it."""

    name: str
    serial: str
    kind: str = "realsense"
    """``realsense`` or ``zed`` (see :class:`~robosimstudio_gap.real.cameras.StreamSpec`)."""
    python: str = ""
    """For a ZED: an interpreter with the ZED SDK's pyzed."""
    args: tuple[str, ...] = ()
    """For a ZED: extra arguments to its stream helper (see ``zed_server``)."""
    width: int = 640
    height: int = 480
    fps: int = 15
    depth_min_m: float = 0.0
    depth_max_m: float = 0.0
    spatial: bool = False
    temporal: bool = False
    depth_gain: float | str | None = None
    """``"auto"`` solves a range gain from the work surface at startup (a
    world-fixed camera that sees it); a number applies that gain; ``None``
    applies none. See :mod:`~robosimstudio_gap.real.depth_calibration`."""


@dataclass(frozen=True)
class GripperConfig:
    """How the real hand's 0..1 fraction relates to the sim hand's.

    ``open_width_m`` is the jaw gap at fraction 1.0 on the real hand. ``None``
    means the same as the sim hand's span, i.e. fractions map one to one. A
    driver whose limits stop short of full open (a fixed ``gripper_limits`` in
    the robot config) reports 1.0 at a narrower gap; measure it once with
    calipers and state it here, and ``robot.set_grip`` widths come out right.
    """

    open_width_m: float | None = None
    crank_limits: dict[str, tuple[float, float]] | None = None
    """Per arm name, ``[closed, open]`` motor angles of an i2rt crank hand -- the
    driver's own gripper limits. Set, the real fraction is mapped through the
    crank law (:class:`~robosimstudio_gap.real.crank.CrankJaw`) instead of a
    linear scale, and ``open_width_m`` (when given) is the crank's stroke."""
    crank_motor_reading_offset: float = 0.174


@dataclass(frozen=True)
class MotionConfig:
    """When a real move counts as finished.

    A sim arm converges inside the graph's tolerances in a few ticks; a real
    arm under gravity settles a few millimetres or milliradians short of the
    goal and then never moves again, and a wait that only ends inside the
    tolerance ends at its timeout instead. These say when "it has stopped
    moving" is the answer: the error has changed by less than the epsilon for
    the whole window. ``arrival_tolerance_m`` is how close a settled servo
    must be to report the goal as reached rather than merely settled.
    """

    settle_window_s: float = 0.25
    settle_epsilon_rad: float = 0.002
    settle_epsilon_m: float = 0.0005
    arrival_tolerance_m: float = 0.015
    correct_steady_state: bool = True
    """After a joint move settles short of its goal, push the command by the
    residual and settle again, up to ``max_corrections`` times and never more
    than ``bias_max_rad`` per joint: the correction a servo with an integral
    term would make, done at the move's level where it is bounded and visible.
    The corrected command stays in the hold, so the arm keeps the goal."""
    max_corrections: int = 3
    bias_max_rad: float = 0.15
    max_joint_speed: float = 0.0
    """Timed streaming [rad/s]: each hop of a streamed trajectory gets at least
    its largest joint change over this. 0 keeps the sim's one waypoint per tick,
    which ties a move's speed to how many waypoints its planner produced."""
    max_tcp_speed: float = 0.1
    """Timed streaming [m/s]: each hop gets at least its tool-centre distance over this."""
    min_move_s: float = 0.8
    """Timed streaming: no move is shorter than this."""


@dataclass(frozen=True)
class HomingConfig:
    """The arms' home posture, and when they are eased to it (over ``seconds``).

    ``home_q`` is *the* home on this bench: what the graph's ``robot.go_home``
    drives to, where a run starts (``at_start``) and ends (``on_exit``), and
    what the page's Home button goes to -- so it should be the posture the
    arms rest in and may lose torque in. ``None`` uses the embodiment's home,
    the raised posture a sim episode begins from. A graph makes its height
    judgements from the pose it starts in, so changing home changes the
    run; on a YAM the folded all-zero rest is the posture the arms live in.
    """

    at_start: bool = True
    on_exit: bool = True
    seconds: float = 5.0
    home_q: tuple[float, ...] | None = None


@dataclass(frozen=True)
class RigConfig:
    path: Path
    arms: tuple[ArmConfig, ...]
    cameras: tuple[CameraConfig, ...]
    controllers_dir: Path
    session_config: str
    session_env: dict[str, str] = field(default_factory=dict)
    bridge_host: str = "127.0.0.1"
    bridge_port: int = 9000
    republish_hz: float = 100.0
    control_hz: float | None = None
    gripper: GripperConfig = field(default_factory=GripperConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    homing: HomingConfig = field(default_factory=HomingConfig)
    warmup_frames: int = 15
    connect_timeout_s: float = 120.0
    stale_after_s: float = 0.5

    @property
    def arm_keys(self) -> dict[str, str]:
        """Task arm name -> wire key."""
        return {arm.name: arm.bridge_key for arm in self.arms}

    @property
    def camera_names(self) -> tuple[str, ...]:
        return tuple(camera.name for camera in self.cameras)


def _depth_gain(value: Any) -> float | str | None:
    if value in (None, "", False):
        return None
    if isinstance(value, str):
        if value.strip().lower() == "auto":
            return "auto"
        return float(value)
    return float(value)


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ValueError(f"{where}: missing required field {key!r}")
    return mapping[key]


def load_rig_config(path: str | Path) -> RigConfig:
    """Read a rig file. Relative paths inside it resolve against its own directory."""
    import yaml  # noqa: PLC0415

    path = Path(path).expanduser().resolve()
    with path.open() as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    where = str(path)

    arms = tuple(
        ArmConfig(
            name=str(_require(entry, "name", f"{where} arms[{i}]")),
            bridge_key=str(entry.get("bridge_key", "") or ""),
            can_interface=str(entry.get("can_interface", "") or ""),
            adapter_serial=str(entry.get("adapter_serial", "") or ""),
            joint_offsets_deg=(
                None
                if entry.get("joint_offsets_deg") in (None, "")
                else tuple(float(v) for v in entry["joint_offsets_deg"])
            ),
        )
        for i, entry in enumerate(_require(raw, "arms", where))
    )
    cameras = tuple(
        CameraConfig(
            name=str(_require(entry, "name", f"{where} cameras[{i}]")),
            serial=str(_require(entry, "serial", f"{where} cameras[{i}]")),
            kind=str(entry.get("kind", "realsense") or "realsense"),
            python=str(entry.get("python", "") or ""),
            args=tuple(str(a) for a in (entry.get("args") or ())),
            width=int(entry.get("width", 640)),
            height=int(entry.get("height", 480)),
            fps=int(entry.get("fps", 15)),
            depth_min_m=float((entry.get("depth") or {}).get("min_m", 0.0) or 0.0),
            depth_max_m=float((entry.get("depth") or {}).get("max_m", 0.0) or 0.0),
            spatial=bool((entry.get("depth") or {}).get("spatial", False)),
            temporal=bool((entry.get("depth") or {}).get("temporal", False)),
            depth_gain=_depth_gain((entry.get("depth") or {}).get("gain")),
        )
        for i, entry in enumerate(raw.get("cameras", []) or [])
    )
    if not arms:
        raise ValueError(f"{where}: at least one arm is required")
    bridge = raw.get("bridge", {}) or {}
    gripper = raw.get("gripper", {}) or {}
    motion = raw.get("motion", {}) or {}
    homing = raw.get("homing", {}) or {}
    controllers_dir = Path(str(_require(raw, "controllers_dir", where))).expanduser()
    if not controllers_dir.is_absolute():
        controllers_dir = (path.parent / controllers_dir).resolve()
    control_hz = raw.get("control_hz")
    return RigConfig(
        path=path,
        arms=arms,
        cameras=cameras,
        controllers_dir=controllers_dir,
        session_config=str(_require(raw, "session_config", where)),
        session_env={str(k): str(v) for k, v in (raw.get("session_env", {}) or {}).items()},
        bridge_host=str(bridge.get("host", "127.0.0.1")),
        bridge_port=int(bridge.get("port", 9000)),
        republish_hz=float(bridge.get("republish_hz", 100.0)),
        control_hz=None if control_hz in (None, "", 0) else float(control_hz),
        gripper=GripperConfig(
            open_width_m=None if gripper.get("open_width_m") in (None, "") else float(gripper["open_width_m"]),
            crank_limits=(
                None
                if not (gripper.get("crank") or {}).get("limits")
                else {
                    str(arm): (float(pair[0]), float(pair[1]))
                    for arm, pair in gripper["crank"]["limits"].items()
                }
            ),
            crank_motor_reading_offset=float((gripper.get("crank") or {}).get("motor_reading_offset", 0.174)),
        ),
        motion=MotionConfig(
            settle_window_s=float(motion.get("settle_window_s", 0.25)),
            settle_epsilon_rad=float(motion.get("settle_epsilon_rad", 0.002)),
            settle_epsilon_m=float(motion.get("settle_epsilon_m", 0.0005)),
            arrival_tolerance_m=float(motion.get("arrival_tolerance_m", 0.015)),
            correct_steady_state=bool(motion.get("correct_steady_state", True)),
            max_corrections=int(motion.get("max_corrections", 3)),
            bias_max_rad=float(motion.get("bias_max_rad", 0.15)),
            max_joint_speed=float(motion.get("max_joint_speed", 0.0) or 0.0),
            max_tcp_speed=float(motion.get("max_tcp_speed", 0.1)),
            min_move_s=float(motion.get("min_move_s", 0.8)),
        ),
        stale_after_s=float(raw.get("stale_after_s", 0.5)),
        homing=HomingConfig(
            at_start=bool(homing.get("at_start", True)),
            on_exit=bool(homing.get("on_exit", True)),
            seconds=float(homing.get("seconds", 5.0)),
            home_q=None if homing.get("home_q") in (None, "") else tuple(float(v) for v in homing["home_q"]),
        ),
        warmup_frames=int(raw.get("warmup_frames", 15)),
        connect_timeout_s=float(raw.get("connect_timeout_s", 120.0)),
    )
