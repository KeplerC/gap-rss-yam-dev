# SPDX-License-Identifier: Apache-2.0
"""One bench, alive: the twin, the bridge, the cameras, the session, and the loop.

:class:`RealCell` assembles what a rig file describes and owns its lifetime;
:func:`run_graph` is the driver loop that runs one graph over it. The command
line (``tools/real_run.py``) and the studio page (``tools/real_studio.py``) are
two front ends over these, so a run started from a button and a run started
from a shell are the same run.

**The owner thread.** Everything that touches the twin -- ticking, syncing,
homing, the viewer -- happens on the thread that calls :func:`run_graph` or
:meth:`RealCell.home`. The graph's node scripts run on their own threads and
reach the twin through the bus, which that same thread pumps. Nothing here
is safe to call from a second thread while a run is in progress; a front end
that wants to interrupt one sets the ``stop`` event it passed in.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from robosimstudio.core.bus import SimBus

from .bridge import FakeBridge, YamBridge
from .cameras import RealSenseRig, StreamSpec, TwinRenderRig
from .config import RigConfig
from .depth_calibration import DepthGainFit, fit_depth_gain
from .facade import RealYamFacade
from .policy import PolicyGraphReal

logger = logging.getLogger(__name__)

__all__ = ["RealCell", "RunSummary", "SessionProcess", "check_names", "make_twin", "resolve_graph", "run_graph"]


# ---------------------------------------------------------------------------
# What to run
# ---------------------------------------------------------------------------
def resolve_graph(path: str | Path, log: Callable[[str], None] = print) -> Path:
    """A workflow directory from a workflow dir, a gsl iteration dir, or a gsl run dir.

    A run directory's best-evaluated iterate is taken (``state.json``'s
    ``best_eval_iteration``), else its last iterate.
    """
    path = Path(path).expanduser().resolve()
    if (path / "workflow.json").is_file():
        return path
    if (path / "workflow" / "workflow.json").is_file():
        return path / "workflow"
    iterations = path / "iterations"
    if iterations.is_dir():
        state_path = path / "state.json"
        if state_path.is_file():
            try:
                best = int(json.loads(state_path.read_text()).get("best_eval_iteration", -1))
            except (ValueError, TypeError, OSError):
                best = -1
            candidate = iterations / f"k{best:03d}" / "workflow"
            if best >= 0 and (candidate / "workflow.json").is_file():
                log(f"[graph] {path.name}: best-evaluated iterate k{best:03d}")
                return candidate
        candidates = sorted(iterations.glob("k*/workflow/workflow.json"))
        if candidates:
            chosen = candidates[-1].parent
            log(f"[graph] {path.name}: no evaluated iterate recorded; taking the last one, {chosen.parent.name}")
            return chosen
    raise SystemExit(f"--graph {path}: not a workflow directory, an iteration, or a gap-self-learning run")


def make_twin(
    task: str,
    *,
    task_roots: tuple[str, ...] = (),
    render: bool = False,
    device: str | None = None,
    max_steps: int = 0,
    episode: int = 0,
) -> Any:
    """The task's environment, built and reset once, to serve as the twin.

    Args:
        render: Build the task's renderer, for a run whose cameras are the
            twin's own (:class:`~robosimstudio_gap.real.cameras.TwinRenderRig`).
        episode: Which episode draw the twin's scene takes. Irrelevant on
            hardware -- the bench is what it is -- and the scene a rendered
            stand-in shows.
    """
    from robosimstudio.roots import add_task_root  # noqa: PLC0415
    from robosimstudio_bench.envs.env import Env  # noqa: PLC0415

    for root in task_roots:
        add_task_root(root)
    env = Env(task, renderer="tiled" if render else "", device=device, max_steps=max_steps)
    env.reset(episode)
    return env


def check_names(env: Any, rig: RigConfig) -> None:
    """The rig file must name every arm the task has, and only cameras its rig has."""
    from robosimstudio.arms import arm_order  # noqa: PLC0415

    arms = list(arm_order(env))
    missing = [name for name in arms if name not in rig.arm_keys]
    if missing:
        raise SystemExit(f"the rig names no bridge key for arm(s) {missing}; the task's arms are {arms}")
    cameras = [c.name for c in env.cameras]
    unknown = [name for name in rig.camera_names if name not in cameras]
    if unknown:
        raise SystemExit(f"the rig names camera(s) {unknown} the task's rig does not have; it has {cameras}")


def check_can_adapters(rig: RigConfig) -> None:
    """Refuse before rr-session drives anything if an arm's CAN interface is the wrong adapter.

    Kernel CAN names follow USB enumeration and can swap between boots, and a
    swapped pair sends one arm's targets to the other. An arm whose rig entry
    names an ``adapter_serial`` is checked against the adapter actually behind
    its ``can_interface``.
    """
    for arm in rig.arms:
        if not (arm.adapter_serial and arm.can_interface):
            continue
        device = Path(f"/sys/class/net/{arm.can_interface}/device").resolve()
        found = ""
        for candidate in (device.parent / "serial", device / "serial"):
            try:
                found = candidate.read_text().strip()
                break
            except OSError:
                continue
        if found and found != arm.adapter_serial:
            raise SystemExit(
                f"{arm.name} arm: {arm.can_interface} is adapter {found}, the rig file expects "
                f"{arm.adapter_serial} -- the CAN interfaces have swapped; fix can_interface in the rig "
                f"file and channel in the session's robot configs"
            )


# ---------------------------------------------------------------------------
# rr-session
# ---------------------------------------------------------------------------
class SessionProcess:
    """rr-session in the controllers checkout, in its own process group."""

    def __init__(
        self, controllers_dir: Path, session_config: str, log_path: Path, env: dict[str, str] | None = None
    ) -> None:
        self.controllers_dir = Path(controllers_dir)
        self.session_config = str(session_config)
        self.log_path = Path(log_path)
        self.env = dict(env or {})
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        if not (self.controllers_dir / "pyproject.toml").is_file():
            raise SystemExit(f"controllers checkout not found at {self.controllers_dir}")
        if not (self.controllers_dir / self.session_config).is_file():
            raise SystemExit(f"session config not found: {self.controllers_dir / self.session_config}")
        cmd = ["uv", "run", "--frozen", "rr-session", self.session_config, "--no-tui"]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = self.log_path.open("w")
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.controllers_dir),
            env={**os.environ, **self.env},
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        exported = " ".join(f"{k}={v}" for k, v in self.env.items())
        logger.info(
            "started rr-session %s (pid %d)%s; log: %s",
            self.session_config, self.proc.pid, f" with {exported}" if exported else "", self.log_path,
        )

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self, grace_s: float = 15.0) -> None:
        if self.proc is None:
            return
        for sig, wait in ((signal.SIGINT, grace_s), (signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
            if not self.alive:
                break
            try:
                os.killpg(os.getpgid(self.proc.pid), sig)
            except ProcessLookupError:
                break
            try:
                self.proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                continue
        logger.info("rr-session stopped")


# ---------------------------------------------------------------------------
# The cell
# ---------------------------------------------------------------------------
class RealCell:
    """The rig file's bench, assembled: twin, bridge, cameras, session.

    Args:
        rig: The rig file.
        env: The twin, from :func:`make_twin`.
        hardware: ``False`` fakes the arms and renders the cameras from the
            twin; the whole path with nothing attached.
        launch_session: Start rr-session here. ``False`` when it is already
            running.
        out: Where logs go.
        speed: Tick-rate scale; 0.5 moves at half speed along the same paths.
        max_steps: Step budget the runtime reads; 0 uses the task's.
        tolerate_cameras: A camera that delivers nothing is reported rather
            than fatal (the preflight wants to see everything that is wrong).
    """

    def __init__(
        self,
        rig: RigConfig,
        env: Any,
        *,
        hardware: bool = True,
        launch_session: bool = True,
        out: Path,
        speed: float = 1.0,
        max_steps: int = 0,
        tolerate_cameras: bool = False,
    ) -> None:
        check_names(env, rig)
        self.rig = rig
        self.env = env
        self.hardware = bool(hardware)
        self.launch_session = bool(launch_session) and self.hardware
        self.out = Path(out)
        self.max_steps = int(max_steps)
        self.tolerate_cameras = bool(tolerate_cameras)
        self.control_hz = (rig.control_hz or float(env.task.physics.control_hz)) * float(speed)
        self.camera_streams = {name: name for name in rig.camera_names}
        self.bridge: Any = None
        self.cameras: Any = None
        self.session: SessionProcess | None = None
        self.camera_error: str = ""

    # -------------------------------------------------------------- lifecycle
    def start(self, log: Callable[[str], None] = print) -> RealCell:
        from robosimstudio.arms import arm_order  # noqa: PLC0415

        self.out.mkdir(parents=True, exist_ok=True)
        if self.hardware and not self.tolerate_cameras:
            check_can_adapters(self.rig)
        keys = tuple(self.rig.arm_keys[name] for name in arm_order(self.env))
        if self.hardware:
            self.bridge = YamBridge(
                host=self.rig.bridge_host,
                port=self.rig.bridge_port,
                arms=keys,
                republish_hz=self.rig.republish_hz,
                armed=False,
                stale_after_s=self.rig.stale_after_s,
                joint_offsets={
                    arm.bridge_key: np.radians(arm.joint_offsets_deg)
                    for arm in self.rig.arms
                    if arm.joint_offsets_deg is not None
                },
            )
        else:
            joint_q = np.asarray(self.env.state.joint_q.numpy(), dtype=np.float64)
            initial = {}
            for name in arm_order(self.env):
                coords = list(self.env.handles.arms[name].arm_coords)
                initial[self.rig.arm_keys[name]] = np.concatenate([joint_q[coords], [1.0]])
            self.bridge = FakeBridge(initial, arms=keys)
        # The server is up before the session's bridge agent dials it.
        if self.launch_session:
            self.session = SessionProcess(
                self.rig.controllers_dir, self.rig.session_config, self.out / "session.log", env=self.rig.session_env
            )
            self.session.start()
            log(f"[cell] rr-session started; log: {self.out / 'session.log'}")
        if self.hardware:
            streams = [
                StreamSpec(
                    name=c.name,
                    serial=c.serial,
                    kind=c.kind,
                    python=c.python,
                    args=c.args,
                    width=c.width,
                    height=c.height,
                    fps=c.fps,
                    depth_min_m=c.depth_min_m,
                    depth_max_m=c.depth_max_m,
                    spatial=c.spatial,
                    temporal=c.temporal,
                    depth_gain=c.depth_gain if isinstance(c.depth_gain, float) else None,
                )
                for c in self.rig.cameras
            ]
            self.cameras = RealSenseRig(streams, warmup_frames=self.rig.warmup_frames).start()
        else:
            self.cameras = TwinRenderRig(self.env, self.rig.camera_names).start()
        log("[cell] waiting for the arms" + (" (gripper self-calibration takes a few seconds)" if self.session else ""))
        if not self.bridge.wait_for_observation(timeout=self.rig.connect_timeout_s):
            raise SystemExit(
                f"no observation from the arms within {self.rig.connect_timeout_s:.0f} s"
                + (f"; see {self.out / 'session.log'}" if self.session else "")
            )
        try:
            self.cameras.wait_ready(timeout=30.0)
        except RuntimeError as exc:
            if not self.tolerate_cameras:
                raise
            self.camera_error = str(exc)
            log(f"[cell] {exc}")
        self.calibrate_depth(log)
        return self

    def calibrate_depth(self, log: Callable[[str], None] = print, *, bounds: tuple[float, float] = (0.93, 1.07)) -> None:
        """Solve each ``gain: auto`` camera's depth gain from the work surface.

        Only a world-fixed camera qualifies: the surface must be in view at a
        known pose. A gain outside *bounds* is reported and not applied -- a
        depth camera 7% off is a different problem than a range gain.
        """
        self.depth_fits: dict[str, DepthGainFit] = {}
        surface_z = getattr(self.env.handles, "surface_z", None)
        if surface_z is None:
            return
        body_q = np.asarray(self.env.state.body_q.numpy(), dtype=np.float64)
        frames = self.cameras.frames()
        for camera in self.rig.cameras:
            if camera.depth_gain != "auto":
                continue
            spec = next((c for c in self.env.cameras if c.name == camera.name), None)
            frame = frames.get(camera.name)
            if spec is None or frame is None or frame.get("depth") is None:
                log(f"[cell] depth gain for {camera.name}: no frame to fit on")
                continue
            if spec.parent_body >= 0:
                log(f"[cell] depth gain for {camera.name}: skipped, an eye-in-hand camera does not see the surface at a known pose")
                continue
            fit = fit_depth_gain(frame["depth"], self.cameras.intrinsics(camera.name), spec.pose_on_body(body_q), float(surface_z))
            if fit is None:
                log(f"[cell] depth gain for {camera.name}: the work surface is not visible enough to fit")
                continue
            self.depth_fits[camera.name] = fit
            line = (
                f"[cell] depth gain for {camera.name}: surface read {fit.bias_m * 1000:+.0f} mm off over {fit.pixels} px "
                f"(plane tilt {fit.tilt_deg:.1f} deg, thickness {fit.residual_m * 1000:.1f} mm) -> gain {fit.gain:.4f}"
            )
            if bounds[0] <= fit.gain <= bounds[1]:
                self.cameras.set_depth_gain(camera.name, fit.gain)
                log(line + " applied")
            else:
                log(line + f" NOT applied: outside {bounds}")

    def close(self) -> None:
        """Release everything, the session first, each step regardless of the others.

        The session holds the arms, so it is the one thing that must not be
        orphaned by a teardown that dies partway -- and teardowns do: a second
        Ctrl-C, or the one ``uv run`` forwards after its own, has landed inside
        the camera shutdown and left rr-session running with nobody to stop it.
        """
        steps = (
            ("session", lambda: self.session.stop() if self.session is not None else None),
            ("cameras", lambda: self.cameras.stop() if self.cameras is not None else None),
            ("bridge", lambda: self.bridge.close() if self.bridge is not None else None),
        )
        for name, step in steps:
            try:
                step()
            except BaseException as exc:  # noqa: BLE001 -- a KeyboardInterrupt here must not skip the rest
                logger.warning("closing %s raised %s: %s", name, type(exc).__name__, exc)

    # ---------------------------------------------------------------- arming
    @property
    def armed(self) -> bool:
        return bool(getattr(self.bridge, "armed", False))

    def set_armed(self, armed: bool) -> None:
        """Arm (targets reach the arms) or disarm (they reach the twin only).

        Arming re-seeds the targets from the measured pose first, so a twin
        that a preview left mid-motion cannot become the arms' first target.
        """
        if isinstance(self.bridge, YamBridge):
            self.bridge.set_armed(bool(armed))

    # ---------------------------------------------------------------- pieces
    def facade(self, bus: SimBus) -> RealYamFacade:
        return RealYamFacade(
            self.env,
            bus,
            bridge=self.bridge,
            rig=self.cameras,
            arm_keys=self.rig.arm_keys,
            camera_streams=self.camera_streams,
            control_hz=self.control_hz,
            gripper_open_width_m=self.rig.gripper.open_width_m,
            gripper_cranks=self._cranks(),
            connect_timeout_s=self.rig.connect_timeout_s,
            max_steps=self.max_steps,
            settle_window_s=self.rig.motion.settle_window_s,
            settle_epsilon_rad=self.rig.motion.settle_epsilon_rad,
            home_q=self.rig.homing.home_q,
            max_corrections=self.rig.motion.max_corrections if self.rig.motion.correct_steady_state else 0,
            bias_max_rad=self.rig.motion.bias_max_rad,
            max_joint_speed=self.rig.motion.max_joint_speed,
            max_tcp_speed=self.rig.motion.max_tcp_speed,
            min_move_s=self.rig.motion.min_move_s,
        )

    def _cranks(self) -> dict[str, Any] | None:
        """Per task arm, the crank jaw law, when the rig file says the hands are cranks."""
        limits = self.rig.gripper.crank_limits
        if not limits:
            return None
        from .crank import CrankJaw  # noqa: PLC0415

        stroke = self.rig.gripper.open_width_m
        return {
            name: CrankJaw(
                limits=pair,
                motor_reading_offset=self.rig.gripper.crank_motor_reading_offset,
                **({"stroke_m": float(stroke)} if stroke else {}),
            )
            for name, pair in limits.items()
        }

    def policy(
        self, graph: str | Path, *, trace_dir: str | Path, on_tool: Callable | None = None, **options: Any
    ) -> PolicyGraphReal:
        """A graph policy over this cell. ``options`` are the sim policy's own
        (``perception``, ``ik_backend``, ``motion``, ``settle_steps``, ``bus_timeout``);
        ``on_tool`` sees every tool call's name, arguments and result."""
        motion = self.rig.motion
        return PolicyGraphReal(
            self.env,
            facade_factory=self.facade,
            camera_names=self.rig.camera_names,
            control_hz=self.control_hz,
            on_tool=on_tool,
            servo_options={
                "settle_window_s": motion.settle_window_s,
                "settle_epsilon_m": motion.settle_epsilon_m,
                "arrival_tolerance_m": motion.arrival_tolerance_m,
            },
            graph=str(graph),
            trace_dir=str(trace_dir),
            **options,
        )

    def home(self, seconds: float | None = None, *, stop: threading.Event | None = None) -> dict[int, float]:
        """Ease every arm to the rig's home posture. Owner thread."""
        facade = self.facade(SimBus())
        facade.reset()
        return facade.ease_to(facade.home_targets(), self.rig.homing.seconds if seconds is None else seconds, stop=stop)


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------
@dataclass
class RunSummary:
    graph: str
    armed: bool
    termination: str = ""
    steps: int = 0
    wall_s: float = 0.0
    late_ticks: int = 0
    graph_result: Any = None
    graph_error: str = ""
    interrupted: bool = False
    stopped: bool = False
    bridge: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.graph_error and not self.interrupted and not self.stopped

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def run_graph(
    cell: RealCell,
    policy: PolicyGraphReal,
    *,
    stop: threading.Event | None = None,
    home_at_start: bool | None = None,
    home_on_exit: bool | None = None,
    log: Callable[[str], None] = print,
) -> RunSummary:
    """Run one graph over the cell, on the calling thread, until it ends or is stopped.

    Mirrors the sim rollout: the policy's ``get_action`` pumps the graph's
    tool calls (each of which ticks the cell), ``step_hold`` re-issues the
    holds for one period, ``on_step`` publishes the trace. Ends when the
    graph finishes and its settle steps elapse, the step budget runs out, or
    *stop* is set.
    """
    env = cell.env
    rig = cell.rig
    stop = stop or threading.Event()
    armed = cell.armed
    facade = policy.facade
    if home_at_start is None:
        home_at_start = rig.homing.at_start
    if home_on_exit is None:
        home_on_exit = rig.homing.on_exit
    summary = RunSummary(graph=str(policy.source_graph), armed=armed)

    start_info = facade.reset()
    if home_at_start and cell.hardware and not stop.is_set():
        log(f"[run] easing the arms home over {rig.homing.seconds:.0f} s")
        errors = facade.ease_to(facade.home_targets(), rig.homing.seconds, stop=stop)
        log("[run] at home: " + ", ".join(f"{facade.arm_names[a]} {e:.3f} rad" for a, e in errors.items()))
        # Not reset(): that re-seeds from the arms, and on a disarmed bridge
        # the twin is at the start posture while the arms are not.
        start_info = facade.rewind()
    log(f"[run] starting the graph at {cell.control_hz:.1f} Hz ({'ARMED' if armed else 'twin only'})")
    wall0 = time.perf_counter()
    info: dict[str, Any] = {}
    policy.reset(start_info, info)
    try:
        while env.termination_request is None and not stop.is_set():
            policy.get_action({})
            policy.step_hold()
            policy.on_step(policy.bus.snapshot.obs, 0.0, info)
            if facade.max_steps and env.step_count >= facade.max_steps:
                env.request_termination("step budget")
            stale = facade.stale_arms
            if stale:
                env.request_termination(f"arm state stale: {', '.join(stale)}")
                log(f"[run] STOPPING: no state from arm(s) {stale} for over {rig.stale_after_s:.1f} s")
    except KeyboardInterrupt:
        summary.interrupted = True
        log("[run] interrupted; stopping the graph")
    finally:
        summary.stopped = stop.is_set() and not summary.interrupted
        summary.wall_s = round(time.perf_counter() - wall0, 1)
        policy.close()
        summary.termination = env.termination_request or ("stopped" if summary.stopped else "")
        summary.steps = int(env.step_count)
        summary.late_ticks = int(facade.late_ticks)
        summary.graph_result = policy.trace.get("graph_result")
        summary.graph_error = str(policy.trace.get("graph_error") or "")
        summary.bridge = cell.bridge.stats()
        if summary.graph_error:
            log(f"[run] graph error: {summary.graph_error}")
        log(
            f"[run] {summary.termination or 'ended'} after {summary.steps} steps, {summary.wall_s:.0f} s "
            f"({summary.late_ticks} late ticks)"
        )
        if home_on_exit and armed and cell.bridge.connected and not facade.stale_arms:
            log(f"[run] easing home over {rig.homing.seconds:.0f} s (stop again to abort and support the arms)")
            homing_stop = threading.Event() if stop.is_set() else stop
            try:
                errors = facade.ease_to(facade.home_targets(), rig.homing.seconds, stop=homing_stop)
                log("[run] at home: " + ", ".join(f"{facade.arm_names[a]} {e:.3f} rad" for a, e in errors.items()))
            except KeyboardInterrupt:
                log("[run] homing ABORTED -- support the arms; torque releases with the session")
    return summary
