# SPDX-License-Identifier: Apache-2.0
"""Pixels for the twin: RealSense streams, or the twin's own renderer.

Both classes answer the same two questions the facade asks -- :meth:`frames`
(``{name: {"rgb": HxWx3 uint8, "depth": HxW float32 metres}}``) and
:meth:`intrinsics` (pinhole ``K``, 3x3) -- so the facade does not know which
it was given. Depth is zero where the sensor has no reading, which is the
convention the geometry tools already filter on.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["RealSenseRig", "StreamSpec", "TwinRenderRig"]


@dataclass(frozen=True)
class StreamSpec:
    """One RealSense stream: the name the task's rig uses for it, and the device.

    ``depth_min_m`` / ``depth_max_m`` bound what the depth may read; outside
    the bounds a pixel becomes 0 (no reading), through librealsense's
    threshold filter. A stereo camera looking at a smooth white surface
    returns a few percent of wild depths -- metres, on a bench half a metre
    away -- and one such pixel inside a segmentation mask puts a point metres
    below the table and a graspable sponge outside every hand. The bench does
    not extend past the far edge of the table, so the bound is a fact about
    the rig, not a tuning. ``spatial`` and ``temporal`` enable librealsense's
    smoothing filters; off by default, since the temporal one ghosts under a
    moving wrist camera.
    """

    name: str
    serial: str
    width: int = 640
    height: int = 480
    fps: int = 15
    depth_min_m: float = 0.0
    depth_max_m: float = 0.0
    spatial: bool = False
    temporal: bool = False
    kind: str = "realsense"
    """``realsense`` (pyrealsense2, in this process) or ``zed`` (a ZED over the
    ZED SDK, streamed from :mod:`~robosimstudio_gap.real.zed_server` running
    under ``python``)."""
    python: str = ""
    """For ``kind: zed``: an interpreter that has the ZED SDK's pyzed."""
    args: tuple[str, ...] = ()
    """For ``kind: zed``: extra command-line arguments to :mod:`zed_server`
    (e.g. ``--depth ffs --ffs-dir ... --ffs-ckpt ...``)."""
    depth_gain: float | None = None
    """A multiplier on the depth in metres, or ``None`` for 1. The cell solves
    one from the work surface when the rig file says ``gain: auto`` (see
    :mod:`~robosimstudio_gap.real.depth_calibration`) and sets it with
    :meth:`RealSenseRig.set_depth_gain`."""


class _Stream:
    """One device's pipeline and its latest aligned RGB-D pair."""

    def __init__(self, spec: StreamSpec, *, warmup_frames: int, first_frame_timeout_s: float = 8.0) -> None:
        self.spec = spec
        self.warmup_frames = int(warmup_frames)
        self.first_frame_timeout_s = float(first_frame_timeout_s)
        self.resets = 0
        self.intrinsics = np.eye(3, dtype=np.float64)
        self.depth_scale = 0.001
        self.gain = float(spec.depth_gain) if spec.depth_gain else 1.0
        self._lock = threading.Lock()
        self._latest: dict[str, np.ndarray] | None = None
        self._latest_at = 0.0
        self._frame_count = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pipeline: Any = None
        self._align: Any = None
        self._filters: list[Any] = []
        self._rs: Any = None

    def start(self) -> None:
        """Open the stream, and if it delivers nothing, reset the device once and try again.

        A RealSense left mid-stream by a previous process, or one whose USB
        link stalled, opens cleanly and then never delivers a frame. A hardware
        reset clears it; without one the only remedy is re-plugging the cable.
        """
        import pyrealsense2 as rs  # noqa: PLC0415

        self._rs = rs
        self._open()
        if self._first_frame(self.first_frame_timeout_s):
            self._start_thread()
            return
        logger.warning(
            "camera %s: no frame within %.0f s of opening; resetting the device",
            self.spec.name, self.first_frame_timeout_s,
        )
        self._close_pipeline()
        self._hardware_reset()
        self.resets += 1
        self._open()
        if not self._first_frame(self.first_frame_timeout_s):
            self._close_pipeline()
            raise RuntimeError(
                f"camera {self.spec.name!r} (serial {self.spec.serial}) delivers no frames at "
                f"{self.spec.width}x{self.spec.height}@{self.spec.fps}, even after a hardware reset. "
                f"Re-plug the camera, or try a lower resolution or frame rate."
            )
        self._start_thread()

    def _open(self) -> None:
        rs = self._rs
        spec = self.spec
        config = rs.config()
        config.enable_device(spec.serial)
        config.enable_stream(rs.stream.color, spec.width, spec.height, rs.format.rgb8, spec.fps)
        config.enable_stream(rs.stream.depth, spec.width, spec.height, rs.format.z16, spec.fps)
        self._pipeline = rs.pipeline()
        try:
            profile = self._pipeline.start(config)
        except RuntimeError as exc:
            raise RuntimeError(
                f"camera {spec.name!r} (serial {spec.serial}) would not start at "
                f"{spec.width}x{spec.height}@{spec.fps}: {exc}. A device on a USB 2 link cannot "
                f"stream 1280x720 RGB-D; try 640x480."
            ) from exc
        self._align = rs.align(rs.stream.color)
        self._filters = []
        if spec.depth_min_m > 0.0 or spec.depth_max_m > 0.0:
            threshold = rs.threshold_filter()
            threshold.set_option(rs.option.min_distance, float(spec.depth_min_m or 0.0))
            threshold.set_option(rs.option.max_distance, float(spec.depth_max_m or 16.0))
            self._filters.append(threshold)
        if spec.spatial:
            self._filters.append(rs.spatial_filter())
        if spec.temporal:
            self._filters.append(rs.temporal_filter())
        self.depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
        video = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = video.get_intrinsics()
        self.intrinsics = np.array(
            [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        logger.info(
            "camera %s: serial %s %dx%d@%d fx=%.1f fy=%.1f cx=%.1f cy=%.1f depth_scale=%g depth %.2f..%.2f m%s",
            spec.name, spec.serial, spec.width, spec.height, spec.fps,
            intr.fx, intr.fy, intr.ppx, intr.ppy, self.depth_scale,
            spec.depth_min_m, spec.depth_max_m or float("inf"),
            (" spatial" if spec.spatial else "") + (" temporal" if spec.temporal else ""),
        )

    def _first_frame(self, timeout_s: float) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                frames = self._pipeline.wait_for_frames(timeout_ms=int(min(2000, timeout_s * 1000)))
            except RuntimeError:
                continue
            if frames.get_color_frame() and frames.get_depth_frame():
                return True
        return False

    def _hardware_reset(self, settle_s: float = 6.0) -> None:
        rs = self._rs
        for device in rs.context().query_devices():
            if device.get_info(rs.camera_info.serial_number) == self.spec.serial:
                device.hardware_reset()
                time.sleep(settle_s)
                return
        logger.warning("camera %s: serial %s not found for a reset", self.spec.name, self.spec.serial)

    def _close_pipeline(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:  # noqa: BLE001 -- a stalled pipeline may refuse to stop
                pass
            self._pipeline = None

    def _start_thread(self) -> None:
        self._thread = threading.Thread(target=self._loop, name=f"realsense-{self.spec.name}", daemon=True)
        self._thread.start()

    def _reopen(self) -> None:
        """Open the stream again after the device dropped off USB.

        2026-12-01: the wrist D405 dropped out between runs ("Device disconnected.
        Failed to reconnect") and came back on the bus a moment later, but the
        stopped pipeline answered every call at once with "cannot be called before
        start()" -- 8.7 million warnings in minutes, the camera dead until restart.
        """
        self._close_pipeline()
        if self._stop.wait(1.0):
            return
        try:
            self._open()
            logger.warning("camera %s: reopened after it dropped out", self.spec.name)
        except Exception as exc:  # noqa: BLE001 -- not back yet; the loop tries again in a second
            logger.debug("camera %s: reopen failed: %s", self.spec.name, exc)

    def _loop(self) -> None:
        rs = self._rs
        failures = 0
        while not self._stop.is_set():
            try:
                if self._pipeline is None:
                    raise RuntimeError("no pipeline")
                frames = self._pipeline.wait_for_frames(timeout_ms=2000)
            except RuntimeError as exc:
                failures += 1
                if failures == 1 or failures % 30 == 0:
                    logger.warning("camera %s: no frame within 2 s (%s; %d in a row)", self.spec.name, exc, failures)
                if failures >= 3 or "before start" in str(exc) or "disconnected" in str(exc).lower():
                    self._reopen()
                continue
            if failures:
                logger.warning("camera %s: frames again after %d misses", self.spec.name, failures)
                failures = 0
            aligned = self._align.process(frames)
            color = aligned.get_color_frame()
            depth = aligned.get_depth_frame()
            if not color or not depth:
                continue
            for filt in self._filters:
                depth = filt.process(depth)
            self._frame_count += 1
            if self._frame_count <= self.warmup_frames:
                continue
            rgb = np.asanyarray(color.get_data()).copy()
            depth_m = (np.asanyarray(depth.get_data()).astype(np.float32) * (self.depth_scale * self.gain)).copy()
            with self._lock:
                self._latest = {"rgb": rgb, "depth": depth_m}
                self._latest_at = time.time()
        del rs

    def latest(self) -> dict[str, np.ndarray] | None:
        with self._lock:
            return None if self._latest is None else dict(self._latest)

    @property
    def age_s(self) -> float | None:
        return None if not self._latest_at else time.time() - self._latest_at

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._close_pipeline()


class _ZedStream:
    """A ZED, read from a :mod:`zed_server` child process through shared memory.

    Same surface as :class:`_Stream`. The child exists because pyzed 4.x is built
    against numpy 1.x and this environment is numpy 2; it opens the camera, posts
    one JSON line with the rectified left intrinsics, and then overwrites one
    shared block per frame behind a sequence counter (odd while writing).
    """

    def __init__(self, spec: StreamSpec, *, warmup_frames: int, first_frame_timeout_s: float = 60.0) -> None:
        self.spec = spec
        self.warmup_frames = int(warmup_frames)
        self.first_frame_timeout_s = float(first_frame_timeout_s)
        self.resets = 0
        self.intrinsics = np.eye(3, dtype=np.float64)
        self.gain = float(spec.depth_gain) if spec.depth_gain else 1.0
        self._proc: Any = None
        self._block: Any = None
        self._views: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._lock = threading.Lock()
        self._latest: dict[str, np.ndarray] | None = None
        self._latest_at = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        import json  # noqa: PLC0415
        import os  # noqa: PLC0415
        import subprocess  # noqa: PLC0415
        from multiprocessing import resource_tracker, shared_memory  # noqa: PLC0415
        from pathlib import Path  # noqa: PLC0415

        if not self.spec.python:
            raise RuntimeError(f"camera {self.spec.name!r} is a ZED; the rig file must name a `python` with pyzed")
        name = f"rss_zed_{self.spec.name}_{os.getpid()}"
        cmd = [
            os.path.expanduser(self.spec.python), str(Path(__file__).with_name("zed_server.py")),
            "--shm", name, "--fps", str(self.spec.fps), "--warmup", str(self.warmup_frames),
            "--min-m", str(self.spec.depth_min_m), "--max-m", str(self.spec.depth_max_m),
        ]
        if self.spec.serial:
            cmd += ["--serial", str(self.spec.serial)]
        cmd += [os.path.expanduser(str(a)) for a in self.spec.args]
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}
        env["PYTHONUTF8"] = "1"
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        # The SDK logs to stdout too ("[ZED][INFO] ..."); the handshake is the
        # first line that is a JSON object.
        deadline = time.time() + self.first_frame_timeout_s
        line, hello, said = "", {}, []
        while time.time() < deadline:
            line = self._proc.stdout.readline()
            if not line:
                if self._proc.poll() is not None:
                    break
                continue
            if line.lstrip().startswith("{"):
                try:
                    hello = json.loads(line)
                    break
                except ValueError:
                    pass
            said.append(line.strip())
        if not hello and said:
            line = said[-1]
        if not hello.get("ready"):
            self.stop()
            raise RuntimeError(
                f"camera {self.spec.name!r} (ZED {self.spec.serial}) did not open: {hello.get('error') or line.strip() or 'no reply'}. "
                "If the SDK says CAMERA NOT DETECTED while the ZED is on USB, run "
                "`sudo python3 ~/bosch-crate/crate-washing-demo/scripts/reset_zed_usb.py`."
            )
        self.intrinsics = np.array(
            [[hello["fx"], 0.0, hello["cx"]], [0.0, hello["fy"], hello["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        self._block = shared_memory.SharedMemory(name=hello["shm"])
        # The child owns the block and unlinks it; this side must not.
        try:
            resource_tracker.unregister(self._block._name, "shared_memory")  # noqa: SLF001
        except Exception:  # noqa: BLE001
            pass
        w, h = int(hello["width"]), int(hello["height"])
        buf = self._block.buf
        self._views = (
            np.ndarray((1,), dtype=np.uint64, buffer=buf, offset=0),
            np.ndarray((1,), dtype=np.float64, buffer=buf, offset=8),
            np.ndarray((h, w, 3), dtype=np.uint8, buffer=buf, offset=64),
            np.ndarray((h, w), dtype=np.float32, buffer=buf, offset=64 + w * h * 3),
        )
        logger.info(
            "camera %s: ZED %s %dx%d fx=%.1f fy=%.1f cx=%.1f cy=%.1f, depth from %s (child pid %d)",
            self.spec.name, hello.get("serial"), w, h, hello["fx"], hello["fy"], hello["cx"], hello["cy"],
            hello.get("depth", "sdk"), self._proc.pid,
        )
        self._thread = threading.Thread(target=self._loop, name=f"zed-{self.spec.name}", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        seq, stamp, rgb, depth = self._views
        last = 0
        while not self._stop.is_set():
            before = int(seq[0])
            if before == last or before % 2:
                time.sleep(0.005)
                continue
            frame_rgb, frame_depth, at = rgb.copy(), depth.copy(), float(stamp[0])
            if int(seq[0]) != before:
                continue
            last = before
            frame_depth *= self.gain
            with self._lock:
                self._latest = {"rgb": frame_rgb, "depth": frame_depth}
                self._latest_at = at
            if self._proc is not None and self._proc.poll() is not None:
                logger.error("camera %s: the ZED child exited (%s)", self.spec.name, self._proc.returncode)
                return

    def latest(self) -> dict[str, np.ndarray] | None:
        with self._lock:
            return None if self._latest is None else dict(self._latest)

    @property
    def age_s(self) -> float | None:
        return None if not self._latest_at else time.time() - self._latest_at

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._views = None
        if self._block is not None:
            try:
                self._block.close()
            except Exception:  # noqa: BLE001
                pass
            self._block = None
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.stdin.close()
                self._proc.terminate()
                self._proc.wait(timeout=10.0)
            except Exception:  # noqa: BLE001
                self._proc.kill()


class RealSenseRig:
    """The rig's cameras, each on its own capture thread.

    Args:
        streams: One per camera the task's rig names, keyed by that name.
        warmup_frames: Frames to discard per camera while auto-exposure settles.
    """

    def __init__(self, streams: list[StreamSpec], *, warmup_frames: int = 15) -> None:
        self._streams = {
            spec.name: (_ZedStream if spec.kind == "zed" else _Stream)(spec, warmup_frames=warmup_frames)
            for spec in streams
        }

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._streams)

    def start(self) -> RealSenseRig:
        for stream in self._streams.values():
            stream.start()
        return self

    def wait_ready(self, timeout: float = 20.0) -> None:
        deadline = time.time() + float(timeout)
        while time.time() < deadline:
            if all(stream.latest() is not None for stream in self._streams.values()):
                return
            time.sleep(0.05)
        missing = [name for name, stream in self._streams.items() if stream.latest() is None]
        raise RuntimeError(f"no frames from camera(s) {missing} within {timeout:.0f} s")

    def frames(self) -> dict[str, dict[str, np.ndarray]]:
        out = {}
        for name, stream in self._streams.items():
            latest = stream.latest()
            if latest is not None:
                out[name] = latest
        return out

    def intrinsics(self, name: str) -> np.ndarray:
        return self._streams[name].intrinsics.copy()

    def set_depth_gain(self, name: str, gain: float) -> None:
        """Multiply this stream's depth by *gain* from the next frame on."""
        self._streams[name].gain = float(gain)

    def depth_gain(self, name: str) -> float:
        return float(self._streams[name].gain)

    def ages(self) -> dict[str, float | None]:
        return {name: stream.age_s for name, stream in self._streams.items()}

    def stop(self) -> None:
        for stream in self._streams.values():
            stream.stop()


class TwinRenderRig:
    """The twin's own renderer standing in for cameras: the real-run path with no hardware.

    Every frame is rendered from the twin's current state, so a graph sees the
    sim scene through exactly the code path it would see the bench through.
    """

    def __init__(self, env: Any, names: tuple[str, ...]) -> None:
        if env.renderer is None:
            raise ValueError("TwinRenderRig needs an Env built with a renderer")
        self.env = env
        self.names = tuple(names)

    def start(self) -> TwinRenderRig:
        return self

    def wait_ready(self, timeout: float = 0.0) -> None:
        del timeout

    def frames(self) -> dict[str, dict[str, np.ndarray]]:
        rendered = self.env.renderer.render(self.env.state)
        return {name: dict(rendered[name]) for name in self.names if name in rendered}

    def intrinsics(self, name: str) -> np.ndarray:
        spec = next(c for c in self.env.cameras if c.name == name)
        return np.asarray(spec.intrinsics, dtype=np.float64)

    def set_depth_gain(self, name: str, gain: float) -> None:
        del name, gain  # rendered depth is exact

    def depth_gain(self, name: str) -> float:
        del name
        return 1.0

    def ages(self) -> dict[str, float | None]:
        return {name: 0.0 for name in self.names}

    def stop(self) -> None:
        pass
