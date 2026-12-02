# SPDX-License-Identifier: Apache-2.0
"""A browser page over the real cell: the twin in 3D, the real cameras, and a run panel.

What it shows: the task's robot model posed from the *real* encoders every
tick (the twin), the real camera streams, and the overhead depth frame
back-projected through the twin's calibrated camera pose into the twin's
world, so the real bench and the twin's arms stand in one frame -- a
calibration that is off shows as the real arm's points beside the model
rather than on it.

What it does: **Preview** runs the graph with the bridge disarmed -- the
graph perceives the real bench and plans and moves the twin, the arms hold
-- and records the command tape. **Execute in real** runs the same graph
armed. **Replay last preview in real** re-issues the recorded tape on the
arms, one frame per tick, so what was watched is what is executed. Both
real actions need the e-stop checkbox, and **Stop** halts any of them; the
arms then hold, and an armed run homes on exit as the rig file says.

All Newton work happens on one driver thread (see
:mod:`robosimstudio_gap.real.runner`); the page's buttons only queue jobs
and set the stop event.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from robosimstudio.core.bus import SimBus
from robosimstudio.core.math import xform_from_matrix

from .recorder import CameraRecorder
from .runner import RealCell, run_graph
from .visuals import fit_box, overlay_mask, series_color

_TARGET_TOOLS = {
    "robot.go_to_pose": "pose",
    "robot.go_to_pose_cartesian": "pose",
    "robot.move_cartesian_until_contact": "pose",
    "motion.plan_joint": "pose",
    "motion.plan_linear": "end",
    "motion.plan_to_pose": "pose",
}

logger = logging.getLogger(__name__)

__all__ = ["RealStudio"]

_VIEW_HZ = 20.0
_PANEL_HZ = 2.0
_CLOUD_HZ = 1.0


class RealStudio:
    """The page. Construct, then :meth:`serve`.

    Args:
        cell: A started :class:`~robosimstudio_gap.real.runner.RealCell`.
        graph: The workflow directory to run.
        out: Where each run's trace and summary go.
        port: The viser port.
        policy_options: The sim policy's own (``perception``, ``ik_backend``,
            ``motion``, ``settle_steps``, ``bus_timeout``).
        hide_scene: Hide the twin's own objects (the episode draw's bar and
            sponge) so only the robot is drawn under the real point cloud.
            Default: on hardware, where the sim objects mean nothing.
    """

    def __init__(
        self,
        cell: RealCell,
        graph: Path,
        *,
        out: Path,
        port: int = 8081,
        policy_options: dict[str, Any] | None = None,
        hide_scene: bool | None = None,
    ) -> None:
        import newton.viewer  # noqa: PLC0415

        self.cell = cell
        self.env = cell.env
        self.graph = Path(graph)
        self.out = Path(out)
        self.policy_options = dict(policy_options or {})
        self.viewer = newton.viewer.ViewerViser(port=port, label="RoboSimStudio: real rig", verbose=False)
        self.server = self.viewer._server
        if hide_scene is None:
            hide_scene = cell.hardware
        if hide_scene:
            self._hide_scene_objects()
        self.viewer.set_model(self.env.model)

        self._jobs: queue.Queue[str] = queue.Queue()
        self._stop = threading.Event()
        self._closing = threading.Event()
        self._busy = False
        self._policy: Any = None
        self._mode = "idle"
        self._tape: list[dict[str, np.ndarray]] | None = None
        self._log_lines: list[str] = []
        self._view_next = 0.0
        self._panel_next = 0.0
        self._cloud_next = 0.0
        self._frustums: dict[str, Any] = {}
        self._images: dict[str, Any] = {}
        # What the graph perceived and where it meant to go, from the tool hook.
        self._tool_events: queue.Queue[tuple[int, str, dict[str, Any], Any]] = queue.Queue()
        self._masks: dict[str, tuple[str, np.ndarray, float, Any, tuple[int, int, int]]] = {}
        self._last_query: dict[int, str] = {}
        self._series: dict[str, int] = {}
        self._clouds: set[str] = set()
        self._boxes: dict[str, list[Any]] = {}
        self._targets: dict[str, Any] = {}
        # What the graph concluded, read from the run's trace as nodes finish.
        self._run_dir: Path | None = None
        self._outputs_seen: set[str] = set()
        self._conclusions: list[Any] = []
        # Whether any camera the rig streams is bolted to the bench. Without one,
        # a preview is not a preview: the twin goes to the look pose while the
        # real (wrist) camera stays where the arm is, and every point the graph
        # back-projects lands in the wrong place.
        self._fixed_camera = not cell.hardware or any(
            spec.name in cell.rig.camera_names and spec.parent_body < 0 for spec in self.env.cameras
        )
        self._build_gui()
        self._thread = threading.Thread(target=self._driver, name="real-studio-driver", daemon=True)

    # ------------------------------------------------------------------ scene
    def _hide_scene_objects(self) -> None:
        """Clear the VISIBLE flag on every shape that is not the robot's, and hide the deformables.

        A deformable (the sponge is foam) is not a shape: the viewer draws its
        triangles and particles on their own, so those are switched off too --
        the real sponge is in the point cloud, where it actually is.
        """
        import newton  # noqa: PLC0415

        self.viewer.show_triangles = False
        self.viewer.show_particles = False
        model = self.env.model
        robot: set[int] = set()
        for handle in self.env.handles.arms.values():
            robot.update(int(s) for s in np.asarray(handle.shapes).reshape(-1))
        if not robot:
            logger.warning("no robot shapes found; drawing the whole twin")
            return
        flags = model.shape_flags.numpy().copy()
        visible = int(newton.ShapeFlags.VISIBLE)
        for shape in range(len(flags)):
            if shape not in robot:
                flags[shape] = int(flags[shape]) & ~visible
        model.shape_flags.assign(flags)

    def _place_frustums(self) -> None:
        body_q = np.asarray(self.env.state.body_q.numpy(), dtype=np.float64)
        for spec in self.env.cameras:
            if spec.name not in self.cell.rig.camera_names:
                continue
            xform = xform_from_matrix(spec.pose_on_body(body_q))
            position = tuple(float(v) for v in xform[:3])
            wxyz = (float(xform[6]), float(xform[3]), float(xform[4]), float(xform[5]))
            handle = self._frustums.get(spec.name)
            if handle is None:
                fov = float(np.radians(spec.fov_y_from_intrinsics))
                handle = self.server.scene.add_camera_frustum(
                    f"/cameras/{spec.name}",
                    fov=fov,
                    aspect=spec.width / spec.height,
                    scale=0.06,
                    color=(255, 160, 40),
                    wxyz=wxyz,
                    position=position,
                )
                self._frustums[spec.name] = handle
            elif spec.parent_body >= 0:
                handle.position = position
                handle.wxyz = wxyz

    def _update_cloud(self) -> None:
        if not self._cloud_toggle.value:
            self.viewer.log_points("real_cloud", None)
            return
        frames = self.cell.cameras.frames()
        stride = int(self._cloud_stride.value)
        points: list[np.ndarray] = []
        colors: list[np.ndarray] = []
        body_q = None
        for spec in self.env.cameras:
            frame = frames.get(spec.name)
            if frame is None or spec.name not in self.cell.rig.camera_names:
                continue
            if spec.parent_body >= 0 and not self._wrist_cloud.value:
                continue
            depth = frame.get("depth")
            if depth is None:
                continue
            if body_q is None:
                body_q = np.asarray(self.env.state.body_q.numpy(), dtype=np.float64)
            k = np.asarray(self.cell.cameras.intrinsics(spec.name), dtype=np.float64)
            pose = spec.pose_on_body(body_q)
            d = depth[::stride, ::stride]
            rgb = frame["rgb"][::stride, ::stride]
            v, u = np.mgrid[0 : depth.shape[0] : stride, 0 : depth.shape[1] : stride]
            valid = np.isfinite(d) & (d >= 0.015) & (d <= 3.0)
            if not np.any(valid):
                continue
            z = d[valid]
            x = (u[valid] - k[0, 2]) * z / k[0, 0]
            y = (v[valid] - k[1, 2]) * z / k[1, 1]
            cam = np.stack([x, y, z, np.ones_like(z)], axis=1)
            points.append((pose @ cam.T).T[:, :3].astype(np.float32))
            colors.append(rgb[valid].astype(np.float32) / 255.0)
        if points:
            self.viewer.log_points(
                "real_cloud", np.concatenate(points), radii=0.004, colors=np.concatenate(colors)
            )

    def _update_images(self) -> None:
        frames = self.cell.cameras.frames()
        lines = []
        for name, handle in self._images.items():
            frame = frames.get(name)
            if frame is None:
                continue
            image = frame["rgb"][::2, ::2]
            seen = self._masks.get(name)
            if seen is not None and self._perception_toggle.value:
                query, mask, score, box, color = seen
                image = overlay_mask(image, mask, color, box=box)
                lines.append(f"{name}: '{query}' {score:.2f}")
            handle.image = image
        try:
            self._mask_md.content = "\n\n".join(lines) if lines else ""
        except Exception:  # noqa: BLE001
            pass

    # -------------------------------------------------------- perception
    def _on_tool(self, name: str, kwargs: dict[str, Any], result: Any) -> None:
        """The policy's tool hook: worker thread, so only queue."""
        self._tool_events.put((threading.get_ident(), name, kwargs, result))

    @staticmethod
    def _node_name(text: str) -> str:
        return "".join(c if c.isalnum() else "_" for c in text)[:40] or "x"

    def _camera_for_image(self, image: Any) -> str | None:
        shape = getattr(image, "shape", None)
        if shape is None:
            return None
        for spec in self.env.cameras:
            if spec.name in self.cell.rig.camera_names and (spec.height, spec.width) == tuple(shape[:2]):
                return spec.name
        return None

    def _color_for(self, series: str) -> tuple[int, int, int]:
        index = self._series.setdefault(series, len(self._series))
        return series_color(index)

    def _flush_tool_events(self) -> None:
        """Turn queued tool calls into scene nodes. Owner thread."""
        for _ in range(64):
            try:
                thread, name, kwargs, result = self._tool_events.get_nowait()
            except queue.Empty:
                return
            try:
                self._draw_tool(thread, name, kwargs, result)
            except Exception:  # noqa: BLE001 -- a drawing failure must not stop the page
                logger.debug("could not draw %s", name, exc_info=True)

    def _draw_tool(self, thread: int, name: str, kwargs: dict[str, Any], result: Any) -> None:
        if name == "sam3.segment_text":
            query = str(kwargs.get("query", "?"))
            self._last_query[thread] = query
            camera = self._camera_for_image(kwargs.get("image"))
            masks = (result or {}).get("masks") or []
            scores = (result or {}).get("scores") or []
            boxes = (result or {}).get("boxes") or []
            if camera is None or not masks:
                return
            best = int(np.argmax([float(v) for v in scores])) if scores else 0
            box = boxes[best] if best < len(boxes) else None
            box_t = (box["x1"], box["y1"], box["x2"], box["y2"]) if isinstance(box, dict) else None
            self._masks[camera] = (query, np.asarray(masks[best]), float(scores[best]) if scores else 0.0, box_t, self._color_for(query))
        elif name == "geometry.mask_to_world_points":
            points = (result or {}).get("points")
            if isinstance(points, dict):
                points = points.get("points")
            if points is None:
                return
            pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
            query = self._last_query.get(thread, "cloud")
            color = self._color_for(query)
            node = self._node_name(query)
            if self._perception_toggle.value and len(pts):
                self.viewer.log_points(f"sam3/{node}", pts, radii=0.003, colors=tuple(c / 255.0 for c in color))
                self._clouds.add(f"sam3/{node}")
                box = fit_box(pts)
                for handle in self._boxes.pop(query, []):
                    handle.remove()
                if box is not None:
                    ex, ey, ez = box.extents
                    handles = [
                        self.server.scene.add_box(
                            f"/perception/{node}/box",
                            color=color,
                            dimensions=(ex, ey, ez),
                            wireframe=True,
                            position=box.center,
                            wxyz=box.wxyz,
                        ),
                        self.server.scene.add_label(
                            f"/perception/{node}/label",
                            text=f"{query}: {ex * 1000:.0f} x {ey * 1000:.0f} x {ez * 1000:.0f} mm, {len(pts)} pts",
                            position=(box.center[0], box.center[1], box.center[2] + 0.5 * ez + 0.03),
                        ),
                    ]
                    self._boxes[query] = handles
        elif name in _TARGET_TOOLS:
            pose = kwargs.get(_TARGET_TOOLS[name])
            if not isinstance(pose, dict) or "position" not in pose:
                return
            p, q = pose["position"], pose.get("rotation") or {}
            position = (float(p["x"]), float(p["y"]), float(p["z"]))
            wxyz = (float(q.get("w", 1.0)), float(q.get("x", 0.0)), float(q.get("y", 0.0)), float(q.get("z", 0.0)))
            handle = self._targets.get(name)
            if handle is None:
                handle = self.server.scene.add_frame(
                    f"/targets/{self._node_name(name)}", axes_length=0.06, axes_radius=0.003, position=position, wxyz=wxyz
                )
                self._targets[name] = handle
            else:
                handle.position = position
                handle.wxyz = wxyz

    @staticmethod
    def _as_point(value: Any) -> tuple[float, float, float] | None:
        # A point has x, y, z and nothing else; a quaternion's w marks it as not one.
        if isinstance(value, dict) and all(k in value for k in ("x", "y", "z")) and "w" not in value and len(value) == 3:
            try:
                return float(value["x"]), float(value["y"]), float(value["z"])
            except (TypeError, ValueError):
                return None
        return None

    def _draw_conclusions(self) -> None:
        """Every point and pose a finished node output, as a labelled marker; segments for known pairs.

        The raw clouds the page draws are what SAM3's masks back-projected to --
        stereo on chrome scatters a share of them well off the object. These are
        what the graph made of them, which is what the arms will be sent to.
        Owner thread, panel rate.
        """
        if self._run_dir is None or not self._perception_toggle.value:
            return
        for path in sorted(self._run_dir.glob("trace/*/node_data/*/output.json")):
            node = path.parent.name
            stamp = f"{node}:{path.stat().st_mtime_ns}"
            if stamp in self._outputs_seen:
                continue
            self._outputs_seen.add(stamp)
            try:
                output = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(output, dict):
                continue
            short = node.split(".", 1)[-1]
            points: dict[str, tuple[float, float, float]] = {}
            for key, value in output.items():
                if "axis" in key or "direction" in key:
                    continue  # a direction, not a place
                point = self._as_point(value)
                pose = value if isinstance(value, dict) and "position" in value else None
                if point is None and pose is not None:
                    point = self._as_point(pose["position"])
                if point is None:
                    continue
                points[key] = point
                name = self._node_name(f"{short}_{key}")
                if pose is not None and isinstance(pose.get("rotation"), dict):
                    q = pose["rotation"]
                    self._conclusions.append(self.server.scene.add_frame(
                        f"/graph/{name}", axes_length=0.05, axes_radius=0.003, position=point,
                        wxyz=(float(q.get("w", 1.0)), float(q.get("x", 0.0)), float(q.get("y", 0.0)), float(q.get("z", 0.0))),
                    ))
                else:
                    self._conclusions.append(self.server.scene.add_icosphere(
                        f"/graph/{name}/dot", radius=0.008, color=(40, 200, 80), position=point,
                    ))
                self._conclusions.append(self.server.scene.add_label(
                    f"/graph/{name}/label", text=f"{short}.{key}", position=(point[0], point[1], point[2] + 0.025),
                ))
            for a, b, color in (
                ("bar_end_low", "bar_end_high", (40, 200, 80)),
                ("wipe_p0", "wipe_p1", (255, 150, 0)),
                ("wipe_a", "wipe_b", (255, 90, 0)),
            ):
                if a in points and b in points:
                    self._conclusions.append(self.server.scene.add_line_segments(
                        f"/graph/{self._node_name(short + '_' + a)}_seg",
                        points=np.array([[points[a], points[b]]], dtype=np.float32),
                        colors=np.array(color, dtype=np.uint8), line_width=4.0,
                    ))
            lines = [f"{k}=({v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f})" for k, v in points.items()]
            scalars = [f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in output.items()
                       if isinstance(v, (int, float, bool, str)) and len(str(v)) < 40]
            if lines or scalars:
                self._log(f"{short}: " + ", ".join(scalars + lines)[:400])

    def _clear_perception(self) -> None:
        """Forget the previous run's perception before the next one draws its own."""
        for cloud in self._clouds:
            self.viewer.log_points(cloud, None)
        self._clouds.clear()
        for handles in self._boxes.values():
            for handle in handles:
                handle.remove()
        self._boxes.clear()
        for handle in self._targets.values():
            handle.remove()
        self._targets.clear()
        self._masks.clear()
        self._last_query.clear()
        for handle in self._conclusions:
            try:
                handle.remove()
            except Exception:  # noqa: BLE001
                pass
        self._conclusions.clear()
        self._outputs_seen.clear()
        while not self._tool_events.empty():
            self._tool_events.get_nowait()

    def _draw(self, facade: Any, *, force: bool = False) -> None:
        """The viewer's tick: the twin at view rate, panels at panel rate. Owner thread."""
        now = time.perf_counter()
        if force or now >= self._view_next:
            self._view_next = now + 1.0 / _VIEW_HZ
            self.viewer.begin_frame(self.env.sim_time)
            self.viewer.log_state(self.env.state)
            self.viewer.end_frame()
            self._place_frustums()
            self._flush_tool_events()
        if force or now >= self._panel_next:
            self._panel_next = now + 1.0 / _PANEL_HZ
            self._update_images()
            self._update_status(facade)
            self._draw_conclusions()
        if force or now >= self._cloud_next:
            # The costliest draw -- tens of thousands of points through a
            # transform and up to the browser -- so the slowest cadence: the
            # bench does not change faster than that, and every millisecond
            # here is a millisecond the tick runs late.
            self._cloud_next = now + 1.0 / _CLOUD_HZ
            self._update_cloud()

    # -------------------------------------------------------------------- gui
    def _build_gui(self) -> None:
        gui = self.server.gui
        rig = self.cell.rig
        with gui.add_folder("Run"):
            self._status = gui.add_markdown("**idle**")
            # Every workflow beside the one the page was started with, so switching
            # graph is a click rather than a restart (which drops the arms' torque).
            root = self.graph.parent
            graphs = sorted({p.parent.name for p in root.glob("*/workflow.json")} | {self.graph.name})
            self._graph_dd = gui.add_dropdown(
                "Graph", options=tuple(graphs), initial_value=self.graph.name,
                hint="Which workflow Preview / Execute runs. Changeable while idle.",
            )
            self._preview_btn = gui.add_button(
                "Preview (twin only)",
                hint="Run the graph on the real cameras; every joint target goes to the twin. The arms hold.",
            )
            if not self._fixed_camera and cell.hardware:
                gui.add_markdown(
                    "Preview is off: this rig's only cameras ride the arms, so in a preview the twin moves "
                    "while the real camera does not, and everything perceived lands in the wrong place. "
                    "Use **Execute in real**."
                )
            self._armed_box = gui.add_checkbox(
                "Arms may move (e-stop in hand, workspace clear)",
                False,
                hint="Required for anything that moves the arms.",
            )
            self._execute_btn = gui.add_button(
                "Execute in real", disabled=True, color="red", hint="Run the graph with the arms armed."
            )
            self._replay_btn = gui.add_button(
                "Replay last preview in real",
                disabled=True,
                color="red",
                hint="Re-issue the last preview's command tape on the arms, one frame per tick.",
            )
            self._home_btn = gui.add_button(
                "Home arms",
                disabled=True,
                hint=f"Ease the arms to the rig's home posture over {rig.homing.seconds:.0f} s (also what robot.go_home goes to).",
            )
            self._stop_btn = gui.add_button("Stop", color="orange", hint="Halt the current run; the arms hold.")
            self._video_box = gui.add_checkbox(
                "Save video of each run", False,
                hint="Each camera to <run dir>/<camera>.mp4 for the length of the run.",
            )
            self._outcome = gui.add_markdown("")
        with gui.add_folder("Cameras"):
            self._cloud_toggle = gui.add_checkbox("Real depth as a point cloud", True)
            self._wrist_cloud = gui.add_checkbox("Include wrist camera depth", not self._fixed_camera)
            self._cloud_stride = gui.add_slider("Cloud stride (px)", 2, 16, 1, 6)
            self._perception_toggle = gui.add_checkbox(
                "Show what the graph perceived",
                True,
                hint="SAM3 masks on the panels; each mask's points, fitted box and the commanded target poses in 3D.",
            )
            placeholder = np.zeros((8, 8, 3), dtype=np.uint8)
            for name in rig.camera_names:
                self._images[name] = gui.add_image(placeholder, label=name)
            self._mask_md = gui.add_markdown("")
        with gui.add_folder("Log"):
            gui.add_markdown(
                f"`{self.graph}`\n\ntask `{self.env.task.full_name}` · {self.cell.control_hz:.0f} Hz · "
                f"{'hardware' if self.cell.hardware else 'no hardware'}"
            )
            self._log_md = gui.add_markdown("")

        self._preview_btn.on_click(lambda _: self._enqueue("preview"))
        self._execute_btn.on_click(lambda _: self._enqueue("execute"))
        self._replay_btn.on_click(lambda _: self._enqueue("replay"))
        self._home_btn.on_click(lambda _: self._enqueue("home"))
        self._stop_btn.on_click(lambda _: self._stop.set())
        self._armed_box.on_update(lambda _: self._refresh_buttons())
        self._graph_dd.on_update(lambda _: self._pick_graph())

    def _pick_graph(self) -> None:
        chosen = self.graph.parent / str(self._graph_dd.value)
        if self._busy:
            self._log(f"busy: still running {self.graph.name}; the graph is not changed mid-run")
            self._graph_dd.value = self.graph.name
            return
        if not (chosen / "workflow.json").is_file():
            self._log(f"{chosen.name}: no workflow.json")
            self._graph_dd.value = self.graph.name
            return
        self.graph = chosen
        self._log(f"graph: {chosen.name}")

    def _refresh_buttons(self) -> None:
        armed_ok = bool(self._armed_box.value) and self.cell.hardware and not self._busy
        self._preview_btn.disabled = self._busy or (self.cell.hardware and not self._fixed_camera)
        self._graph_dd.disabled = self._busy
        self._execute_btn.disabled = not armed_ok
        self._replay_btn.disabled = not armed_ok or not self._tape
        self._home_btn.disabled = not armed_ok

    def _enqueue(self, job: str) -> None:
        if self._busy:
            self._log(f"busy: ignoring {job}")
            return
        self._jobs.put(job)

    def _log(self, line: str) -> None:
        logger.info(line)
        self._log_lines.append(line)
        self._log_lines = self._log_lines[-20:]
        try:
            self._log_md.content = "\n\n".join(f"`{l}`" for l in self._log_lines)
        except Exception:  # noqa: BLE001 -- a page that is closing may refuse
            pass

    def _update_status(self, facade: Any) -> None:
        stage = self._policy.recording_stage().replace("\n", " · ") if self._policy is not None else ""
        armed = "ARMED" if self.cell.armed else "twin only"
        bridge = self.cell.bridge.stats()
        text = f"**{self._mode}** · {armed} · step {self.env.step_count}"
        if stage:
            text += f"\n\n{stage}"
        if self.cell.camera_error:
            text += f"\n\n⚠ {self.cell.camera_error}"
        stale = bridge.get("stale_arms") or []
        if stale:
            ages = bridge.get("arm_ages_s") or {}
            text += "\n\n⚠ **no state from " + ", ".join(f"{a} ({ages.get(a, 0):.0f} s)" for a in stale) + "** -- runs are stopped; check its CAN adapter"
        elif bridge.get("obs_age_s") is not None and bridge["obs_age_s"] > 0.5:
            text += f"\n\n⚠ arm state is {bridge['obs_age_s']:.1f} s old"
        try:
            self._status.content = text
        except Exception:  # noqa: BLE001
            pass
        del facade

    # ----------------------------------------------------------------- driver
    def serve(self) -> None:
        """Run the driver thread and block until interrupted."""
        self._thread.start()
        print(f"[studio] open http://localhost:{self.server.get_port()}")
        try:
            while not self._closing.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def close(self) -> None:
        if self._closing.is_set():
            return
        self._closing.set()
        self._stop.set()
        self._thread.join(timeout=30.0)
        try:
            self.viewer.close()
        except Exception:  # noqa: BLE001
            pass

    def _driver(self) -> None:
        idle = self.cell.facade(SimBus())
        idle.reset()
        self._draw(idle, force=True)
        while not self._closing.is_set():
            try:
                job = self._jobs.get(timeout=1.0 / _VIEW_HZ)
            except queue.Empty:
                idle.sync_twin()
                self._draw(idle)
                continue
            self._busy = True
            self._stop.clear()
            self._refresh_buttons()
            try:
                self._run_job(job)
            except Exception as exc:  # noqa: BLE001 -- a failed job must not kill the page
                self._log(f"{job} failed: {exc}")
                logger.error(traceback.format_exc())
            finally:
                self.cell.set_armed(False)
                self._policy = None
                self._mode = "idle"
                self._busy = False
                self._refresh_buttons()
                idle = self.cell.facade(SimBus())
                idle.reset()
                self._draw(idle, force=True)

    def _run_job(self, job: str) -> None:
        rig = self.cell.rig
        if job == "preview":
            if not self._fixed_camera and self.cell.hardware:
                self._log("preview refused: the only cameras ride the arms; use Execute in real")
                return
            self._run_graph(armed=False)
        elif job == "execute":
            if not self._armed_box.value:
                self._log("execute refused: arm the page first")
                return
            self._run_graph(armed=True)
        elif job == "replay":
            if not self._armed_box.value or not self._tape:
                self._log("replay refused: needs an armed page and a recorded preview")
                return
            self._mode = "replay"
            self.cell.set_armed(True)
            facade = self.cell.facade(SimBus())
            facade.on_tick = self._draw
            facade.reset()
            self._log(f"replaying {len(self._tape)} frames on the arms")
            issued = facade.replay(self._tape, ease_in_s=rig.homing.seconds, stop=self._stop)
            self._log(f"replay issued {issued}/{len(self._tape)} frames" + (" (stopped)" if self._stop.is_set() else ""))
            if rig.homing.on_exit and not self._stop.is_set():
                facade.ease_to(facade.home_targets(), rig.homing.seconds, stop=self._stop)
        elif job == "home":
            if not self._armed_box.value:
                self._log("home refused: arm the page first")
                return
            self._mode = "homing"
            self.cell.set_armed(True)
            facade = self.cell.facade(SimBus())
            facade.on_tick = self._draw
            facade.reset()
            errors = facade.ease_to(facade.home_targets(), rig.homing.seconds, stop=self._stop)
            self._log("at home: " + ", ".join(f"{facade.arm_names[a]} {e:.3f} rad" for a, e in errors.items()))
        else:
            self._log(f"unknown job {job!r}")

    def _run_graph(self, *, armed: bool) -> None:
        self._mode = "execute" if armed else "preview"
        self.cell.set_armed(armed)
        run_dir = self.out / f"{time.strftime('%Y%m%d_%H%M%S')}-{self._mode}"
        run_dir.mkdir(parents=True, exist_ok=True)
        self._clear_perception()
        self._run_dir = run_dir
        policy = self.cell.policy(self.graph, trace_dir=run_dir / "trace", on_tool=self._on_tool, **self.policy_options)
        self._policy = policy
        facade = policy.facade
        facade.on_tick = self._draw
        if not armed:
            facade.recording = []
        recorder = CameraRecorder(self.cell.cameras, run_dir).start() if self._video_box.value else None
        try:
            summary = run_graph(self.cell, policy, stop=self._stop, log=self._log)
        finally:
            if recorder is not None:
                videos = recorder.stop()
                self._log(f"video: {', '.join(v.name for v in videos) or 'none written'} in {run_dir}")
        if not armed and facade.recording:
            self._tape = list(facade.recording)
            self._log(f"preview recorded {len(self._tape)} frames; replay is available")
        self._draw_conclusions()
        (run_dir / "summary.json").write_text(json.dumps(summary.as_dict(), indent=2, default=str))
        self._log(f"{self._mode}: {summary.termination or 'ended'}; {run_dir}")
        self._set_outcome(summary)

    def _set_outcome(self, summary: Any) -> None:
        """The last run's verdict, where it cannot be missed."""
        if summary.graph_error:
            reason = summary.graph_error.split("first node error -- ", 1)[-1]
            text = f"**{self._mode} failed** after {summary.steps} steps: {reason}"
        elif summary.stopped or summary.interrupted:
            text = f"**{self._mode} stopped** after {summary.steps} steps"
        else:
            exit_status = ""
            result = summary.graph_result
            if isinstance(result, dict):
                exit_status = str(result.get("exit") or result.get("exit_status") or "")
            text = f"**{self._mode} finished** after {summary.steps} steps" + (f": {exit_status}" if exit_status else "")
        try:
            self._outcome.content = text
        except Exception:  # noqa: BLE001
            pass
