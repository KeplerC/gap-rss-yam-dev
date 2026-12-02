#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Run a graph on the real rig, through the tool surface it was trained on.

The task's environment is built as a kinematic twin, the arms are reached over
rr-session (the controllers checkout) and the cameras directly, and the graph
runs exactly as ``tools/bench_run.py --policy graph`` runs it in sim. See
``robosimstudio_gap.real`` and ``docs/real_yam.md``; ``tools/real_studio.py``
is the same thing as a browser page.

Modes, from least to most consequential::

    # 1. Everything but hardware: the twin renders its own cameras, the arms are
    #    faked. Proves the graph runs through the real code path on this machine.
    uv run python tools/real_run.py --rig configs/real/<rig>.yaml \\
        --task-root <tasks> --task <suite/variant> --graph <workflow dir> --no-hardware

    # 2. Preflight: CAN links, both arms reporting, cameras streaming, the
    #    calibration sanity-checked against a real depth frame. No motion.
    uv run python tools/real_run.py --rig ... --task ... --graph ... --check

    # 3. Dry run: real cameras, real arm state, and every joint target the graph
    #    produces goes to the twin only. The arms hold. No motion.
    uv run python tools/real_run.py --rig ... --task ... --graph ... --dry-run

    # 4. The arms move. Typed confirmation, e-stop in hand.
    uv run python tools/real_run.py --rig ... --task ... --graph ...

``--graph`` accepts a workflow directory, a gap-self-learning iteration
directory, or a whole gap-self-learning run directory (its best-evaluated
iterate is chosen).
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from robosimstudio_gap.real.runner import (  # noqa: E402
    RealCell,
    SessionProcess,
    make_twin,
    resolve_graph,
    run_graph,
)

__all__ = ["SessionProcess", "create_parser", "main", "preflight", "resolve_graph", "table_plane_z"]

logger = logging.getLogger("real_run")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rig", required=True, help="the rig file, see configs/real/")
    parser.add_argument("--task", required=True, help="<suite>/<variant>, the task whose rig the graph was trained on")
    parser.add_argument("--task-root", action="append", default=[], metavar="DIR", help="extra task roots; repeatable")
    parser.add_argument("--graph", required=True, help="workflow dir, gsl iteration dir, or gsl run dir")
    parser.add_argument("--episode", type=int, default=0, help="which episode draw the twin's scene takes")
    parser.add_argument("--perception", default="vision", help="graph input: vision (default) or oracle")
    parser.add_argument("--ik", default="auto", help="IK backend, as bench_run --ik")
    parser.add_argument("--motion", default="osc", help="motion mode, as bench_run --motion")
    parser.add_argument("--settle-steps", type=int, default=60)
    parser.add_argument("--bus-timeout", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=0, help="step budget; 0 = the task's own")
    parser.add_argument("--speed", type=float, default=1.0, help="tick-rate scale: 0.5 moves at half speed")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default="outputs/real")
    parser.add_argument("--name", default="", help="run directory name; default is a timestamp")
    mode = parser.add_argument_group("mode")
    mode.add_argument("--check", action="store_true", help="preflight only; no motion")
    mode.add_argument("--dry-run", action="store_true", help="real sensors, targets to the twin only; no motion")
    mode.add_argument("--no-hardware", action="store_true", help="fake arms and rendered cameras; no hardware at all")
    mode.add_argument("--no-launch-session", action="store_true", help="rr-session is already running")
    mode.add_argument("--yes", action="store_true", help="skip the typed confirmation (scripted use)")
    return parser


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------
def _read(path: str) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def _can_status(interface: str) -> dict[str, Any]:
    state = _read(f"/sys/class/net/{interface}/operstate")
    device = Path(f"/sys/class/net/{interface}/device").resolve()
    serial = _read(str(device.parent / "serial")) or _read(str(device / "serial"))
    bitrate = ""
    try:
        details = subprocess.run(["ip", "-details", "link", "show", interface], capture_output=True, text=True)
        if "bitrate" in details.stdout:
            after = details.stdout.split("bitrate", 1)[1].split()
            bitrate = after[0] if after else ""
    except OSError:
        pass
    return {"interface": interface, "state": state, "adapter_serial": serial, "bitrate": bitrate}


def _save_image(path: Path, image: np.ndarray) -> None:
    try:
        import imageio.v3 as iio  # noqa: PLC0415

        iio.imwrite(path, image)
    except ImportError:
        from PIL import Image  # noqa: PLC0415

        Image.fromarray(image).save(path)


def _depth_to_png(depth: np.ndarray) -> np.ndarray:
    valid = depth[np.isfinite(depth) & (depth > 0)]
    hi = float(np.percentile(valid, 99)) if valid.size else 1.0
    scaled = np.clip(depth / max(hi, 1e-6), 0.0, 1.0)
    return (255 * (1.0 - scaled)).astype(np.uint8)


def table_plane_z(depth: np.ndarray, intrinsics: np.ndarray, pose_matrix: np.ndarray, *, window: float = 0.3) -> dict:
    """Where the middle of a depth frame lands in the world, through a camera pose.

    The same pinhole and transform the geometry tools use, so if the median
    lands on the work surface the calibration and the frame conventions hold
    for the real camera; if it does not, nothing downstream would either.
    """
    height, width = depth.shape
    rows = slice(int(height * (0.5 - window / 2)), int(height * (0.5 + window / 2)))
    cols = slice(int(width * (0.5 - window / 2)), int(width * (0.5 + window / 2)))
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    region = np.zeros_like(depth, dtype=bool)
    region[rows, cols] = True
    valid = region & np.isfinite(depth) & (depth >= 0.015) & (depth <= 20.0)
    if not np.any(valid):
        return {"points": 0}
    z = depth[valid]
    x = (u[valid] - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (v[valid] - intrinsics[1, 2]) * z / intrinsics[1, 1]
    cam = np.stack([x, y, z, np.ones_like(z)], axis=1)
    world = (pose_matrix @ cam.T).T[:, :3]
    return {
        "points": int(valid.sum()),
        "median_xyz": [float(v) for v in np.median(world, axis=0)],
        "z_p10_p90": [float(np.percentile(world[:, 2], 10)), float(np.percentile(world[:, 2], 90))],
    }


def preflight(cell: RealCell, out: Path) -> dict:
    """CAN, arms, cameras and calibration, reported and written to ``check/report.json``."""
    from robosimstudio.core.bus import SimBus  # noqa: PLC0415
    from robosimstudio.core.math import xform_from_matrix  # noqa: PLC0415

    rig, env, bridge, cameras = cell.rig, cell.env, cell.bridge, cell.cameras
    facade = cell.facade(SimBus())
    report: dict[str, Any] = {"ok": True, "warnings": [], "can": [], "arms": [], "cameras": [], "table": {}}

    def warn(message: str) -> None:
        report["warnings"].append(message)
        print(f"  WARN  {message}")

    print("[check] CAN")
    for arm in rig.arms:
        if not arm.can_interface or not cell.hardware:
            continue
        status = _can_status(arm.can_interface)
        report["can"].append({"arm": arm.name, **status})
        line = (
            f"{arm.name:>6}: {arm.can_interface} {status['state'] or '?'} bitrate={status['bitrate'] or '?'} "
            f"adapter={status['adapter_serial'] or '?'}"
        )
        if status["state"] != "up":
            report["ok"] = False
            print(f"  FAIL  {line}")
        elif arm.adapter_serial and status["adapter_serial"] and status["adapter_serial"] != arm.adapter_serial:
            report["ok"] = False
            print(f"  FAIL  {line}: expected adapter {arm.adapter_serial} -- the interfaces may be swapped")
        else:
            print(f"  ok    {line}")

    print("[check] arms")
    measured = bridge.measured()
    if measured is None:
        report["ok"] = False
        print("  FAIL  no observation from the arms")
    else:
        facade.sync_twin(measured)
        for arm_id, name in enumerate(facade.arm_names):
            vec = measured[rig.arm_keys[name]]
            home = facade.home_targets()[arm_id]
            position, _ = env.arm(name).ee_pose(env.state)
            entry = {
                "arm": name,
                "joints_rad": [float(v) for v in vec[:6]],
                "gripper_open_fraction": float(vec[6]),
                "distance_to_home_rad": float(np.linalg.norm(vec[:6] - home)),
                "ee_position_world": [float(v) for v in np.asarray(position)],
            }
            report["arms"].append(entry)
            degs = ", ".join(f"{np.degrees(v):6.1f}" for v in vec[:6])
            print(
                f"  ok    {name:>6}: joints [{degs}] deg, gripper {vec[6]:.2f} open, "
                f"{entry['distance_to_home_rad']:.2f} rad from home, tool at "
                f"({position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}) m"
            )

    print("[check] cameras")
    if cell.camera_error:
        report["ok"] = False
        print(f"  FAIL  {cell.camera_error}")
    frames = cameras.frames()
    check_dir = out / "check"
    check_dir.mkdir(parents=True, exist_ok=True)
    body_q = np.asarray(env.state.body_q.numpy(), dtype=np.float64)
    overhead_candidates = []
    for spec in env.cameras:
        if spec.name not in rig.camera_names:
            continue
        frame = frames.get(spec.name)
        entry: dict[str, Any] = {"camera": spec.name}
        if frame is None:
            report["ok"] = False
            print(f"  FAIL  {spec.name}: no frame")
            report["cameras"].append(entry)
            continue
        rgb, depth = frame["rgb"], frame.get("depth")
        k = np.asarray(cameras.intrinsics(spec.name), dtype=np.float64)
        same_size = (spec.width, spec.height) == (rgb.shape[1], rgb.shape[0])
        expected = spec if same_size else spec.scaled(rgb.shape[1], rgb.shape[0])
        delta = np.abs(k - np.asarray(expected.intrinsics, dtype=np.float64))
        valid_fraction = float(np.mean((depth > 0) & np.isfinite(depth))) if depth is not None else None
        entry.update(
            {
                "shape": list(rgb.shape),
                "intrinsics": k.tolist(),
                "intrinsics_max_abs_delta_px": float(delta.max()),
                "depth_valid_fraction": valid_fraction,
            }
        )
        _save_image(check_dir / f"{spec.name}_rgb.png", rgb)
        if depth is not None:
            _save_image(check_dir / f"{spec.name}_depth.png", _depth_to_png(depth))
        print(
            f"  ok    {spec.name}: {rgb.shape[1]}x{rgb.shape[0]} fx={k[0, 0]:.1f} fy={k[1, 1]:.1f} "
            f"cx={k[0, 2]:.1f} cy={k[1, 2]:.1f} (rig says fx={expected.intrinsics[0, 0]:.1f}, "
            f"max |dK|={delta.max():.1f} px), depth valid {valid_fraction or 0:.0%}"
        )
        if delta.max() > 25.0:
            warn(f"{spec.name}: intrinsics differ from the task rig's by up to {delta.max():.0f} px")
        report["cameras"].append(entry)
        if spec.parent_body < 0 and depth is not None:
            overhead_candidates.append((spec, depth, k))

    print("[check] calibration")
    surface_z = getattr(env.handles, "surface_z", None)
    for name, fit in getattr(cell, "depth_fits", {}).items():
        applied = abs(cameras.depth_gain(name) - fit.gain) < 1e-9
        report.setdefault("depth_gain", {})[name] = {**fit.__dict__, "applied": applied}
        print(
            f"  {'ok  ' if applied else 'WARN'}  {name}: depth gain {fit.gain:.4f} ({'applied' if applied else 'not applied'}); "
            f"surface read {fit.bias_m * 1000:+.0f} mm off, plane tilt {fit.tilt_deg:.1f} deg"
        )
        if fit.tilt_deg > 2.0:
            warn(f"{name}: the surface plane is {fit.tilt_deg:.1f} deg off horizontal -- a camera pose error a gain cannot fix")
    if overhead_candidates:
        spec, depth, k = overhead_candidates[0]
        pose = spec.pose_on_body(body_q)
        result = table_plane_z(depth, k, pose)
        result["camera"] = spec.name
        result["camera_pose"] = [float(v) for v in xform_from_matrix(pose)]
        result["surface_z"] = None if surface_z is None else float(surface_z)
        report["table"] = result
        if result.get("points", 0) == 0:
            warn(f"{spec.name}: no valid depth in the frame's middle")
        else:
            median = result["median_xyz"]
            line = (
                f"{spec.name}: the middle of the frame lands at ({median[0]:.3f}, {median[1]:.3f}, "
                f"{median[2]:.3f}) m in the world"
            )
            if surface_z is not None:
                off = median[2] - float(surface_z)
                line += f"; work surface is z={float(surface_z):.3f} (off by {off * 1000:+.0f} mm)"
                if abs(off) > 0.05:
                    warn(line + " -- more than 50 mm: check the camera pose or that the middle of the view is the table")
                else:
                    print(f"  ok    {line}")
            else:
                print(f"  info  {line}")
    else:
        print("  info  no world-fixed camera to check the calibration with")

    (check_dir / "report.json").write_text(json.dumps(report, indent=2))
    verdict = "PASS" if report["ok"] and not report["warnings"] else ("PASS with warnings" if report["ok"] else "FAIL")
    print(f"[check] {verdict}; report in {check_dir / 'report.json'}")
    return report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def confirm(args: argparse.Namespace, cell: RealCell, graph: Path) -> None:
    rig = cell.rig
    print()
    print("About to drive the REAL arms.")
    print(f"  graph:   {graph}")
    print(f"  task:    {args.task}")
    print(f"  rig:     {rig.path}")
    print(f"  ticks:   {cell.control_hz:.1f} Hz (speed x{args.speed})")
    print(f"  arms:    {', '.join(f'{a.name} ({a.can_interface or a.bridge_key})' for a in rig.arms)}")
    print(f"  cameras: {', '.join(rig.camera_names) or 'none'}")
    print("Keep the e-stop in hand and the workspace clear. The arms home first, and again on exit.")
    if args.yes:
        print("(--yes: proceeding without confirmation)")
        return
    if input('Type "MOVE" to proceed: ').strip() != "MOVE":
        raise SystemExit("aborted")


def main() -> int:
    args = create_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from robosimstudio_gap.real import load_rig_config  # noqa: PLC0415

    rig = load_rig_config(args.rig)
    graph = resolve_graph(Path(args.graph))
    out = Path(args.out) / (args.name or time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    armed = not (args.check or args.dry_run or args.no_hardware)

    env = make_twin(
        args.task,
        task_roots=tuple(args.task_root),
        render=args.no_hardware,
        device=args.device,
        max_steps=args.max_steps,
        episode=args.episode,
    )
    cell = RealCell(
        rig,
        env,
        hardware=not args.no_hardware,
        launch_session=not args.no_launch_session,
        out=out,
        speed=args.speed,
        max_steps=args.max_steps,
        tolerate_cameras=args.check,
    )
    summary: dict[str, Any] = {"graph": str(graph), "task": args.task, "rig": str(rig.path), "armed": armed}
    try:
        cell.start()
        if args.check:
            report = preflight(cell, out)
            return 0 if report["ok"] else 1

        policy = cell.policy(
            graph,
            trace_dir=out / "trace",
            perception=args.perception,
            ik_backend=args.ik,
            motion=args.motion,
            settle_steps=args.settle_steps,
            bus_timeout=args.bus_timeout,
        )
        if armed:
            confirm(args, cell, graph)
            cell.set_armed(True)
        else:
            print(f"[real] {'no hardware' if args.no_hardware else 'dry run'}: the arms will not move")
        result = run_graph(cell, policy)
        summary.update(result.as_dict())
        return 0 if result.ok else 1
    finally:
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        cell.close()
        env.close()
        print(f"[real] -> {out}")


if __name__ == "__main__":
    raise SystemExit(main())
