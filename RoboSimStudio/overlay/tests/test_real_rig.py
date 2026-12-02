# SPDX-License-Identifier: Apache-2.0
"""The real-rig pieces that need no hardware and no GPU: wire parsing, the fake
bridge, gripper fraction mapping, the rig file, graph resolution, and the
calibration self-check's geometry."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from robosimstudio_gap.real.bridge import FakeBridge, YamBridge, parse_observation
from robosimstudio_gap.real.config import load_rig_config
from robosimstudio_gap.real.facade import real_gripper_fraction, sim_gripper_fraction

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import real_run  # noqa: E402


# ------------------------------------------------------------------ bridge
def test_parse_observation_accepts_bytes_and_str_keys():
    wire = {
        b"timestamp": 1.0,
        b"right": {b"joint_pos": np.arange(7, dtype=np.float32)},
        "left": {"joint_pos": [0.1] * 7},
    }
    parsed = parse_observation(wire, ("right", "left"))
    assert parsed is not None
    assert parsed["right"].tolist() == list(range(7))
    assert parsed["left"].shape == (7,)


def test_parse_observation_is_none_until_every_arm_reports():
    wire = {b"right": {b"joint_pos": np.zeros(7, dtype=np.float32)}}
    assert parse_observation(wire, ("right", "left")) is None
    assert parse_observation(None, ("right",)) is None
    short = {b"right": {b"joint_pos": np.zeros(6, dtype=np.float32)}}
    assert parse_observation(short, ("right",)) is None
    bad = {b"right": {b"joint_pos": np.array([np.nan] * 7, dtype=np.float32)}}
    assert parse_observation(bad, ("right",)) is None


def test_fake_bridge_follows_commands_and_clips_gripper():
    bridge = FakeBridge({"right": np.zeros(7), "left": np.ones(7)}, arms=("right", "left"))
    assert bridge.wait_for_observation()
    bridge.seed_hold()
    bridge.command("right", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], gripper=1.7)
    joints = bridge.joints()
    assert joints["right"][:6].tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert joints["right"][6] == 1.0
    assert joints["left"].tolist() == [1.0] * 7
    assert bridge.stats()["commands"] == 1


# ----------------------------------------------------------------- gripper
def test_gripper_fractions_are_identity_without_a_measured_width():
    for f in (0.0, 0.3, 1.0):
        assert real_gripper_fraction(f, sim_span_m=0.094, real_open_width_m=None) == f
        assert sim_gripper_fraction(f, sim_span_m=0.094, real_open_width_m=None) == f


def test_gripper_fractions_preserve_jaw_gap_when_the_real_hand_opens_less():
    # The real hand's 1.0 is 85 mm; the sim hand's is 94 mm. A sim fraction of
    # 0.5 (47 mm) is 47/85 of the real hand's travel.
    real = real_gripper_fraction(0.5, sim_span_m=0.094, real_open_width_m=0.085)
    assert real == pytest.approx(0.047 / 0.085)
    assert sim_gripper_fraction(real, sim_span_m=0.094, real_open_width_m=0.085) == pytest.approx(0.5)
    # Wider than the real hand can open clips at 1.0 rather than asking for more.
    assert real_gripper_fraction(1.0, sim_span_m=0.094, real_open_width_m=0.085) == 1.0


# --------------------------------------------------------------- rig file
def test_rig_file_round_trip(tmp_path: Path):
    (tmp_path / "ctrl").mkdir()
    rig_yaml = tmp_path / "rig.yaml"
    rig_yaml.write_text(
        "\n".join(
            [
                "controllers_dir: ctrl",
                "session_config: configs/yam/session.yaml",
                "bridge: {host: 10.0.0.2, port: 9100, republish_hz: 50}",
                "control_hz: 30",
                "arms:",
                "  - {name: right, can_interface: can_follow_r, adapter_serial: 'A1'}",
                "  - {name: left, bridge_key: l, can_interface: can_follow_l}",
                "cameras:",
                "  - {name: overhead, serial: '123', width: 1280, height: 720, fps: 15, depth: {min_m: 0.1, max_m: 0.75, spatial: true}}",
                "gripper: {open_width_m: 0.085}",
                "homing: {at_start: false, on_exit: false, seconds: 3, home_q: [0, 0, 0, 0, 0, 0]}",
            ]
        )
    )
    rig = load_rig_config(rig_yaml)
    assert rig.controllers_dir == (tmp_path / "ctrl").resolve()
    assert rig.bridge_host == "10.0.0.2" and rig.bridge_port == 9100 and rig.republish_hz == 50.0
    assert rig.control_hz == 30.0
    assert rig.arm_keys == {"right": "right", "left": "l"}
    assert rig.arms[0].adapter_serial == "A1"
    assert rig.camera_names == ("overhead",)
    assert rig.cameras[0].width == 1280
    assert rig.cameras[0].depth_min_m == 0.1 and rig.cameras[0].depth_max_m == 0.75
    assert rig.cameras[0].spatial is True and rig.cameras[0].temporal is False
    assert rig.gripper.open_width_m == 0.085
    assert rig.homing.at_start is False and rig.homing.on_exit is False and rig.homing.seconds == 3.0
    assert rig.homing.home_q == (0.0,) * 6


def test_rig_file_requires_arms(tmp_path: Path):
    rig_yaml = tmp_path / "rig.yaml"
    rig_yaml.write_text("controllers_dir: .\nsession_config: s.yaml\narms: []\n")
    with pytest.raises(ValueError):
        load_rig_config(rig_yaml)


def test_shipped_rig_file_loads():
    rig = load_rig_config(REPO / "configs" / "real" / "yam_bimanual_d405.yaml")
    assert {arm.name for arm in rig.arms} == {"right", "left"}
    assert "overhead" in rig.camera_names and "right_wrist" in rig.camera_names


# --------------------------------------------------------- graph resolution
def _workflow(dir_: Path) -> Path:
    dir_.mkdir(parents=True)
    (dir_ / "workflow.json").write_text("{}")
    return dir_


def test_resolve_graph_accepts_a_workflow_directory(tmp_path: Path):
    wf = _workflow(tmp_path / "graph")
    assert real_run.resolve_graph(wf) == wf.resolve()


def test_resolve_graph_accepts_an_iteration_directory(tmp_path: Path):
    wf = _workflow(tmp_path / "k004" / "workflow")
    assert real_run.resolve_graph(tmp_path / "k004") == wf.resolve()


def test_resolve_graph_picks_the_best_evaluated_iterate_of_a_run(tmp_path: Path):
    run = tmp_path / "run"
    for k in (0, 3, 7):
        _workflow(run / "iterations" / f"k{k:03d}" / "workflow")
    (run / "state.json").write_text(json.dumps({"best_eval_iteration": 3}))
    assert real_run.resolve_graph(run) == (run / "iterations" / "k003" / "workflow").resolve()


def test_resolve_graph_falls_back_to_the_last_iterate(tmp_path: Path):
    run = tmp_path / "run"
    for k in (0, 2):
        _workflow(run / "iterations" / f"k{k:03d}" / "workflow")
    (run / "state.json").write_text(json.dumps({"best_eval_iteration": -1}))
    assert real_run.resolve_graph(run) == (run / "iterations" / "k002" / "workflow").resolve()


def test_resolve_graph_refuses_nonsense(tmp_path: Path):
    with pytest.raises(SystemExit):
        real_run.resolve_graph(tmp_path)


# ------------------------------------------------------- calibration check
def test_table_plane_check_lands_on_the_surface():
    # A camera one metre above the origin looking straight down, x right, y
    # toward -y world (the pinhole convention the geometry tools use), sees a
    # flat table at depth 1.0 everywhere: every back-projected point is z = 0.
    height, width = 48, 64
    depth = np.full((height, width), 1.0, dtype=np.float32)
    k = np.array([[50.0, 0.0, width / 2], [0.0, 50.0, height / 2], [0.0, 0.0, 1.0]])
    pose = np.eye(4)
    pose[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    pose[2, 3] = 1.0
    result = real_run.table_plane_z(depth, k, pose)
    assert result["points"] > 0
    assert result["median_xyz"][2] == pytest.approx(0.0, abs=1e-6)
    assert result["z_p10_p90"] == pytest.approx([0.0, 0.0], abs=1e-6)
    # Zero depth is "no reading" and is ignored.
    depth[:] = 0.0
    assert real_run.table_plane_z(depth, k, pose)["points"] == 0


def _wire(right, left):
    return {
        b"timestamp": 1.0,
        b"right": {b"joint_pos": np.asarray(right, dtype=np.float32)},
        b"left": {b"joint_pos": np.asarray(left, dtype=np.float32)},
    }


def test_disarmed_bridge_replies_a_frozen_hold_not_the_live_pose():
    bridge = YamBridge(host="127.0.0.1", port=0, arms=("right", "left"), armed=False)
    try:
        assert bridge._action() == {}
        bridge.server.latest_observation = _wire([0.0] * 6 + [1.0], [0.1] * 6 + [1.0])
        bridge.seed_hold()
        # The arm sags: the encoders now read lower. The reply must not follow.
        bridge.server.latest_observation = _wire([-0.3] * 6 + [1.0], [-0.2] * 6 + [1.0])
        bridge.measured()
        action = bridge._action()
        assert action["right"]["joint_pos"] == pytest.approx([0.0] * 6)
        assert action["left"]["joint_pos"] == pytest.approx([0.1] * 6)
        # A preview's commands move the twin, never the disarmed reply.
        bridge.command("right", [0.5] * 6, gripper=0.2)
        assert bridge.joints()["right"][:6].tolist() == pytest.approx([0.5] * 6)
        assert bridge._action()["right"]["joint_pos"] == pytest.approx([0.0] * 6)
        # Arming re-seeds from the measured pose, so the twin's excursion is not the first real target.
        bridge.set_armed(True)
        assert bridge._action()["right"]["joint_pos"] == pytest.approx([-0.3] * 6)
        assert bridge.joints()["right"][:6].tolist() == pytest.approx([-0.3] * 6)
    finally:
        bridge.close()


# ------------------------------------------------------------ settling
def test_settled_needs_a_full_window_of_unchanging_error():
    from robosimstudio_gap.real.facade import settled

    falling = [0.5, 0.4, 0.3, 0.2, 0.1]
    assert not settled(falling, window=5, epsilon=0.002)
    # Ten ticks at the same steady-state error, well outside the sim tolerance.
    steady = falling + [0.03, 0.031, 0.030, 0.029, 0.030, 0.031, 0.030, 0.030, 0.029, 0.030]
    assert settled(steady, window=10, epsilon=0.005)
    assert not settled(steady, window=10, epsilon=0.001)
    assert not settled(steady[:6], window=10, epsilon=0.005)


def test_bridge_reports_a_stale_arm_and_withholds_measurements():
    import time

    bridge = YamBridge(host="127.0.0.1", port=0, arms=("right", "left"), armed=False, stale_after_s=0.5)
    try:
        now = time.time()
        fresh = {
            b"timestamp": now,
            b"right": {b"joint_pos": np.zeros(7, dtype=np.float32), b"stamp": now},
            b"left": {b"joint_pos": np.zeros(7, dtype=np.float32), b"stamp": now},
        }
        bridge.server.latest_observation = fresh
        assert bridge.measured() is not None and bridge.stale_arms() == []
        fresh[b"right"][b"stamp"] = now - 5.0
        assert bridge.measured() is None
        assert bridge.stale_arms() == ["right"]
        assert bridge.ages()["right"] > 4.0
        assert bridge.stats()["stale_arms"] == ["right"]
        # Without stamps (an older agent) nothing is ever stale.
        del fresh[b"right"][b"stamp"], fresh[b"left"][b"stamp"]
        assert bridge.measured() is not None and bridge.stale_arms() == []
    finally:
        bridge.close()


def test_rig_file_motion_and_stale_defaults():
    rig = load_rig_config(REPO / "configs" / "real" / "yam_bimanual_d405.yaml")
    assert rig.motion.settle_window_s == 0.25 and rig.motion.arrival_tolerance_m == 0.015
    assert rig.stale_after_s == 0.5
    assert rig.homing.home_q == (0.0,) * 6


# ------------------------------------------------------------- visuals
def test_fit_box_recovers_a_rotated_slab_despite_outliers():
    from robosimstudio_gap.real.visuals import fit_box

    rng = np.random.default_rng(0)
    n = 4000
    local = np.stack([rng.uniform(-0.05, 0.05, n), rng.uniform(-0.03, 0.03, n), rng.uniform(0.0, 0.03, n)], axis=1)
    yaw = 0.6
    rot = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    pts = local @ rot.T + np.array([0.5, -0.3, 0.75])
    pts = np.vstack([pts, [[0.5, -0.3, -2.0], [3.0, -0.3, 0.75]]])  # two wild depth pixels
    box = fit_box(pts)
    assert box is not None
    # The 2..98 percentile trim takes ~4% off each extent, by design.
    assert box.extents[0] == pytest.approx(0.096, abs=0.006)
    assert box.extents[1] == pytest.approx(0.058, abs=0.005)
    assert box.extents[2] == pytest.approx(0.029, abs=0.004)
    assert (box.yaw - yaw + np.pi / 2) % np.pi - np.pi / 2 == pytest.approx(0.0, abs=0.03)
    assert box.center[2] == pytest.approx(0.765, abs=0.004)
    assert fit_box(pts[:3]) is None


def test_overlay_mask_tints_and_subsamples():
    from robosimstudio_gap.real.visuals import overlay_mask

    rgb = np.zeros((10, 20, 3), dtype=np.uint8)
    mask = np.zeros((20, 40), dtype=np.uint8)
    mask[4:10, 8:20] = 1  # full-res mask, panel at half resolution
    out = overlay_mask(rgb, mask, (255, 0, 0), alpha=1.0, box=(8, 4, 20, 10))
    assert out[3, 6].tolist() == [255, 0, 0]
    assert out[0, 0].tolist() == [0, 0, 0]
    assert out.shape == rgb.shape


# -------------------------------------------------------- depth gain
def _synthetic_overhead(depth_scale_error: float, tilt_deg: float = 0.0):
    """A camera 0.47 m above a table at z=0.75, looking straight down, whose depth reads too far."""
    from robosimstudio.core.math import transform_matrix

    height, width = 180, 320
    k = np.array([[300.0, 0.0, width / 2], [0.0, 300.0, height / 2], [0.0, 0.0, 1.0]])
    # OpenCV camera: +z forward (down), +x right, +y "down" in the image = -y world.
    pose = np.eye(4)
    pose[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    pose[:3, 3] = (0.5, 0.0, 1.22)
    v, u = np.mgrid[0:height, 0:width]
    # True range to the table along each ray (a flat table at z = 0.75).
    x = (u - k[0, 2]) / k[0, 0]
    y = (v - k[1, 2]) / k[1, 1]
    true_z = (1.22 - 0.75) * np.ones_like(x)
    depth = true_z * (1.0 + depth_scale_error)
    # A box on the table, 30 mm tall, in one corner.
    depth[20:60, 40:100] -= 0.03 * (1.0 + depth_scale_error)
    return depth.astype(np.float32), k, pose


def test_depth_gain_recovers_a_range_scale_error():
    from robosimstudio_gap.real.depth_calibration import fit_depth_gain

    depth, k, pose = _synthetic_overhead(0.027)
    fit = fit_depth_gain(depth, k, pose, 0.75, stride=2)
    assert fit is not None
    assert fit.gain == pytest.approx(1 / 1.027, abs=1e-4)
    assert fit.bias_m == pytest.approx(-0.47 * 0.027, abs=1e-3)
    assert fit.tilt_deg < 0.1
    assert fit.pixels > 2000


def test_depth_gain_needs_the_surface_in_view():
    from robosimstudio_gap.real.depth_calibration import fit_depth_gain

    depth, k, pose = _synthetic_overhead(0.0)
    depth[:] = 0.0
    assert fit_depth_gain(depth, k, pose, 0.75) is None
    depth[:] = 0.2  # everything far above the table
    assert fit_depth_gain(depth, k, pose, 0.75) is None
