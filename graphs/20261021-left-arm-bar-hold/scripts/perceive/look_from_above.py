"""Stand the right wrist camera over the work area, looking down, before perceiving.

The bench this graph runs on has ONE camera, a D405 on the right wrist. The
perception stages pick the overhead view when there is one and fall back to
whatever camera the observation carries -- which here is a wrist camera wherever
the arm happens to be, and at the folded home it looks at the arm's own base. So
the arm is put where the camera sees the bar and the sponge first.

The camera's mount is read, not assumed: the observation stamps the camera with
its pose and ``robot.get_ee_pose`` gives the TCP's, so ``T_tcp_cam`` is measured
from the same twin every other stage plans on, whichever hand and extrinsic it
carries. The target camera pose is then made into a TCP pose and planned with the
wrist locked.

Candidates, in order: the highest view first (the most bench in frame), looking
straight down and then tilted away from the arm, at eight wrist rolls each. A
camera that looks straight down from too high is out of the arm's reach; a tilted
one stands nearer the base for the same view, which is why tilt is the fallback
and not the first choice -- it foreshortens the far edge.
"""

import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    look_pose: dict[str, Any]
    camera_height_m: float
    tilt_deg: float


def _quat_to_mat(w: float, x: float, y: float, z: float) -> np.ndarray:
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _mat_to_quat(m: np.ndarray) -> dict[str, float]:
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = ((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s)
    return {"w": float(q[0]), "x": float(q[1]), "y": float(q[2]), "z": float(q[3])}


def _pose_matrix(pose: Any) -> np.ndarray:
    """A 4x4 from whichever form a pose arrives in: dict, [x y z qw qx qy qz], or 4x4."""
    T = np.eye(4)
    if isinstance(pose, dict):
        p, r = pose["position"], pose["rotation"]
        T[:3, :3] = _quat_to_mat(float(r["w"]), float(r["x"]), float(r["y"]), float(r["z"]))
        T[:3, 3] = [float(p["x"]), float(p["y"]), float(p["z"])]
        return T
    arr = np.asarray(pose, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr
    arr = arr.reshape(-1)
    T[:3, :3] = _quat_to_mat(*arr[3:7])
    T[:3, 3] = arr[:3]
    return T


def _camera(observation: dict[str, Any], name: str) -> dict[str, Any]:
    frames = observation.get("cameras") or []
    if isinstance(frames, dict):
        frames = list(frames.values())
    for frame in frames:
        if str(frame.get("name", "")) == name:
            return frame
    raise ValueError(f"the observation has no camera named {name!r}")


def _camera_pose(eye: np.ndarray, view: np.ndarray, roll_deg: float) -> np.ndarray:
    """OpenCV camera basis (+z forward, +y down) at `eye`, looking along `view`."""
    z = view / np.linalg.norm(view)
    seed = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(seed, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    a = math.radians(roll_deg)
    x, y = math.cos(a) * x + math.sin(a) * y, -math.sin(a) * x + math.cos(a) * y
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = eye
    return T


def _seed_from_camera(ctx: NodeContext, observation: dict[str, Any], camera_name: str, query: str) -> dict[str, float] | None:
    """Where `query` is, from a fixed camera (the overhead), as the point to look at -- or None."""
    try:
        frame = _camera(observation, camera_name)
    except ValueError:
        return None
    found = ctx.tool("sam3.segment_text", image=frame["rgb"], query=query, max_results=3)
    masks, scores = found.get("masks") or [], [float(v) for v in (found.get("scores") or [])]
    if not masks:
        return None
    best = int(np.argmax(scores))
    cloud = ctx.tool("geometry.mask_to_world_points", mask=np.asarray(masks[best], dtype=np.uint8),
                     depth=frame["depth"], intrinsics=frame["intrinsics"], camera_pose=frame["pose"])
    points = np.asarray(cloud["points"]["points"], dtype=np.float64).reshape(-1, 3)
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 20:
        return None
    centre = np.median(points, axis=0)
    print(f"[look] {query!r} in the {camera_name} view at ({centre[0]:.3f}, {centre[1]:.3f}), score {scores[best]:.2f}")
    return {"x": float(centre[0]), "y": float(centre[1])}


def run(
    ctx: NodeContext,
    look_at: dict[str, float],
    arm_id: int = 0,
    camera_name: str = "right_wrist",
    heights_m: list[float] | None = None,
    tilts_deg: list[float] | None = None,
    away_from: dict[str, float] | None = None,
    max_position_error_m: float = 0.02,
    max_rotation_error_rad: float = 0.10,
    target_query: str = "",
    seed_camera: str = "overhead",
) -> Output:
    # Open the hand first: a closed crank hand puts both fingertips in the bottom
    # middle of the wrist camera's frame -- the first live look lost the sponge
    # behind them -- while open they stand out at the corners.
    ctx.tool("robot.open_gripper", settle_steps=30, arm_id=arm_id)
    heights_m = list(heights_m or (0.45, 0.40, 0.35, 0.30))
    tilts_deg = list(tilts_deg or (0.0, 20.0, 35.0))
    observation = ctx.tool("robot.get_observation")
    # Aim at the object itself when a fixed camera can find it; the stated
    # `look_at` is the fallback (a fixed aim once left the sponge at the edge
    # of the wrist's view).
    if target_query:
        seeded = _seed_from_camera(ctx, observation, seed_camera, target_query)
        if seeded is not None:
            look_at = seeded
        else:
            print(f"[look] no {target_query!r} in the {seed_camera} view; looking at the stated point")
    T_w_cam = _pose_matrix(_camera(observation, camera_name)["pose"])
    T_w_tcp = _pose_matrix(ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"])
    T_tcp_cam = np.linalg.inv(T_w_tcp) @ T_w_cam

    surface_z = float(ctx.tool("robot.describe_workspace", arm_id=arm_id)["surface_z"])
    target = np.array([float(look_at["x"]), float(look_at["y"]), surface_z])
    # Tilt leans the camera to look AWAY from the arm, so the eye moves toward it.
    origin = T_w_tcp[:3, 3] if away_from is None else np.array([float(away_from["x"]), float(away_from["y"]), 0.0])
    outward = target[:2] - origin[:2]
    outward = outward / max(float(np.linalg.norm(outward)), 1.0e-6)

    tried = 0
    for height in heights_m:
        for tilt in tilts_deg:
            t = math.radians(tilt)
            view = np.array([math.sin(t) * outward[0], math.sin(t) * outward[1], -math.cos(t)])
            eye = target - view * (float(height) / math.cos(t))
            for roll in range(0, 360, 45):
                T_cam = _camera_pose(eye, view, float(roll))
                T_tcp = T_cam @ np.linalg.inv(T_tcp_cam)
                pose = {
                    "position": {"x": float(T_tcp[0, 3]), "y": float(T_tcp[1, 3]), "z": float(T_tcp[2, 3])},
                    "rotation": _mat_to_quat(T_tcp[:3, :3]),
                }
                plan = ctx.tool("motion.plan_joint", pose=pose, arm_id=arm_id, orientation="lock")
                tried += 1
                if not (plan or {}).get("trajectory"):
                    continue
                if float(plan.get("position_error_m", 1.0)) > float(max_position_error_m):
                    continue
                if float(plan.get("rotation_error_rad", 0.0)) > float(max_rotation_error_rad):
                    continue
                ctx.tool("robot.execute_trajectory", trajectory=plan["trajectory"], arm_id=arm_id)
                print(
                    f"[look] camera {height:.2f} m over ({target[0]:.3f}, {target[1]:.3f}), tilt {tilt:.0f} deg, "
                    f"roll {roll} deg -- candidate {tried}"
                )
                return {"look_pose": pose, "camera_height_m": float(height), "tilt_deg": float(tilt)}
    raise ValueError(f"no look pose over ({target[0]:.3f}, {target[1]:.3f}) plans for arm {arm_id} ({tried} tried)")
