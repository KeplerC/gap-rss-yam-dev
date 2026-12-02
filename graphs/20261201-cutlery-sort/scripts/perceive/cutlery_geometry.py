"""Geometry the cutlery graph's perception nodes share. Not a node itself.

Loaded by path from the scripts next to it (``_shared()`` in each), because the
runtime imports a script as a flat module with no package to import from.

Two ways a pixel becomes a world point, and which one is used where matters:

- **Cast onto a plane** (:func:`cast_to_plane`): the pixel's ray through the
  calibrated camera, cut at a known height. Footprints of flat cutlery are taken
  this way. Chrome is the worst case a stereo matcher meets -- on the grab bar the
  measured crown wandered 36 mm along a straight tube -- and a fork lying on the
  mat is a few millimetres tall, so the plane is a better height for its pixels
  than anything the depth frame says about them.
- **Back-projected depth** (:func:`depth_points`): the same pinhole
  ``geometry.mask_to_world_points`` uses (OpenCV basis, +z forward, depth in
  metres along the optical axis), for the things depth is good at -- the mat
  around an object, the tray's rim and floor.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# ----------------------------------------------------------------- rotations


def quat_to_mat(w: float, x: float, y: float, z: float) -> np.ndarray:
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotation_matrix(rotation: dict[str, float]) -> np.ndarray:
    return quat_to_mat(float(rotation["w"]), float(rotation["x"]), float(rotation["y"]), float(rotation["z"]))


def pose_matrix(pose: Any) -> np.ndarray:
    """A 4x4 from whichever form a pose arrives in: dict, [x y z qw qx qy qz], or 4x4."""
    T = np.eye(4)
    if isinstance(pose, dict):
        p, r = pose["position"], pose["rotation"]
        T[:3, :3] = rotation_matrix(r)
        T[:3, 3] = [float(p["x"]), float(p["y"]), float(p["z"])]
        return T
    arr = np.asarray(pose, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr
    arr = arr.reshape(-1)
    T[:3, :3] = quat_to_mat(*arr[3:7])
    T[:3, 3] = arr[:3]
    return T


def mat_to_quat(m: np.ndarray) -> dict[str, float]:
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


def axis_angle(axis: np.ndarray, degrees: float) -> np.ndarray:
    """Rotation matrix about a unit ``axis`` (Rodrigues)."""
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    a = math.radians(degrees)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)


def heading_deg(vector: np.ndarray) -> float:
    return float(math.degrees(math.atan2(float(vector[1]), float(vector[0]))))


def wrap_deg(angle: float) -> float:
    return float((angle + 180.0) % 360.0 - 180.0)


def rotate2(vector: np.ndarray, degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    return np.array([c * vector[0] - s * vector[1], s * vector[0] + c * vector[1]])


def xy(value: dict[str, Any]) -> np.ndarray:
    return np.array([float(value["x"]), float(value["y"])], dtype=np.float64)


def as_xy(vector: Any) -> dict[str, float]:
    return {"x": float(vector[0]), "y": float(vector[1])}


# ------------------------------------------------------------------- cameras


def camera(cameras: Any, name: str) -> dict[str, Any] | None:
    frames = list(cameras.values()) if isinstance(cameras, dict) else list(cameras or [])
    for frame in frames:
        if str(frame.get("name", "")) == name:
            return frame
    return None


def intrinsics(frame: dict[str, Any]) -> np.ndarray:
    return np.asarray(frame["intrinsics"], dtype=np.float64).reshape(3, 3)


def mask2d(mask: Any, shape: tuple[int, int]) -> np.ndarray:
    grid = np.asarray(mask)
    if grid.ndim > 2:
        grid = grid.reshape(grid.shape[-2], grid.shape[-1])
    grid = grid > 0.5 if grid.dtype.kind == "f" else grid > 0
    if grid.shape != tuple(shape):
        raise ValueError(f"a {grid.shape} mask for a {tuple(shape)} image")
    return grid


def cast_to_plane(us: np.ndarray, vs: np.ndarray, K: np.ndarray, T: np.ndarray, z: float) -> np.ndarray:
    """World (x, y) where each pixel's ray meets the plane at height ``z``."""
    rays = np.stack(
        [(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us, dtype=np.float64)], axis=1
    ) @ T[:3, :3].T
    origin = T[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = (float(z) - origin[2]) / rays[:, 2]
    keep = np.isfinite(scale) & (scale > 0.0)
    return origin[:2] + scale[keep, None] * rays[keep, :2]


def footprint(mask: np.ndarray, frame: dict[str, Any], z: float, max_points: int = 40000) -> np.ndarray:
    vs, us = np.nonzero(mask)
    if us.size > max_points:
        pick = np.linspace(0, us.size - 1, max_points).astype(int)
        us, vs = us[pick], vs[pick]
    return cast_to_plane(us.astype(np.float64), vs.astype(np.float64), intrinsics(frame), pose_matrix(frame["pose"]), z)


def depth_points(frame: dict[str, Any], mask: np.ndarray, stride: int = 1) -> np.ndarray:
    """World points of ``mask``'s pixels that carry depth."""
    depth = frame.get("depth")
    if depth is None:
        return np.zeros((0, 3))
    d = np.asarray(depth, dtype=np.float64)
    if d.ndim > 2:
        d = d.reshape(d.shape[0], d.shape[1])
    if d.shape != mask.shape:
        return np.zeros((0, 3))
    sel = mask.copy()
    if stride > 1:
        thin = np.zeros_like(sel)
        thin[::stride, ::stride] = True
        sel &= thin
    sel &= np.isfinite(d) & (d > 0.015)
    vs, us = np.nonzero(sel)
    if us.size == 0:
        return np.zeros((0, 3))
    K = intrinsics(frame)
    Z = d[vs, us]
    cam = np.stack([(us - K[0, 2]) * Z / K[0, 0], (vs - K[1, 2]) * Z / K[1, 1], Z], axis=1)
    T = pose_matrix(frame["pose"])
    return cam @ T[:3, :3].T + T[:3, 3]


def dilate(mask: np.ndarray, pixels: int) -> np.ndarray:
    if pixels <= 0:
        return mask.copy()
    try:
        from scipy.ndimage import binary_dilation  # noqa: PLC0415

        return binary_dilation(mask, iterations=int(pixels))
    except ImportError:  # a square grows the same way, just blockier
        out = mask.copy()
        for _ in range(int(pixels)):
            grown = out.copy()
            grown[1:, :] |= out[:-1, :]
            grown[:-1, :] |= out[1:, :]
            grown[:, 1:] |= out[:, :-1]
            grown[:, :-1] |= out[:, 1:]
            out = grown
        return out


def iou(one: np.ndarray, other: np.ndarray, step: int = 4) -> float:
    a, b = one[::step, ::step], other[::step, ::step]
    union = int(np.count_nonzero(a | b))
    return float(np.count_nonzero(a & b)) / union if union else 0.0


def segment(ctx: Any, frame: dict[str, Any], queries: tuple[str, ...] | list[str], score_min: float,
            max_results: int = 8, stop_at_first: bool = False) -> list[tuple[float, np.ndarray, str]]:
    """Every mask SAM3 offers for any of ``queries`` above ``score_min``, best first."""
    rgb = frame["rgb"]
    shape = tuple(np.asarray(rgb).shape[:2])
    found: list[tuple[float, np.ndarray, str]] = []
    for query in queries:
        result = ctx.tool("sam3.segment_text", image=rgb, query=query, max_results=int(max_results))
        hits = 0
        for mask, score in zip(result.get("masks") or [], result.get("scores") or []):
            if float(score) < float(score_min):
                continue
            found.append((float(score), mask2d(mask, shape), str(query)))
            hits += 1
        if stop_at_first and hits:
            break
    found.sort(key=lambda item: -item[0])
    return found


# ---------------------------------------------------------- long thin things


def principal(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre, long axis and short axis of a 2-D point set."""
    centre = points.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((points - centre).T))
    major = vectors[:, 1] / np.linalg.norm(vectors[:, 1])
    return centre, major, np.array([-major[1], major[0]])


def profile(
    points: np.ndarray,
    from_head_fraction: float = 0.45,
    max_grip_width_m: float = 0.022,
    step_m: float = 0.004,
    slice_m: float = 0.008,
    min_points: int = 8,
) -> dict[str, Any] | None:
    """The shape of a fork or spoon footprint, and where on its handle to hold it.

    The axis is turned to point at the **head** -- tines or bowl -- which is the
    wider of the two end quarters. The grasp is the slice nearest
    ``from_head_fraction`` of the length back from the head tip whose width the
    jaws can take: about where cutlery balances (the neck, or the top of the
    handle), so it does not swing about the jaw line when it is lifted.
    """
    if len(points) < 30:
        return None
    centre, axis, normal = principal(points)
    s = (points - centre) @ axis
    t = (points - centre) @ normal
    lo, hi = (float(v) for v in np.percentile(s, [1.0, 99.0]))
    length = hi - lo
    if length <= 0.0:
        return None

    def band(select: np.ndarray) -> float:
        values = t[select]
        if values.size < min_points:
            return 0.0
        p2, p98 = np.percentile(values, [2.0, 98.0])
        return float(p98 - p2)

    quarter = 0.25 * length
    tail_width, head_width = band(s < lo + quarter), band(s > hi - quarter)
    if tail_width > head_width:
        axis, normal, s, t = -axis, -normal, -s, -t
        lo, hi = -hi, -lo
        tail_width, head_width = head_width, tail_width

    slices = []
    for at in np.arange(lo + 0.5 * slice_m, hi - 0.5 * slice_m + 1.0e-9, step_m):
        values = t[np.abs(s - at) <= 0.5 * slice_m]
        if values.size < min_points:
            continue
        p2, p98 = np.percentile(values, [2.0, 98.0])
        slices.append((float(at), float(p98 - p2), float(0.5 * (p2 + p98))))
    if not slices:
        return None
    want = hi - float(from_head_fraction) * length
    holdable = [row for row in slices if row[1] <= float(max_grip_width_m)]
    at, width, mid = min(holdable or slices, key=lambda row: abs(row[0] - want))
    grasp = centre + at * axis + mid * normal
    middle = centre + 0.5 * (lo + hi) * axis
    return {
        "center": middle,
        "axis": axis,
        "normal": normal,
        "grasp": grasp,
        "grip_width_m": float(width),
        "length_m": float(length),
        "head_width_m": float(head_width),
        "tail_width_m": float(tail_width),
        "max_width_m": float(max(row[1] for row in slices)),
        "grasp_from_head_m": float(hi - at),
        "holdable": bool(holdable),
    }
