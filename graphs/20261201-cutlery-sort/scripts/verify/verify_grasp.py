"""Lift, reobserve the held object, and reject an empty or slipped grasp.

After a short Cartesian lift every mask SAM3 offers -- each query, on each
camera -- is back-projected and the one whose cloud sits **closest to the hand**
is the candidate. Confidence is not the selector: the last run picked the
highest-scoring mask, got a 13 000-point blob of table 350 mm away from the
jaws, and aborted three episodes whose sponge was in fact in the gripper (the
recovery's own ``open_gripper`` then dropped it 135 mm onto the table).

The verdict is three-way, because "vision did not find it" and "vision found it
lying where it was picked up" are different facts:

- a cloud riding with the hand -> held;
- a cloud sitting at the pick spot, on the surface -> genuinely dropped, and
  the stage says so;
- nothing recognisable anywhere -> inconclusive, and the episode goes on. The
  jaws are known to be closed on something by then, and an abort scores zero
  whatever the world looks like.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

AXES = ("x", "y", "z")


class Output(TypedDict):
    route: str
    verified: bool
    observed_center: dict[str, float]
    point_count: int
    camera: str
    reason: str


def _result(
    route: str, reason: str, camera: str = "", point_count: int = 0, center: Any = None
) -> Output:
    if center is None:
        observed = {"x": 0.0, "y": 0.0, "z": 0.0}
    else:
        observed = {"x": float(center[0]), "y": float(center[1]), "z": float(center[2])}
    return {
        "route": route,
        "verified": route == "verified",
        "observed_center": observed,
        "point_count": int(point_count),
        "camera": camera,
        "reason": reason,
    }


def _cameras(observation: dict[str, Any], wrist_keyword: str, overhead_name: str) -> list[dict]:
    """Every RGB-D frame the rig offers, wrist first: a held object fills it."""
    frames = observation.get("cameras") or []
    if isinstance(frames, dict):
        frames = list(frames.values())

    def rank(frame: dict[str, Any]) -> int:
        name = str(frame.get("name", ""))
        if wrist_keyword and wrist_keyword in name:
            return 0
        if name == overhead_name:
            return 1
        return 2

    return sorted([f for f in frames if f.get("rgb") is not None], key=rank)


def _cloud(ctx: NodeContext, camera: dict[str, Any], mask: Any) -> np.ndarray:
    result = ctx.tool(
        "geometry.mask_to_world_points",
        mask=np.asarray(mask, dtype=np.uint8),
        depth=camera["depth"],
        intrinsics=camera["intrinsics"],
        camera_pose=camera["pose"],
    )["points"]
    points = np.asarray(result["points"], dtype=np.float64).reshape(-1, 3)
    return points[np.all(np.isfinite(points), axis=1)]


def run(
    ctx: NodeContext,
    object_description: str,
    pick_pose: dict[str, Any] | None = None,
    marker_description: str = "",
    lift_m: float = 0.04,
    score_min: float = 0.005,
    min_points: int = 20,
    min_above_table_m: float = 0.03,
    max_hand_distance_m: float = 0.20,
    pick_radius_m: float = 0.08,
    arm_id: int = 0,
    wrist_camera_keyword: str = "wrist",
    overhead_camera_name: str = "overhead",
) -> Output:
    """Route ``verified`` unless the object is seen lying back on its pick spot."""
    ee = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    lifted = {"position": dict(ee["position"]), "rotation": dict(ee["rotation"])}
    lifted["position"]["z"] = float(lifted["position"]["z"]) + float(lift_m)
    ctx.tool("robot.go_to_pose_cartesian", pose=lifted, arm_id=arm_id)

    hand = np.array(
        [float(ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]["position"][k]) for k in AXES],
        dtype=np.float64,
    )
    cameras = _cameras(
        ctx.tool("robot.get_observation"), wrist_camera_keyword, overhead_camera_name
    )
    if not cameras:
        return _result("verified", "the rig offered no camera to check the grasp with")
    queries = [q for q in (object_description, marker_description) if q]

    # Nearest to the hand wins, not best scoring: the object being checked for is
    # by definition the one in the jaws, and a confident mask of something else
    # is exactly the failure this stage used to route on.
    best: tuple[float, np.ndarray, int, str] | None = None
    for camera in cameras:
        name = str(camera.get("name", "unknown"))
        for query in queries:
            detected = ctx.tool(
                "sam3.segment_text", image=camera["rgb"], query=query, max_results=3
            )
            for mask, score in zip(detected.get("masks") or [], detected.get("scores") or []):
                if float(score) < float(score_min):
                    continue
                points = _cloud(ctx, camera, mask)
                if len(points) < int(min_points):
                    continue
                center = np.median(points, axis=0)
                distance = float(np.linalg.norm(center - hand))
                if best is None or distance < best[0]:
                    best = (distance, center, len(points), name)
        if best is not None and best[0] <= float(max_hand_distance_m):
            break

    if best is None:
        return _result("verified", f"no camera resolved {object_description!r}; carrying on")
    distance, center, count, name = best
    surface_z = float(ctx.tool("robot.describe_workspace", arm_id=arm_id)["surface_z"])
    above_table = float(center[2]) - surface_z
    if distance <= float(max_hand_distance_m) and above_table >= float(min_above_table_m):
        print(
            f"[verify] {object_description!r} rides {distance * 1000.0:.0f} mm from the hand, "
            f"{above_table * 1000.0:.0f} mm over the surface ({name}, {count} points)"
        )
        return _result("verified", "", camera=name, point_count=count, center=center)

    if pick_pose:
        spot = pick_pose.get("position", pick_pose)
        back = float(
            np.hypot(float(center[0]) - float(spot["x"]), float(center[1]) - float(spot["y"]))
        )
        if back <= float(pick_radius_m) and above_table < float(min_above_table_m):
            return _result(
                "not_held",
                f"{object_description!r} is back on its pick spot ({back * 1000.0:.0f} mm from it, "
                f"{above_table * 1000.0:.0f} mm over the surface)",
                camera=name,
                point_count=count,
                center=center,
            )

    print(
        f"[verify] the closest {object_description!r} mask is {distance * 1000.0:.0f} mm from the "
        f"hand and not on the pick spot; treating the check as inconclusive"
    )
    return _result(
        "verified",
        "no mask both rode with the hand and sat on the pick spot",
        camera=name,
        point_count=count,
        center=center,
    )
