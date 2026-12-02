"""Put the sponge back on the spot it was picked up from, and let go there.

The place pose was recorded while the sponge was still standing on it, so this
is the pick in reverse: carry height over the spot, locked turn back to the
grasp roll, straight descent, open, let physics settle before the hand leaves.

The descent used to be a straight line or nothing, and "no straight line from
here holds every intermediate point" aborted the graph with the sponge still in
the jaws. That refusal is about the line, not the pose -- an endpoint-pinned
``motion.plan_joint`` reaches the same place -- so the descent now walks a
cascade and, failing all of it, servos down with ``z_approach``. The hand comes
back empty either way.
"""

import math
from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    released: bool
    release_pose: dict[str, Any]


def _reaches(plan: Any, tolerance: float, needs_planned: bool) -> bool:
    plan = plan or {}
    if not isinstance(plan, dict) or not plan.get("trajectory"):
        return False
    if needs_planned and not plan.get("planned"):
        return False
    error = plan.get("position_error_m")
    return error is None or float(error) <= float(tolerance)


def _drift_deg(one: dict[str, float], other: dict[str, float]) -> float:
    """The turn between two orientations, either way round the half-turn."""
    dot = abs(sum(float(one.get(k, 0.0)) * float(other.get(k, 0.0)) for k in ("w", "x", "y", "z")))
    return math.degrees(2.0 * math.acos(max(0.0, min(1.0, dot))))


def _plan(
    ctx: NodeContext, end: dict[str, Any], arm_id: int, tolerance: float, waypoints: int
) -> dict[str, Any] | None:
    """The straight line if the arm will hold it, the joint reach if it will not.

    Four tries, each naming its own tool: the line that keeps the roll, the line
    that does not, then the endpoint-pinned reaches that do not pin the path at
    all -- which is the one "no straight line from here holds every intermediate
    point" is asking for.
    """
    tight = float(tolerance)
    gate = max(tight, 0.02)

    line_lock = ctx.tool(
        "motion.plan_linear",
        end=end,
        arm_id=arm_id,
        orientation="lock",
        tolerance=tight,
        num_waypoints=int(waypoints),
    )
    if _reaches(line_lock, gate, True):
        return line_lock

    line_free = ctx.tool(
        "motion.plan_linear",
        end=end,
        arm_id=arm_id,
        orientation="axis",
        tolerance=gate,
        num_waypoints=int(waypoints),
    )
    if _reaches(line_free, gate, True):
        return line_free

    joint_lock = ctx.tool("motion.plan_joint", pose=end, arm_id=arm_id, orientation="lock")
    if _reaches(joint_lock, gate, False):
        return joint_lock

    joint_free = ctx.tool("motion.plan_joint", pose=end, arm_id=arm_id, orientation="axis")
    if _reaches(joint_free, gate, False):
        return joint_free
    return None


def run(
    ctx: NodeContext,
    place_pose: dict[str, Any],
    place_rotation_flipped: dict[str, float] | None = None,
    arm_id: int = 0,
    hover_m: float = 0.15,
    release_settle_steps: int = 60,
    settle_steps: int = 30,
    retreat_m: float = 0.15,
) -> Output:
    carried = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    # Back down in the roll it was picked in -- the place pose recorded it --
    # not in the one it was carried in: a wipe tilted toward the robot ends with
    # the hand pitched, and a sponge set down pitched lands on its edge.
    rotation = dict(place_pose.get("rotation") or carried["rotation"])
    # The pick's jaw line in either half-turn sets the sponge down the same way,
    # so fly in the half nearer the hand. Choosing only after the flight let the
    # flight itself spin the wrist 150-175 deg onto the pick's own half on every
    # bench run of 2026-10-23, and then turned part of the way back over the spot.
    if place_rotation_flipped:
        near = min((dict(rotation), dict(place_rotation_flipped)), key=lambda q: _drift_deg(q, carried["rotation"]))
        if _drift_deg(near, rotation) > 1.0:
            print(f"[place] setting down in the pick's other half-turn: "
                  f"{_drift_deg(near, carried['rotation']):.0f} deg of wrist turn instead of "
                  f"{_drift_deg(rotation, carried['rotation']):.0f}")
        rotation = near
    target = {
        "position": {key: float(place_pose["position"][key]) for key in ("x", "y", "z")},
        "rotation": dict(rotation),
    }
    workspace = ctx.tool("robot.describe_workspace", arm_id=arm_id)
    spot_z = float(target["position"]["z"])
    carry_z = float(workspace.get("transport_z", 0.0) or 0.0)
    # `plan_joint` answers with an error rather than a refusal, so a hover it
    # cannot actually make comes back as a trajectory to somewhere else; take
    # the highest one it can hold, not the first one it will plan.
    flown = False
    for height in (max(carry_z, spot_z + float(hover_m)), spot_z + 0.15, spot_z + 0.10):
        hover = {
            "position": {
                "x": float(target["position"]["x"]),
                "y": float(target["position"]["y"]),
                "z": float(height),
            },
            "rotation": dict(rotation),
        }
        transit = ctx.tool("motion.plan_joint", pose=hover, arm_id=arm_id, orientation="axis")
        if not _reaches(transit, 0.02, False):
            continue
        ctx.tool("robot.execute_trajectory", trajectory=transit["trajectory"], arm_id=arm_id)
        flown = True
        break
    if not flown:
        raise ValueError("no carry pose over the sponge's spot this arm can hold")

    here = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    turn = ctx.tool(
        "motion.plan_joint",
        pose={"position": dict(here["position"]), "rotation": dict(rotation)},
        arm_id=arm_id,
        orientation="lock",
    )
    if (turn or {}).get("trajectory") and float(turn.get("position_error_m", 1.0)) <= 0.02:
        ctx.tool("robot.execute_trajectory", trajectory=turn["trajectory"], arm_id=arm_id)

    descent = _plan(ctx, target, arm_id, 0.01, 12)
    if descent is not None:
        ctx.tool("robot.execute_trajectory", trajectory=descent["trajectory"], arm_id=arm_id)
    else:
        print("[place] no planned descent onto the sponge's spot; servoing down instead")
        ctx.tool("robot.go_to_pose", pose=target, arm_id=arm_id, z_approach=float(hover_m))

    released = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    ctx.tool("robot.open_gripper", settle_steps=int(release_settle_steps), arm_id=arm_id)
    ctx.tool("robot.wait_steps", steps=int(settle_steps))
    print(
        f"[place] released at ({float(released['position']['x']):.3f}, "
        f"{float(released['position']['y']):.3f}, {float(released['position']['z']):.3f})"
    )

    up = {"position": dict(released["position"]), "rotation": dict(released["rotation"])}
    up["position"]["z"] = float(up["position"]["z"]) + float(retreat_m)
    retreat = _plan(ctx, up, arm_id, 0.02, 8)
    if retreat is not None:
        ctx.tool("robot.execute_trajectory", trajectory=retreat["trajectory"], arm_id=arm_id)
    else:
        print("[place] no retreat off the spot planned; homing from here")
    return {"released": True, "release_pose": released}
