"""Get the hand onto the sponge with the jaws pointing where they were planned.

Three moves, in the order the surface asks for: a joint-space transit to a
hover (a straight line from the home posture routinely refuses), a locked turn
in place to set the wrist roll, then a locked straight descent -- the servo
verbs leave the roll free, and which way the fingers close is the whole point
of the heading this stage was handed.

Both halves of ``robot.grasp_frame`` are planned and the cheaper one is kept;
one of them is routinely against a joint stop.
"""

import math
from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    reached_pose: dict[str, Any]
    grasp_rotation_used: dict[str, float]
    reach_error_m: float


def _distance(one: dict[str, float], other: dict[str, float]) -> float:
    return math.sqrt(sum((float(one[key]) - float(other[key])) ** 2 for key in ("x", "y", "z")))


def _execute(ctx: NodeContext, plan: dict[str, Any], arm_id: int, what: str) -> None:
    trajectory = (plan or {}).get("trajectory")
    if not trajectory:
        raise ValueError(f"no plan for {what}: {(plan or {}).get('reason', 'no reason given')}")
    ctx.tool("robot.execute_trajectory", trajectory=trajectory, arm_id=arm_id)


def _turn_in_place(
    ctx: NodeContext, rotations: list[dict[str, float]], arm_id: int
) -> dict[str, float]:
    """Set the wrist roll where the hand already is, on whichever half plans."""
    here = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    best: tuple[float, dict[str, float], dict[str, Any]] | None = None
    for rotation in rotations:
        pose = {"position": dict(here["position"]), "rotation": dict(rotation)}
        plan = ctx.tool("motion.plan_joint", pose=pose, arm_id=arm_id, orientation="lock")
        if not (plan or {}).get("trajectory"):
            continue
        cost = float(plan.get("position_error_m", 0.0)) + 0.05 * float(
            plan.get("rotation_error_rad", 0.0)
        )
        if best is None or cost < best[0]:
            best = (cost, dict(rotation), plan)
    if best is None:
        print("[approach] neither grasp half planned a turn in place; keeping the wrist as it is")
        return dict(here["rotation"])
    print(f"[approach] wrist set to the grasp heading at cost {best[0]:.4f}")
    ctx.tool("robot.execute_trajectory", trajectory=best[2]["trajectory"], arm_id=arm_id)
    return best[1]


def run(
    ctx: NodeContext,
    grasp_pose: dict[str, Any],
    grasp_rotation_flipped: dict[str, float],
    arm_id: int = 0,
    approach_dir: dict[str, float] | None = None,
    hover_m: float = 0.12,
    tolerance_m: float = 0.006,
    max_plan_error_m: float = 0.015,
    max_reach_error_m: float = 0.025,
) -> Output:
    position = {key: float(value) for key, value in grasp_pose["position"].items()}
    rotation = dict(grasp_pose["rotation"])
    # The hover stands back along the fingers, so the descent runs down them; a
    # leaning grasp's hover is then also nearer the arm. Straight down this is
    # the old hover straight above.
    back = {"x": 0.0, "y": 0.0, "z": 1.0}
    if approach_dir:
        norm = math.sqrt(sum(float(approach_dir[key]) ** 2 for key in ("x", "y", "z"))) or 1.0
        back = {key: -float(approach_dir[key]) / norm for key in ("x", "y", "z")}

    # The hover steps down until it lands: a sponge far out from the base put a
    # 12 cm hover past the wrist's reach (the plan landed 40 mm off on the bench)
    # and every descent from there refused.
    transit = None
    for rise in (float(hover_m), 0.08, 0.05):
        hover = {"position": {key: position[key] + rise * back[key] for key in position}, "rotation": dict(rotation)}
        candidate = ctx.tool("motion.plan_joint", pose=hover, arm_id=arm_id, orientation="axis")
        if (candidate or {}).get("trajectory") and float(candidate.get("position_error_m", 1.0)) <= 0.02:
            transit = candidate
            if rise < float(hover_m):
                print(f"[approach] hovering {rise * 100:.0f} cm over the sponge; higher did not land")
            break
        if transit is None or float(candidate.get("position_error_m", 1.0)) < float(transit.get("position_error_m", 1.0)):
            transit = candidate
    if float((transit or {}).get("position_error_m", 0.0)) > 0.02:
        print(
            f"[approach] the best hover reach reports {1000.0 * float(transit['position_error_m']):.0f} mm "
            "of error; the descent is planned from wherever the hand lands"
        )
    _execute(ctx, transit, arm_id, "the transit to the hover above the sponge")

    rotation = _turn_in_place(ctx, [rotation, dict(grasp_rotation_flipped)], arm_id)

    target = {"position": dict(position), "rotation": dict(rotation)}
    descent = ctx.tool(
        "motion.plan_linear",
        end=target,
        arm_id=arm_id,
        orientation="lock",
        tolerance=float(tolerance_m),
        num_waypoints=12,
    )
    if not (descent or {}).get("planned"):
        print(f"[approach] the locked descent refused ({(descent or {}).get('reason')}); wrist free")
        descent = ctx.tool(
            "motion.plan_linear",
            end=target,
            arm_id=arm_id,
            orientation="axis",
            tolerance=max(float(tolerance_m), 0.01),
            num_waypoints=12,
        )
    if not (descent or {}).get("planned"):
        # No straight line holds -- that refusal is about the line, not the
        # pose (the bench run's own reason: "the end pose is reachable on its
        # own"). A wrist-locked joint move reaches the same grasp pose.
        joint = ctx.tool("motion.plan_joint", pose=target, arm_id=arm_id, orientation="lock")
        if (
            (joint or {}).get("trajectory")
            and float(joint.get("position_error_m", 1.0)) <= float(max_plan_error_m)
            and float(joint.get("rotation_error_rad", 0.0)) <= 0.2
        ):
            print("[approach] no straight descent; reaching the grasp with a wrist-locked joint move")
            descent = joint
        else:
            raise ValueError(f"no straight descent onto the sponge: {(descent or {}).get('reason')}")
    planned_error = float(descent.get("position_error_m", 0.0))
    if planned_error > float(max_plan_error_m):
        raise ValueError(
            f"the planned descent lands {planned_error * 1000.0:.1f} mm from the grasp point"
        )
    _execute(ctx, descent, arm_id, "the descent onto the sponge")

    reached = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    error = _distance(reached["position"], position)
    print(f"[approach] planned {planned_error * 1000.0:.1f} mm, arrived {error * 1000.0:.1f} mm out")
    if error > float(max_reach_error_m):
        raise ValueError(f"the hand stopped {error * 1000.0:.0f} mm from the grasp pose")
    return {
        "reached_pose": reached,
        "grasp_rotation_used": dict(rotation),
        "reach_error_m": float(error),
    }
