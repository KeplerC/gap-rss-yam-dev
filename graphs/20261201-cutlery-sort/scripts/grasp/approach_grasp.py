"""Get the hand onto the piece with the jaws pointing where they were planned.

Copied from graphs/20261021-left-arm-bar-hold, where it picked the sponge on this bench
(studio15-17), plus that graph's own shortfall correction (``hold_bar._settle_on``) after
the descent: a flat fork leaves no slack for the 7-8 mm the real arm stops short.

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


def _settle_on(
    ctx: NodeContext,
    target: dict[str, Any],
    arm_id: int,
    tolerance_m: float,
    max_corrections: int,
    max_push_m: float,
) -> float:
    """Re-aim by the measured shortfall: ``hold_bar._settle_on`` from the bar-hold graph.

    The real arm settles off its command and stays there. Studio19 (2026-12-01): the fork
    descent was sent to z=0.775 and the encoders put the hand at 0.783, 7.6 mm high, 3 mm
    to the side; the pads closed over the fork. As in the bar hold, each correction
    moves the COMMAND by the measured shortfall (command += goal - measured), as a short
    wrist-locked straight line. One addition for a grasp at the mat: the command never
    goes more than ``max_push_m`` past the goal, so pads that are already on the mat
    (and so cannot close the shortfall) press at most that far, like the wipe's 8 mm press.
    """
    axes = ("x", "y", "z")
    goal = [float(target["position"][k]) for k in axes]
    command = list(goal)
    error = math.inf
    for attempt in range(int(max_corrections) + 1):
        here = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]["position"]
        shortfall = [goal[i] - float(here[k]) for i, k in enumerate(axes)]
        error = math.sqrt(sum(r * r for r in shortfall))
        if error <= float(tolerance_m) or attempt >= int(max_corrections):
            break
        step = [command[i] + shortfall[i] for i in range(3)]
        past = [step[i] - goal[i] for i in range(3)]
        reach = math.sqrt(sum(p * p for p in past))
        if reach > float(max_push_m):
            step = [goal[i] + past[i] * float(max_push_m) / reach for i in range(3)]
        if max(abs(step[i] - command[i]) for i in range(3)) < 5.0e-4:
            break
        command = step
        aim = {key: command[i] for i, key in enumerate(axes)}
        plan = ctx.tool("motion.plan_linear", end={"position": aim, "rotation": dict(target["rotation"])},
                        arm_id=arm_id, orientation="lock", tolerance=0.004, num_waypoints=4)
        if not (plan or {}).get("planned") or not (plan or {}).get("trajectory"):
            print(f"[approach] no straight correction plans ({(plan or {}).get('reason')}); staying put")
            break
        ctx.tool("robot.execute_trajectory", trajectory=plan["trajectory"], arm_id=arm_id)
        print(f"[approach] {error * 1000.0:.1f} mm off the grasp (hand {-shortfall[2] * 1000.0:+.1f} mm in z); "
              f"command moved by the shortfall, now {math.sqrt(sum(p * p for p in [command[i] - goal[i] for i in range(3)])) * 1000.0:.1f} mm past it")
    print(f"[approach] settled {error * 1000.0:.1f} mm from the grasp")
    return error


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
    settle_tolerance_m: float = 0.003,
    max_corrections: int = 2,
    max_push_m: float = 0.012,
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
                print(f"[approach] hovering {rise * 100:.0f} cm over the piece; higher did not land")
            break
        if transit is None or float(candidate.get("position_error_m", 1.0)) < float(transit.get("position_error_m", 1.0)):
            transit = candidate
    if float((transit or {}).get("position_error_m", 0.0)) > 0.02:
        print(
            f"[approach] the best hover reach reports {1000.0 * float(transit['position_error_m']):.0f} mm "
            "of error; the descent is planned from wherever the hand lands"
        )
    _execute(ctx, transit, arm_id, "the transit to the hover above the piece")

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
            raise ValueError(f"no straight descent onto the piece: {(descent or {}).get('reason')}")
    planned_error = float(descent.get("position_error_m", 0.0))
    if planned_error > float(max_plan_error_m):
        raise ValueError(
            f"the planned descent lands {planned_error * 1000.0:.1f} mm from the grasp point"
        )
    _execute(ctx, descent, arm_id, "the descent onto the piece")

    reached = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    error = _distance(reached["position"], position)
    print(f"[approach] planned {planned_error * 1000.0:.1f} mm, arrived {error * 1000.0:.1f} mm out")
    if error > float(settle_tolerance_m) and int(max_corrections) > 0:
        error = _settle_on(ctx, target, arm_id, settle_tolerance_m, max_corrections, max_push_m)
        reached = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    if error > float(max_reach_error_m):
        raise ValueError(f"the hand stopped {error * 1000.0:.0f} mm from the grasp pose")
    return {
        "reached_pose": reached,
        "grasp_rotation_used": dict(rotation),
        "reach_error_m": float(error),
    }
