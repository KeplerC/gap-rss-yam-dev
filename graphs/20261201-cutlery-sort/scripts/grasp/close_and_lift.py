"""Close on the piece at its measured width, then lift it clear of the surface.

Copied unchanged from graphs/20261021-left-arm-bar-hold (the sponge pick). For rigid
cutlery the squeeze runs the jaws past the handle; i2rt's crank force limiter (50 N, on
in get_yam_robot) is what bounds the grip, not the commanded width. One addition: when no
straight lift plans (far out over the mat), a short straight lift then a posture move.

A sponge is light, so the close is the ramped ``robot.set_grip`` rather than the
step input ``robot.close_gripper`` -- a step close throws a light part out of
the jaws while they are shutting, and no amount of approach tuning touches that
failure. The squeeze is deliberately generous because foam gives: what holds it
is interference, not pad force.

The jaw fraction here is a note, not the verdict. ``set_grip`` drives to a
width, so an empty hand settles at that width too; the honest check is the
vision one the next subgraph runs.

Cutlery: the graph passes ``min_fraction=-1``. A held fork read 0.001-0.002 open on
the bench (studio20, 2026-12-01) -- the force limiter stops the jaws on its 1-2 mm
edge and the pads give -- exactly what an empty hand reads, so only the vision
check (is the piece still lying on its pick spot?) decides.
"""

from typing import Any, TypedDict

from gap import NodeContext


def _straight_up(ctx: NodeContext, up: dict[str, Any], arm_id: int) -> dict[str, Any] | None:
    plan = ctx.tool(
        "motion.plan_linear", end=up, arm_id=arm_id, orientation="lock", tolerance=0.01, num_waypoints=8
    )
    if not (plan or {}).get("planned"):
        plan = ctx.tool(
            "motion.plan_linear", end=up, arm_id=arm_id, orientation="axis", tolerance=0.02, num_waypoints=8
        )
    return plan if (plan or {}).get("planned") else None


class Output(TypedDict):
    grip_fraction: float
    carry_rotation: dict[str, float]
    lift_m: float


def run(
    ctx: NodeContext,
    grip_width: float,
    arm_id: int = 0,
    squeeze_m: float = 0.010,
    ramp_steps: int = 60,
    settle_steps: int = 60,
    lift_m: float = 0.12,
    min_fraction: float = 0.02,
    first_lift_m: float = 0.03,
) -> Output:
    grip = ctx.tool(
        "robot.set_grip",
        object_width_m=float(grip_width),
        squeeze_m=float(squeeze_m),
        ramp_steps=int(ramp_steps),
        settle_steps=int(settle_steps),
        arm_id=arm_id,
    )
    fraction = float(ctx.tool("robot.get_gripper", arm_id=arm_id)["position"])
    print(
        f"[close] asked {1000.0 * float(grip.get('requested_width_m', 0.0)):.0f} mm, drove to "
        f"{1000.0 * float(grip.get('command_width_m', 0.0)):.0f} mm "
        f"(clamped={grip.get('clamped')}), jaws read {fraction:.3f}"
    )
    if fraction <= float(min_fraction):
        raise ValueError("the jaws ran to their own stop: nothing is between the pads")

    here = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    up: dict[str, Any] = {"position": dict(here["position"]), "rotation": dict(here["rotation"])}
    up["position"]["z"] = float(up["position"]["z"]) + float(lift_m)
    plan = _straight_up(ctx, up, arm_id)
    if plan is None:
        # Added for the cutlery graph: far out over the mat (a fork 0.44 m from the
        # right base, twin run 2026-12-01) no straight 10 cm climb holds, though
        # the pose above is reachable. A short straight lift takes the piece off
        # the mat, then a posture move (endpoints pinned, path free) does the rest.
        first = {"position": dict(here["position"]), "rotation": dict(here["rotation"])}
        first["position"]["z"] = float(first["position"]["z"]) + min(float(lift_m), float(first_lift_m))
        short = _straight_up(ctx, first, arm_id)
        if short is not None:
            ctx.tool("robot.execute_trajectory", trajectory=short["trajectory"], arm_id=arm_id)
        joint = ctx.tool("motion.plan_joint", pose=up, arm_id=arm_id, orientation="lock")
        if not (joint or {}).get("trajectory") or float(joint.get("position_error_m", 1.0)) > 0.02:
            joint = ctx.tool("motion.plan_joint", pose=up, arm_id=arm_id, orientation="axis")
        if not (joint or {}).get("trajectory") or float(joint.get("position_error_m", 1.0)) > 0.02:
            raise ValueError("no lift off the surface: neither a straight climb nor a posture move above it plans")
        print(f"[close] no straight {lift_m * 100:.0f} cm lift; "
              f"{'a ' + str(round(first_lift_m * 100)) + ' cm straight lift, then ' if short else ''}a posture move")
        plan = joint
    ctx.tool("robot.execute_trajectory", trajectory=plan["trajectory"], arm_id=arm_id)

    after = float(ctx.tool("robot.get_gripper", arm_id=arm_id)["position"])
    lifted = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    print(f"[close] lifted to z={float(lifted['position']['z']):.3f} with jaws at {after:.3f}")
    return {
        "grip_fraction": after,
        "carry_rotation": dict(lifted["rotation"]),
        "lift_m": float(lift_m),
    }
