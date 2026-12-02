"""Close on the sponge at its measured width, then lift it clear of the surface.

A sponge is light, so the close is the ramped ``robot.set_grip`` rather than the
step input ``robot.close_gripper`` -- a step close throws a light part out of
the jaws while they are shutting, and no amount of approach tuning touches that
failure. The squeeze is deliberately generous because foam gives: what holds it
is interference, not pad force.

The jaw fraction here is a note, not the verdict. ``set_grip`` drives to a
width, so an empty hand settles at that width too; the honest check is the
vision one the next subgraph runs.
"""

from typing import Any, TypedDict

from gap import NodeContext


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
    plan = ctx.tool(
        "motion.plan_linear", end=up, arm_id=arm_id, orientation="lock", tolerance=0.01, num_waypoints=8
    )
    if not (plan or {}).get("planned"):
        plan = ctx.tool(
            "motion.plan_linear",
            end=up,
            arm_id=arm_id,
            orientation="axis",
            tolerance=0.02,
            num_waypoints=8,
        )
    if not (plan or {}).get("planned"):
        raise ValueError(f"no lift off the surface: {(plan or {}).get('reason')}")
    ctx.tool("robot.execute_trajectory", trajectory=plan["trajectory"], arm_id=arm_id)

    after = float(ctx.tool("robot.get_gripper", arm_id=arm_id)["position"])
    lifted = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    print(f"[close] lifted to z={float(lifted['position']['z']):.3f} with jaws at {after:.3f}")
    return {
        "grip_fraction": after,
        "carry_rotation": dict(lifted["rotation"]),
        "lift_m": float(lift_m),
    }
