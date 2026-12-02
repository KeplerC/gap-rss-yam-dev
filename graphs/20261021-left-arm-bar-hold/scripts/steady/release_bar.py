"""Let go of the bar with the support hand and take it home.

Open first, then leave the tube on a straight line before the joint-space move
home -- back out along the approach for a side grasp, straight up for a top one
-- since a home move from a hand still around the tube is free to sweep the pads
along it. When the hold was skipped the hand is already home and this is a
no-op move.
"""

from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    released: bool


def _reaches(plan: Any, tolerance: float) -> bool:
    plan = plan or {}
    if not isinstance(plan, dict) or not plan.get("trajectory") or not plan.get("planned"):
        return False
    error = plan.get("position_error_m")
    return error is None or float(error) <= float(tolerance)


def run(
    ctx: NodeContext,
    holding: bool = True,
    arm_id: int = 1,
    lift_m: float = 0.08,
    approach_dir: dict[str, float] | None = None,
) -> Output:
    if holding:
        ctx.tool("robot.open_gripper", settle_steps=40, arm_id=arm_id)
        here = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
        up = {"position": dict(here["position"]), "rotation": dict(here["rotation"])}
        away = (0.0, 0.0, 1.0)
        if approach_dir and any(abs(float(approach_dir.get(k, 0.0))) > 1e-6 for k in "xyz") and abs(float(approach_dir.get("z", 0.0))) < 0.99:
            away = tuple(-float(approach_dir[k]) for k in "xyz")  # back out of a side grasp
        for key, component in zip("xyz", away):
            up["position"][key] = float(up["position"][key]) + float(lift_m) * component
        lifted = False
        for orientation, tolerance in (("lock", 0.01), ("axis", 0.02)):
            plan = ctx.tool(
                "motion.plan_linear",
                end=up,
                arm_id=arm_id,
                orientation=orientation,
                tolerance=tolerance,
                num_waypoints=8,
            )
            if _reaches(plan, 0.02):
                ctx.tool("robot.execute_trajectory", trajectory=plan["trajectory"], arm_id=arm_id)
                lifted = True
                break
        if not lifted:
            print("[release_bar] no straight lift off the tube planned; homing from the hold")
    ctx.tool("robot.go_home", arm_id=arm_id)
    return {"released": True}
