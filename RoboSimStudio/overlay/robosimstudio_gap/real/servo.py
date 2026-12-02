# SPDX-License-Identifier: Apache-2.0
"""The Cartesian servo, ending a move when the real arm has settled.

:class:`~robosimstudio.solvers.motion.servo.CartesianServo` declares a move
arrived when the measured tool centre is inside a 4 mm ball, and otherwise
runs to its step budget. A sim arm on stiff servos gets inside the ball in a
few ticks. A real arm under gravity, on a driver with modest gains, settles
a few millimetres short of every goal and then never moves again -- and the
servo spends its whole budget (six or seven seconds a leg) watching it not
move. Measured on the bench: the grasp approach took 5 s in sim and 27 to
69 s real, almost all of it waiting.

This subclass turns the servo's own stall detector into the arrival test:
when the remaining distance has stopped improving for a settle window, the
arm is where it is going to be. Within ``arrival_tolerance_m`` that counts as
reached; beyond it the move reports ``settled``, which the graph reads as
not reached, exactly as a timeout would -- only sooner. A caller that asks
for stall detection itself (``robot.move_cartesian_until_contact``) gets the
base behaviour untouched, because for that tool a stall means contact.
"""

from __future__ import annotations

from typing import Any

from robosimstudio.solvers.motion.servo import CartesianServo

__all__ = ["RealCartesianServo"]


class RealCartesianServo(CartesianServo):
    """A :class:`CartesianServo` whose moves end when the arm settles.

    Args:
        env: The twin.
        facade: The real facade; its tick rate sizes the settle window.
        ik: The IK backend, as :func:`~robosimstudio_gap.connector.build_ik_backend` chooses it.
        settle_window_s: How long the remaining distance may stop improving
            before the arm counts as settled.
        settle_epsilon_m: What "improving" means, per tick.
        arrival_tolerance_m: How close a settled arm must be to count as
            having reached the goal.
    """

    def __init__(
        self,
        env: Any,
        facade: Any,
        ik: Any,
        *,
        settle_window_s: float = 0.25,
        settle_epsilon_m: float = 0.0005,
        arrival_tolerance_m: float = 0.015,
    ) -> None:
        super().__init__(env, facade, ik)
        self.settle_ticks = max(3, int(round(float(settle_window_s) * float(facade.control_hz))))
        self.settle_epsilon_m = float(settle_epsilon_m)
        self.arrival_tolerance_m = float(arrival_tolerance_m)

    def move(
        self,
        pose: dict,
        *,
        arm_id: int = 0,
        max_steps: int = 0,
        speed_scale: float = 1.0,
        pos_tolerance: float | None = None,
        stop_on_stall: bool = False,
        stall_steps: int = 12,
        stall_epsilon: float = 0.0002,
    ) -> dict[str, float | str]:
        if stop_on_stall:
            return super().move(
                pose,
                arm_id=arm_id,
                max_steps=max_steps,
                speed_scale=speed_scale,
                pos_tolerance=pos_tolerance,
                stop_on_stall=True,
                stall_steps=stall_steps,
                stall_epsilon=stall_epsilon,
            )
        result = dict(
            super().move(
                pose,
                arm_id=arm_id,
                max_steps=max_steps,
                speed_scale=speed_scale,
                pos_tolerance=pos_tolerance,
                stop_on_stall=True,
                stall_steps=self.settle_ticks,
                stall_epsilon=self.settle_epsilon_m,
            )
        )
        if result.get("outcome") == "contact":
            remaining = float(result.get("remaining_distance", float("inf")))
            result["outcome"] = "reached" if remaining <= self.arrival_tolerance_m else "settled"
        return result
