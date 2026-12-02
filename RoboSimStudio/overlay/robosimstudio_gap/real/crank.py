# SPDX-License-Identifier: Apache-2.0
"""The jaw gap of an i2rt crank gripper as a function of the driver's open fraction.

The driver reports and accepts the gripper as a fraction linear in *motor angle*
between its two limits (0 at the closed limit, 1 at the open one). On a linear
hand that is linear in jaw gap too; on a crank it is not. i2rt states the crank's
law with its force limiter (``i2rt.robots.utils.zero_linkage_crank_gripper_force_torque_map``,
constants in ``robots/config/crank_4310.yml``)::

    crank_angle = -motor + motor_reading_offset
    gap         = r * (cos(close_angle) - cos(crank_angle))
    r           = stroke / (cos(close_angle) - cos(open_angle))   # gap = stroke at open_angle

so a fraction of 0.5 is nowhere near half the stroke. :class:`CrankJaw` evaluates
that law between one arm's measured motor limits and inverts it numerically (it is
monotone over the crank's travel, 0..pi).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["CrankJaw"]


@dataclass(frozen=True)
class CrankJaw:
    """One arm's crank hand.

    Args:
        limits: ``[closed, open]`` motor angles [rad] -- the driver's own
            ``gripper_limits`` for this arm, so fraction 0/1 mean the same here
            as on the wire.
        stroke_m: Gap at ``open_angle`` [m]; i2rt states 0.071.
        close_angle: Crank angle at which the gap is zero [rad]; i2rt: 8 deg.
        open_angle: Crank angle at which the gap is ``stroke_m`` [rad]; i2rt: 170 deg.
        motor_reading_offset: ``crank_angle = -motor + offset``; i2rt: 0.174.
    """

    limits: tuple[float, float]
    stroke_m: float = 0.071
    close_angle: float = 0.13962634
    open_angle: float = 2.96705973
    motor_reading_offset: float = 0.174

    def _crank(self, fraction: np.ndarray) -> np.ndarray:
        closed, opened = self.limits
        motor = closed + np.clip(fraction, 0.0, 1.0) * (opened - closed)
        return np.clip(-motor + self.motor_reading_offset, 0.0, np.pi)

    def width_for_fraction(self, fraction: float) -> float:
        """Jaw gap [m] at a driver open fraction."""
        radius = self.stroke_m / (np.cos(self.close_angle) - np.cos(self.open_angle))
        theta = self._crank(np.asarray(float(fraction)))
        return float(max(0.0, radius * (np.cos(self.close_angle) - np.cos(theta))))

    def fraction_for_width(self, width_m: float) -> float:
        """The driver open fraction that leaves the jaws ``width_m`` apart (clamped to the travel)."""
        grid = np.linspace(0.0, 1.0, 401)
        widths = np.array([self.width_for_fraction(f) for f in grid])
        # np.interp wants increasing x; the law is monotone, the clip at 0 only flattens the closed end.
        widths = np.maximum.accumulate(widths)
        return float(np.clip(np.interp(float(width_m), widths, grid), 0.0, 1.0))

    @property
    def open_width_m(self) -> float:
        return self.width_for_fraction(1.0)
