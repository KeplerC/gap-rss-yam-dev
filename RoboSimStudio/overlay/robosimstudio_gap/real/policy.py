# SPDX-License-Identifier: Apache-2.0
"""The graph policy, bound to the real facade instead of the sim one."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Callable, Sequence

from robosimstudio.core.bus import SimBus
from robosimstudio_gap.graph_policy import PolicyGraph

from .facade import RealYamFacade

__all__ = ["PolicyGraphReal"]


def _observe_tools(connector: Any, callback: Callable[[str, dict[str, Any], Any], None]) -> None:
    """Call *callback* with every tool call's name, arguments and result.

    Every tool a node script reaches -- the connector's own, the skill
    bundles' RPC ones -- goes through the registry's ``invoke``; wrapping it
    on this connector's registry is what lets a page draw what the graph
    perceived and where it meant to go, without the graph knowing.
    """
    registry = connector.tool_registry
    original = registry.invoke

    def invoke(name: str, ctx: Any = None, **kwargs: Any) -> Any:
        result = original(name, ctx, **kwargs)
        try:
            callback(name, kwargs, result)
        except Exception:  # noqa: BLE001 -- a viewer must never fail a tool
            logging.getLogger(__name__).debug("tool observer failed on %s", name, exc_info=True)
        return result

    registry.invoke = invoke


class PolicyGraphReal(PolicyGraph):
    """:class:`~robosimstudio_gap.graph_policy.PolicyGraph` over a :class:`RealYamFacade`.

    Everything the sim policy does -- staging the graph, pinning the skill
    registries, running ``gap.execute`` on its own thread, tracing -- is kept.
    What changes is the connector it builds: the facade is the real one, the
    config says ``is_real``, and the privileged ``sim.*`` tools are never
    registered, because nothing on the bench could answer them.

    Args:
        env: The twin.
        facade_factory: Builds a facade for a bus. Called once per connector,
            which is once per :meth:`reset`, because the runtime's connector
            cannot be reused across episodes.
        camera_names: The task-rig cameras the physical rig actually has; the
            connector's default set.
        control_hz: The tick rate, reported to the runtime as ``control_freq``.
        **kwargs: The sim policy's own (``graph``, ``perception``, ``ik_backend``,
            ``motion``, ``settle_steps``, ``bus_timeout``, ``trace_dir``, ...).
    """

    def __init__(
        self,
        env: Any,
        *,
        facade_factory: Callable[[SimBus], RealYamFacade],
        camera_names: Sequence[str],
        control_hz: float,
        servo_options: dict[str, float] | None = None,
        on_tool: Callable[[str, dict[str, Any], Any], None] | None = None,
        **kwargs: Any,
    ) -> None:
        self._facade_factory = facade_factory
        self._camera_names = tuple(str(c) for c in camera_names)
        self._control_hz = float(control_hz)
        self._servo_options = dict(servo_options or {})
        self._on_tool = on_tool
        kwargs["privileged"] = False
        kwargs["suite_tools"] = False
        super().__init__(env, **kwargs)

    def _new_connector(self):
        from robosimstudio_gap.connector import (  # noqa: PLC0415
            SERVO_MODES,
            NewtonEnvConfig,
            build_ik_backend,
            make_connector,
        )

        from .servo import RealCartesianServo  # noqa: PLC0415

        facade = self._facade_factory(self.bus)
        # home_joints is what robot.go_home drives to; the facade's home is the
        # rig's, so the graph's homing and the run's homing are one posture.
        config = replace(
            NewtonEnvConfig.from_env(self.env),
            is_real=True,
            control_freq=self._control_hz,
            default_cameras=self._camera_names,
            home_joints=[float(v) for v in facade.home_targets()[0]],
        )
        # The same solver the sim connector would pick, wrapped in a servo
        # that ends a move when the real arm has settled rather than only
        # when it is inside the sim's arrival ball.
        ik = build_ik_backend(self.env, self.bus, self.ik_backend)
        servo = RealCartesianServo(self.env, facade, ik, **self._servo_options) if self.motion in SERVO_MODES else None
        connector = make_connector(
            self.env,
            bus=self.bus,
            config=config,
            facade=facade,
            privileged=False,
            task_tools=self.task_tools,
            suite_tools=False,
            ik_backend=self.ik_backend,
            ik=ik,
            servo=servo,
            motion=self.motion,
            capture_spans=self.tool_spans,
            skills=self.skills,
        )
        if self._on_tool is not None:
            _observe_tools(connector, self._on_tool)
        return connector

    @property
    def facade(self) -> RealYamFacade:
        return self.connector.facade

    def step_hold(self) -> None:
        """The driver loop's step: re-issue the holds and advance one control period."""
        self.facade.step_hold()

    @property
    def name(self) -> str:
        return f"graph-real:{self.source_graph}"
