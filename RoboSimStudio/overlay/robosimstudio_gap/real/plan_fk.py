# SPDX-License-Identifier: Apache-2.0
"""Forward kinematics of *planned* joint waypoints, for drawing, off the twin.

The studio page wants to show where a plan will take the arm before it moves:
the tool-centre path and the arm's end posture. Evaluating that on the twin
itself would mean writing its ``joint_q`` from the page while the owner thread
syncs it from the encoders, so this keeps its own MuJoCo copy of the
embodiment's MJCF and aligns it to the twin's world once, per arm, by the
arm's base body (the MJCF's frame and the twin's differ only by where the
embodiment and the cell put the asset root).
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["PlanFK"]


def _pose(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = position
    return T


def _quat_xyzw_to_mat(q: Any) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class PlanFK:
    """``chain(arm, q)`` -> the arm's body origins and its TCP, in the twin's world.

    Raises at construction when the embodiment has no MJCF asset or MuJoCo is
    missing; the page then simply draws no plan previews.
    """

    def __init__(self, env: Any) -> None:
        import mujoco  # noqa: PLC0415

        from robosimstudio.arms import arm_order  # noqa: PLC0415
        from robosimstudio.paths import resolve_asset  # noqa: PLC0415

        spec = getattr(env.scene.embodiment, "spec", None) or env.scene.embodiment.embodiment
        if spec is None or spec.asset is None or not str(spec.asset.path).endswith(".xml"):
            raise ValueError("the embodiment has no MJCF asset")
        self._mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(resolve_asset(spec.asset)))
        self.data = mujoco.MjData(self.model)
        self.arms = list(arm_order(env))
        labels = [str(label) for label in env.model.body_label]
        body_q = np.asarray(env.state.body_q.numpy(), dtype=np.float64)
        self._qadr: dict[str, list[int]] = {}
        self._bodies: dict[str, list[int]] = {}
        self._ee: dict[str, tuple[int, np.ndarray]] = {}
        self._align: dict[str, np.ndarray] = {}
        mujoco.mj_forward(self.model, self.data)

        def twin_index(name: str) -> int:
            hits = [i for i, label in enumerate(labels) if label == name or label.endswith("/" + name)]
            if len(hits) != 1:
                raise ValueError(f"expected one twin body named {name!r}, found {len(hits)}")
            return hits[0]

        for name in self.arms:
            arm = next(a for a in spec.arms if a.name == name)
            self._qadr[name] = [int(self.model.joint(j).qposadr[0]) for j in arm.joint_names]
            handle = env.handles.arms[name]
            hand = env.scene.embodiment.hands.get(name)
            # By NAME: the arm's base body and its hand's tcp body, as both the
            # MJCF and the twin call them (the handle's indices are the twin's,
            # not the label list's).
            base_name = f"{name}_base"
            ee_name = (hand.tcp_body if hand is not None and hand.tcp_body else f"{{arm}}_gripper").format(arm=name)
            chain = []
            for b in range(self.model.nbody):
                body_name = self.model.body(b).name
                if body_name.startswith(f"{name}_") and "tip" not in body_name:
                    chain.append(b)
            self._bodies[name] = chain
            self._ee[name] = (int(self.model.body(ee_name).id), np.asarray(handle.ee_offset, dtype=np.float64))
            twin_base = body_q[twin_index(base_name)]
            T_world_base = _pose(twin_base[:3], _quat_xyzw_to_mat(twin_base[3:7]))
            mj_base = int(self.model.body(base_name).id)
            T_mj_base = _pose(self.data.xpos[mj_base], self.data.xmat[mj_base].reshape(3, 3))
            self._align[name] = T_world_base @ np.linalg.inv(T_mj_base)

    def chain(self, arm: str, q: Any) -> tuple[np.ndarray, np.ndarray]:
        """``(body_origins [N,3], tcp [3])`` for six joint angles of ``arm``, in the twin's world."""
        q = np.asarray(q, dtype=np.float64).reshape(-1)[: len(self._qadr[arm])]
        self.data.qpos[self._qadr[arm]] = q
        self._mj.mj_kinematics(self.model, self.data)
        T = self._align[arm]
        pts = np.array([self.data.xpos[b] for b in self._bodies[arm]])
        ee, offset = self._ee[arm]
        tcp = self.data.xpos[ee] + self.data.xmat[ee].reshape(3, 3) @ offset
        pts = (T[:3, :3] @ pts.T).T + T[:3, 3]
        tcp = T[:3, :3] @ tcp + T[:3, 3]
        return np.vstack([pts, tcp[None]]), tcp

    def tcp_path(self, arm: str, waypoints: Any, max_points: int = 120) -> np.ndarray:
        rows = np.asarray(waypoints, dtype=np.float64)
        if rows.ndim != 2 or len(rows) == 0:
            return np.zeros((0, 3))
        step = max(1, len(rows) // max_points)
        picked = list(range(0, len(rows), step))
        if picked[-1] != len(rows) - 1:
            picked.append(len(rows) - 1)
        return np.array([self.chain(arm, rows[i])[1] for i in picked])
