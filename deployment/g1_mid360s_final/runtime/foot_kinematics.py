"""Small URDF forward-kinematics helper for the two G1 ankle links.

Only the standard library and PyTorch are required. The deployment bundle
ships the same simplified G1 URDF that was used to train the policy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import torch


@dataclass(frozen=True)
class _Joint:
    name: str
    joint_type: str
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    axis: tuple[float, float, float]


def _vec(text: str | None, default: tuple[float, ...]) -> tuple[float, ...]:
    if not text:
        return default
    return tuple(float(part) for part in text.split())


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> torch.Tensor:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return torch.tensor(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=torch.float64,
    )


def _axis_angle(axis: tuple[float, float, float], angle: float) -> torch.Tensor:
    x, y, z = axis
    norm = math.sqrt(x * x + y * y + z * z)
    if norm < 1.0e-12:
        return torch.eye(3, dtype=torch.float64)
    x, y, z = x / norm, y / norm, z / norm
    c, s = math.cos(angle), math.sin(angle)
    one_c = 1.0 - c
    return torch.tensor(
        [
            [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
            [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
            [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
        ],
        dtype=torch.float64,
    )


def _homogeneous(rotation: torch.Tensor, translation: torch.Tensor | tuple[float, ...]) -> torch.Tensor:
    result = torch.eye(4, dtype=torch.float64)
    result[:3, :3] = rotation
    result[:3, 3] = torch.as_tensor(translation, dtype=torch.float64)
    return result


class G1FootKinematics:
    """Compute left/right ankle-roll-link positions in pelvis coordinates."""

    ROOT_LINK = "pelvis"
    FOOT_LINKS = ("left_ankle_roll_link", "right_ankle_roll_link")

    def __init__(self, urdf_path: str | Path):
        root = ElementTree.parse(urdf_path).getroot()
        self._edges: dict[str, list[tuple[str, _Joint]]] = {}
        self._parent_edges: dict[str, tuple[str, _Joint]] = {}
        for joint in root.findall("joint"):
            if joint.attrib.get("type") == "floating":
                continue
            parent = joint.find("parent").attrib["link"]
            child = joint.find("child").attrib["link"]
            origin = joint.find("origin")
            axis = joint.find("axis")
            origin_xyz = _vec(origin.attrib.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0))
            origin_rpy = _vec(origin.attrib.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0))
            axis_xyz = _vec(axis.attrib.get("xyz") if axis is not None else None, (1.0, 0.0, 0.0))
            record = _Joint(
                name=joint.attrib["name"],
                joint_type=joint.attrib["type"],
                origin_xyz=(float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])),
                origin_rpy=(float(origin_rpy[0]), float(origin_rpy[1]), float(origin_rpy[2])),
                axis=(float(axis_xyz[0]), float(axis_xyz[1]), float(axis_xyz[2])),
            )
            self._edges.setdefault(parent, []).append((child, record))
            self._parent_edges[child] = (parent, record)
        self._chains = {
            foot: self._find_chain(foot) for foot in self.FOOT_LINKS
        }
        self._torso_chain = self._find_upward_chain("torso_link")

    def _find_chain(self, target_link: str) -> list[_Joint]:
        queue: list[tuple[str, list[_Joint]]] = [(self.ROOT_LINK, [])]
        visited = {self.ROOT_LINK}
        while queue:
            link, chain = queue.pop(0)
            for child, joint in self._edges.get(link, []):
                if child == target_link:
                    return chain + [joint]
                if child not in visited:
                    visited.add(child)
                    queue.append((child, chain + [joint]))
        raise RuntimeError(f"No URDF chain from {self.ROOT_LINK} to {target_link}")

    def _find_upward_chain(self, target_link: str) -> list[_Joint]:
        link = self.ROOT_LINK
        chain: list[_Joint] = []
        visited = set()
        while link != target_link:
            if link in visited or link not in self._parent_edges:
                raise RuntimeError(f"No URDF reverse chain from {self.ROOT_LINK} to {target_link}")
            visited.add(link)
            parent, joint = self._parent_edges[link]
            chain.append(joint)
            link = parent
        return chain

    @staticmethod
    def _quat_wxyz_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
        w, x, y, z = quaternion.detach().cpu().double().reshape(4)
        norm = torch.sqrt(w * w + x * x + y * y + z * z).clamp_min(1.0e-12)
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
        return torch.tensor(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=torch.float64,
        )

    @staticmethod
    def _matrix_to_quat_wxyz(rotation: torch.Tensor) -> torch.Tensor:
        r = rotation.double()
        trace = float(r[0, 0] + r[1, 1] + r[2, 2])
        if trace > 0.0:
            s = math.sqrt(trace + 1.0) * 2.0
            quat = torch.tensor(
                [
                    0.25 * s,
                    (r[2, 1] - r[1, 2]) / s,
                    (r[0, 2] - r[2, 0]) / s,
                    (r[1, 0] - r[0, 1]) / s,
                ],
                dtype=torch.float64,
            )
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = math.sqrt(1.0 + float(r[0, 0] - r[1, 1] - r[2, 2])) * 2.0
            quat = torch.tensor(
                [
                    (r[2, 1] - r[1, 2]) / s,
                    0.25 * s,
                    (r[0, 1] + r[1, 0]) / s,
                    (r[0, 2] + r[2, 0]) / s,
                ],
                dtype=torch.float64,
            )
        elif r[1, 1] > r[2, 2]:
            s = math.sqrt(1.0 + float(r[1, 1] - r[0, 0] - r[2, 2])) * 2.0
            quat = torch.tensor(
                [
                    (r[0, 2] - r[2, 0]) / s,
                    (r[0, 1] + r[1, 0]) / s,
                    0.25 * s,
                    (r[1, 2] + r[2, 1]) / s,
                ],
                dtype=torch.float64,
            )
        else:
            s = math.sqrt(1.0 + float(r[2, 2] - r[0, 0] - r[1, 1])) * 2.0
            quat = torch.tensor(
                [
                    (r[1, 0] - r[0, 1]) / s,
                    (r[0, 2] + r[2, 0]) / s,
                    (r[1, 2] + r[2, 1]) / s,
                    0.25 * s,
                ],
                dtype=torch.float64,
            )
        return quat / torch.linalg.vector_norm(quat).clamp_min(1.0e-12)

    @torch.jit.unused
    def torso_pose_world_from_pelvis(
        self,
        pelvis_position_world: torch.Tensor,
        pelvis_quaternion_world_wxyz: torch.Tensor,
        joint_positions: torch.Tensor,
        joint_names: list[str] | tuple[str, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Recover torso-link world pose from pelvis pose and waist joints."""
        values = joint_positions.detach().cpu().double().reshape(-1)
        named = {name: float(values[index]) for index, name in enumerate(joint_names)}
        pelvis = torch.eye(4, dtype=torch.float64)
        pelvis[:3, :3] = self._quat_wxyz_to_matrix(pelvis_quaternion_world_wxyz)
        pelvis[:3, 3] = pelvis_position_world.detach().cpu().double().reshape(3)
        transform = pelvis
        # URDF stores waist joints parent=torso -> child=pelvis. Following the
        # reverse chain gives T_world_parent = T_world_child @ inv(T_parent_child).
        for joint in self._torso_chain:
            parent_from_child = _homogeneous(_rpy_matrix(*joint.origin_rpy), joint.origin_xyz)
            if joint.joint_type == "revolute":
                parent_from_child[:3, :3] = (
                    parent_from_child[:3, :3]
                    @ _axis_angle(joint.axis, named.get(joint.name, 0.0))
                )
            transform = transform @ torch.linalg.inv(parent_from_child)
        return (
            transform[:3, 3].float(),
            self._matrix_to_quat_wxyz(transform[:3, :3]).float(),
        )

    @torch.jit.unused
    def positions_relative_pelvis(
        self,
        joint_positions: torch.Tensor,
        joint_names: list[str] | tuple[str, ...],
    ) -> torch.Tensor:
        """Return ``(2, 3)`` ankle-link positions ordered left, right."""
        values = joint_positions.detach().cpu().double().reshape(-1)
        named = {name: float(values[index]) for index, name in enumerate(joint_names)}
        output = []
        for foot in self.FOOT_LINKS:
            transform = torch.eye(4, dtype=torch.float64)
            for joint in self._chains[foot]:
                origin = _homogeneous(_rpy_matrix(*joint.origin_rpy), joint.origin_xyz)
                rotation = torch.eye(4, dtype=torch.float64)
                if joint.joint_type == "revolute":
                    rotation[:3, :3] = _axis_angle(joint.axis, named.get(joint.name, 0.0))
                transform = transform @ origin @ rotation
            output.append(transform[:3, 3])
        return torch.stack(output, dim=0).float()

