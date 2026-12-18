"""Whole-body COM kinematics for G1 base terms.

Linear COM quantities are mass-weighted link COM states. Angular quantities
are the instantaneous equivalent rigid-body motion about the system COM
(``L = I_com ω`` and ``α = I_com^{-1}(L̇ - ω × I_com ω)``).
"""

from __future__ import annotations

import torch
from isaaclab.assets import Articulation
from isaaclab.utils.math import matrix_from_quat, quat_apply_inverse


def link_masses(asset: Articulation) -> torch.Tensor:
    return asset.root_physx_view.get_masses().to(device=asset.device, dtype=torch.float32)


def mass_weighted_com(values: torch.Tensor, masses: torch.Tensor) -> torch.Tensor:
    """Mass-weighted average over bodies. ``values`` is ``(N, B, C)``."""
    if masses.shape[-1] != values.shape[1]:
        raise ValueError(
            f"Body mass count {masses.shape[-1]} does not match body count {values.shape[1]}."
        )
    total_mass = masses.sum(dim=-1).clamp_min(1.0e-6)
    return torch.sum(masses.unsqueeze(-1) * values, dim=1) / total_mass.unsqueeze(-1)


def com_pos_w(asset: Articulation) -> torch.Tensor:
    return mass_weighted_com(asset.data.body_com_pos_w, link_masses(asset))


def total_mass(asset: Articulation) -> torch.Tensor:
    return link_masses(asset).sum(dim=-1)


def com_lin_vel_w(asset: Articulation) -> torch.Tensor:
    return mass_weighted_com(asset.data.body_com_lin_vel_w, link_masses(asset))


def com_lin_vel_b(asset: Articulation) -> torch.Tensor:
    return quat_apply_inverse(asset.data.root_quat_w, com_lin_vel_w(asset))


def _body_inertia_w(asset: Articulation) -> torch.Tensor:
    """Link inertias about each body COM, expressed in world. Shape ``(N, B, 3, 3)``."""
    inertias = asset.root_physx_view.get_inertias().to(device=asset.device, dtype=torch.float32)
    i_link = inertias.view(*inertias.shape[:-1], 3, 3)
    rot = matrix_from_quat(asset.data.body_quat_w)
    return rot @ i_link @ rot.transpose(-1, -2)


def _com_inertia_and_momentum(asset: Articulation) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(I_com, L_com, ω_eq)`` about the system COM in world."""
    masses = link_masses(asset)
    pos = asset.data.body_com_pos_w
    vel = asset.data.body_com_vel_w
    lin_vel = vel[..., :3]
    ang_vel = vel[..., 3:6]
    com_pos = mass_weighted_com(pos, masses)
    com_lin_vel = mass_weighted_com(lin_vel, masses)

    delta = pos - com_pos.unsqueeze(1)
    rel_vel = lin_vel - com_lin_vel.unsqueeze(1)
    inertia_w = _body_inertia_w(asset)

    eye = torch.eye(3, device=asset.device, dtype=inertia_w.dtype)
    delta_sq = torch.sum(delta * delta, dim=-1, keepdim=True).unsqueeze(-1)
    parallel = masses.unsqueeze(-1).unsqueeze(-1) * (
        delta_sq * eye - delta.unsqueeze(-1) * delta.unsqueeze(-2)
    )
    inertia_com = (inertia_w + parallel).sum(dim=1)
    inertia_com = inertia_com + 1.0e-6 * eye.unsqueeze(0)

    ang_mom = torch.matmul(inertia_w, ang_vel.unsqueeze(-1)).squeeze(-1)
    ang_mom = ang_mom + masses.unsqueeze(-1) * torch.linalg.cross(delta, rel_vel, dim=-1)
    ang_mom = ang_mom.sum(dim=1)
    omega_eq = torch.linalg.solve(inertia_com, ang_mom.unsqueeze(-1)).squeeze(-1)
    return inertia_com, ang_mom, omega_eq


def com_ang_vel_w(asset: Articulation) -> torch.Tensor:
    """Equivalent rigid-body angular velocity about the system COM."""
    _, _, omega_eq = _com_inertia_and_momentum(asset)
    return omega_eq


def com_ang_vel_b(asset: Articulation) -> torch.Tensor:
    return quat_apply_inverse(asset.data.root_quat_w, com_ang_vel_w(asset))


def com_momentum_rate_w(
    asset: Articulation,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """System COM momentum rates in world.

    Returns ``(m, p_com, ṗ, L̇)`` where ``ṗ = m a_com`` and ``L̇`` is the rate of
    angular momentum about the system COM.
    """
    mass, com_pos, lin_mom_dot, ang_mom_dot, _, _ = _com_momentum_kinematics_w(asset)
    return mass, com_pos, lin_mom_dot, ang_mom_dot


def _com_momentum_kinematics_w(
    asset: Articulation,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(m, p_com, ṗ, L̇, I_com, ω_eq)`` about the system COM in world."""
    masses = link_masses(asset)
    body_acc_w = asset.data.body_acc_w
    lin_acc = body_acc_w[..., :3]
    ang_acc = body_acc_w[..., 3:6]
    com_lin_acc = mass_weighted_com(lin_acc, masses)

    pos = asset.data.body_com_pos_w
    vel = asset.data.body_com_vel_w
    lin_vel = vel[..., :3]
    ang_vel = vel[..., 3:6]
    com_pos = mass_weighted_com(pos, masses)
    com_lin_vel = mass_weighted_com(lin_vel, masses)

    delta = pos - com_pos.unsqueeze(1)
    rel_vel = lin_vel - com_lin_vel.unsqueeze(1)
    rel_acc = lin_acc - com_lin_acc.unsqueeze(1)
    inertia_w = _body_inertia_w(asset)

    eye = torch.eye(3, device=asset.device, dtype=inertia_w.dtype)
    delta_sq = torch.sum(delta * delta, dim=-1, keepdim=True).unsqueeze(-1)
    parallel = masses.unsqueeze(-1).unsqueeze(-1) * (
        delta_sq * eye - delta.unsqueeze(-1) * delta.unsqueeze(-2)
    )
    inertia_com = (inertia_w + parallel).sum(dim=1)
    inertia_com = inertia_com + 1.0e-6 * eye.unsqueeze(0)

    ang_mom = torch.matmul(inertia_w, ang_vel.unsqueeze(-1)).squeeze(-1)
    ang_mom = ang_mom + masses.unsqueeze(-1) * torch.linalg.cross(delta, rel_vel, dim=-1)
    ang_mom = ang_mom.sum(dim=1)
    omega_eq = torch.linalg.solve(inertia_com, ang_mom.unsqueeze(-1)).squeeze(-1)

    spin_rate = torch.matmul(inertia_w, ang_acc.unsqueeze(-1)).squeeze(-1)
    spin_rate = spin_rate + torch.linalg.cross(
        ang_vel, torch.matmul(inertia_w, ang_vel.unsqueeze(-1)).squeeze(-1), dim=-1
    )
    orb_rate = masses.unsqueeze(-1) * torch.linalg.cross(delta, rel_acc, dim=-1)
    ang_mom_dot = (spin_rate + orb_rate).sum(dim=1)

    mass = masses.sum(dim=-1)
    lin_mom_dot = mass.unsqueeze(-1) * com_lin_acc
    return mass, com_pos, lin_mom_dot, ang_mom_dot, inertia_com, omega_eq


def com_spatial_acc_w(asset: Articulation) -> torch.Tensor:
    """COM linear acceleration and equivalent angular acceleration. Shape ``(N, 6)``."""
    mass, _, lin_mom_dot, ang_mom_dot, inertia_com, omega_eq = _com_momentum_kinematics_w(asset)
    com_lin_acc = lin_mom_dot / mass.unsqueeze(-1).clamp_min(1.0e-6)
    euler = torch.linalg.cross(
        omega_eq, torch.matmul(inertia_com, omega_eq.unsqueeze(-1)).squeeze(-1), dim=-1
    )
    com_ang_acc = torch.linalg.solve(inertia_com, (ang_mom_dot - euler).unsqueeze(-1)).squeeze(-1)
    return torch.cat((com_lin_acc, com_ang_acc), dim=-1)


def com_spatial_acc_b(asset: Articulation) -> torch.Tensor:
    acc_w = com_spatial_acc_w(asset)
    root_quat = asset.data.root_quat_w
    lin_b = quat_apply_inverse(root_quat, acc_w[:, :3])
    ang_b = quat_apply_inverse(root_quat, acc_w[:, 3:6])
    return torch.cat((lin_b, ang_b), dim=-1)
