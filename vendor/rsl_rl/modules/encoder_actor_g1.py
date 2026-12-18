"""G1 estimate-then-act actor.

Same fusion path as ``EncoderActor`` (Go2 / TerProg): a 10-step proprio history
feeds velocity, contact, and next-step encoders; the body height map feeds
``z^b``. Velocity / contact / predict codes are detached before fusion and the
low-level actor. ``o_t`` and ``z^b`` keep their gradients.

Widths follow the G1 observation layout: 29 actuated joints, 2 feet, and the
paper 33×17 body map. History length stays 10 so the estimator inputs match
the Go2 policy.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.networks import MLP

G1_NUM_JOINTS = 29
G1_NUM_FEET = 2
G1_HISTORY_LENGTH = 10
G1_CMD_DIM = 3
G1_BASE_ACC_DIM = 6
G1_HEIGHT_SCAN_DIM = 33 * 17

# One history term is (ang_vel, gravity, joint_pos, joint_vel, last_action).
_ANG_DIM = 3
_GRAV_DIM = 3


def g1_proprio_term_widths(num_joints: int = G1_NUM_JOINTS) -> tuple[int, int, int, int, int]:
    return (_ANG_DIM, _GRAV_DIM, num_joints, num_joints, num_joints)


def g1_proprio_hist_dim(
    num_joints: int = G1_NUM_JOINTS,
    history_length: int = G1_HISTORY_LENGTH,
) -> int:
    return history_length * sum(g1_proprio_term_widths(num_joints))


def g1_current_obs_dim(num_joints: int = G1_NUM_JOINTS) -> int:
    """Command plus the latest proprio frame."""
    return G1_CMD_DIM + sum(g1_proprio_term_widths(num_joints))


def g1_critic_prefix_dim(num_joints: int = G1_NUM_JOINTS) -> int:
    """Critic width before contact state.

    Order matches ``g1_task`` ``CriticCfg``: whole-body COM lin/ang vel,
    gravity, command, joint pos/vel, last action, effort, COM spatial + joint
    acceleration (ddq), foot positions.
    """
    return (
        4 * 3
        + 4 * num_joints
        + (G1_BASE_ACC_DIM + num_joints)
        + G1_NUM_FEET * 3
    )


def g1_policy_obs_dim(height_scan_dim: int, num_joints: int = G1_NUM_JOINTS) -> int:
    return G1_CMD_DIM + g1_proprio_hist_dim(num_joints) + height_scan_dim


class EncoderActorG1(nn.Module):
    """Proprio encoders + body heightmap encoding for the 29-DoF G1."""

    def __init__(
        self,
        num_actor_obs: int,
        num_actions: int,
        velocity_encoder_hidden_dims: list[int],
        contact_encoder_hidden_dims: list[int],
        predict_encoder_hidden_dims: list[int],
        low_level_net_hidden_dims: list[int],
        activation: str = "elu",
        num_latent: int = 64,
        num_v: int = 3,
        height_scan_encoder_hidden_dims: list[int] | None = None,
        height_scan_latent_dim: int | None = None,
        fusion_latent_dim: int | None = None,
        feet_height_latent_dim: int | None = None,
        feet_height_encoder_hidden_dims: list[int] | None = None,
        use_feet_height_encoder: bool = False,
        num_joints: int = G1_NUM_JOINTS,
        history_length: int = G1_HISTORY_LENGTH,
    ):
        super().__init__()
        if num_actions != num_joints:
            raise ValueError(
                f"G1 actor actions ({num_actions}) must match joint width ({num_joints})"
            )
        self.num_joints = num_joints
        self.history_length = history_length
        self.num_latent = num_latent
        self.num_v = num_v
        self.fusion_latent_dim = fusion_latent_dim or num_latent
        self.cmd_dim = G1_CMD_DIM
        self.term_widths = g1_proprio_term_widths(num_joints)
        self.proprio_hist_dim = g1_proprio_hist_dim(num_joints, history_length)
        self.proprio_hist_end = G1_CMD_DIM + self.proprio_hist_dim
        self.current_obs_dim = g1_current_obs_dim(num_joints)

        remaining = num_actor_obs - self.proprio_hist_end
        if remaining not in (0, G1_HEIGHT_SCAN_DIM):
            raise ValueError(
                f"G1 policy obs dim {num_actor_obs} does not match "
                f"{self.proprio_hist_end} proprio or that plus a {G1_HEIGHT_SCAN_DIM}-d height map "
                f"(got tail {remaining})."
            )
        self.height_scan_history_dim = remaining
        self.depth_history_dim = 0
        self.lidar_history_dim = 0
        self.use_height_scan_encoder = self.height_scan_history_dim > 0
        self.height_scan_latent_dim = height_scan_latent_dim or num_latent
        self.use_feet_height_encoder = bool(use_feet_height_encoder and self.use_height_scan_encoder)
        self.feet_height_latent_dim = feet_height_latent_dim or (num_latent if self.use_feet_height_encoder else 0)
        if height_scan_encoder_hidden_dims is None:
            height_scan_encoder_hidden_dims = [256, 128, 64]
        if feet_height_encoder_hidden_dims is None:
            feet_height_encoder_hidden_dims = [256, 128, 64]

        self.velocity_encoder: MLP = MLP(
            self.proprio_hist_dim,
            num_v,
            velocity_encoder_hidden_dims,
            activation,
        )
        self.contact_encoder: MLP = MLP(
            self.proprio_hist_dim,
            num_latent,
            contact_encoder_hidden_dims,
            activation,
        )
        self.predict_encoder: MLP = MLP(
            self.proprio_hist_dim,
            num_latent,
            predict_encoder_hidden_dims,
            activation,
        )
        if self.use_height_scan_encoder:
            self.height_scan_encoder: MLP | None = MLP(
                self.height_scan_history_dim,
                self.height_scan_latent_dim,
                height_scan_encoder_hidden_dims,
                activation,
            )
        else:
            self.height_scan_encoder = None

        if self.use_feet_height_encoder:
            self.feet_height_encoder: MLP | None = MLP(
                self.proprio_hist_dim + self.height_scan_history_dim,
                self.feet_height_latent_dim,
                feet_height_encoder_hidden_dims,
                activation,
            )
        else:
            self.feet_height_encoder = None

        fusion_input_dim = self.current_obs_dim + num_v + num_latent * 2
        low_level_input_dim = self.current_obs_dim + num_v + self.fusion_latent_dim
        if self.use_height_scan_encoder:
            fusion_input_dim += self.height_scan_latent_dim
            low_level_input_dim += self.height_scan_latent_dim
        if self.use_feet_height_encoder:
            fusion_input_dim += self.feet_height_latent_dim

        self.fusion_encoder: MLP = MLP(
            fusion_input_dim,
            self.fusion_latent_dim,
            [256, 128],
            activation,
        )
        self.low_level_net: MLP = MLP(
            low_level_input_dim,
            num_actions,
            low_level_net_hidden_dims,
            activation,
        )

    def _get_proprio_history(self, obs: torch.Tensor) -> torch.Tensor:
        return obs[:, self.cmd_dim : self.proprio_hist_end]

    def _get_height_scan_history(self, obs: torch.Tensor) -> torch.Tensor:
        end = self.proprio_hist_end + self.height_scan_history_dim
        return obs[:, self.proprio_hist_end : end]

    def _latest_term(self, proprio: torch.Tensor, term_index: int) -> torch.Tensor:
        offset = 0
        for index, width in enumerate(self.term_widths):
            frame = self.history_length * width
            if index == term_index:
                start = offset + (self.history_length - 1) * width
                return proprio[:, start : start + width]
            offset += frame
        raise IndexError(term_index)

    def _get_cur_obs(self, obs: torch.Tensor) -> torch.Tensor:
        proprio = self._get_proprio_history(obs)
        latest = [self._latest_term(proprio, index) for index in range(len(self.term_widths))]
        return torch.cat((obs[:, : self.cmd_dim], *latest), dim=-1)

    def encode_base_vel(self, obs: torch.Tensor) -> torch.Tensor:
        return self.velocity_encoder(self._get_proprio_history(obs))

    def encode_height_scan(self, obs: torch.Tensor) -> torch.Tensor | None:
        if not self.use_height_scan_encoder or self.height_scan_encoder is None:
            return None
        return self.height_scan_encoder(self._get_height_scan_history(obs))

    def encode_feet_height(self, obs: torch.Tensor) -> torch.Tensor | None:
        if not self.use_feet_height_encoder or self.feet_height_encoder is None:
            return None
        return self.feet_height_encoder(
            torch.cat((self._get_proprio_history(obs), self._get_height_scan_history(obs)), dim=-1)
        )

    def _fusion_map_latents(self, obs: torch.Tensor, z_b: torch.Tensor | None) -> list[torch.Tensor]:
        parts: list[torch.Tensor] = []
        if z_b is not None:
            parts.append(z_b)
        z_f = self.encode_feet_height(obs)
        if z_f is not None:
            parts.append(z_f.detach())
        return parts

    def _build_fusion_input(
        self,
        obs: torch.Tensor,
        v: torch.Tensor,
        h_c: torch.Tensor,
        h_p: torch.Tensor,
        z_b: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cur_obs = self._get_cur_obs(obs)
        chunks = [cur_obs, v.detach(), h_c.detach(), h_p.detach(), *self._fusion_map_latents(obs, z_b)]
        return torch.cat(chunks, dim=-1)

    def _build_action_input(
        self,
        obs: torch.Tensor,
        v: torch.Tensor,
        p: torch.Tensor,
        z_b: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cur_obs = self._get_cur_obs(obs)
        chunks = [cur_obs, v.detach(), p]
        if z_b is not None:
            chunks.append(z_b)
        return torch.cat(chunks, dim=-1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        proprio_history = self._get_proprio_history(obs)
        v = self.velocity_encoder(proprio_history)
        h_c = self.contact_encoder(proprio_history)
        h_p = self.predict_encoder(proprio_history)
        z_b = self.encode_height_scan(obs)
        p = self.fusion_encoder(self._build_fusion_input(obs, v, h_c, h_p, z_b))
        return self.low_level_net(self._build_action_input(obs, v, p, z_b))

    def calc_latent(self, obs: torch.Tensor):
        proprio_history = self._get_proprio_history(obs)
        v = self.velocity_encoder(proprio_history)
        h_c = self.contact_encoder(proprio_history)
        h_p = self.predict_encoder(proprio_history)
        z_b = self.encode_height_scan(obs)
        p = self.fusion_encoder(self._build_fusion_input(obs, v, h_c, h_p, z_b))
        return v, h_c, h_p, p
