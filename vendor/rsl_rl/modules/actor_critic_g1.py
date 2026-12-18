"""G1 actor-critic with the same auxiliary heads as ``ActorCriticOur``.

Go2 ``ActorCriticOur`` is left unchanged. This module only retargets the
estimator interfaces to the G1 critic layout (29 joints, whole-body COM
linear velocity at critic[:, :3], COM spatial acceleration in ddq, two feet,
and a variable number of contact bodies).
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Normal

from rsl_rl.modules.actor_critic import ActorCritic
from rsl_rl.modules.encoder_actor_g1 import (
    G1_HEIGHT_SCAN_DIM,
    G1_NUM_JOINTS,
    EncoderActorG1,
    g1_critic_prefix_dim,
    g1_current_obs_dim,
)
from rsl_rl.networks import MLP, VAEDecoder, VAEEncoder


def infer_g1_contact_bodies(num_critic_obs: int, height_scan_dim: int) -> int:
    """Contact-body count from ``N + 3N`` after the fixed critic prefix."""
    prefix = g1_critic_prefix_dim()
    tail = num_critic_obs - prefix - height_scan_dim
    if tail < 4 or tail % 4 != 0:
        raise ValueError(
            f"G1 critic obs dim {num_critic_obs} does not split into prefix {prefix}, "
            f"contact state+force, and height map {height_scan_dim} "
            f"(contact tail {tail} is not a positive multiple of 4)."
        )
    return tail // 4


class ActorCriticG1(ActorCritic):
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        actor_hidden_dims: list[int] = (256, 128, 64),
        critic_hidden_dims: list[int] = (512, 256, 128),
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        add_encoder: bool = True,
        add_vae: bool = True,
        num_latent: int = 64,
        height_scan_latent_dim: int = 64,
        height_scan_encoder_hidden_dims=None,
        fusion_latent_dim: int = 128,
        feet_height_latent_dim: int = 16,
        feet_height_encoder_hidden_dims=None,
        use_feet_height_encoder: bool = False,
        critic_height_scan_dim: int = G1_HEIGHT_SCAN_DIM,
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorCriticG1.__init__ got unexpected arguments, which will be ignored: "
                + str(list(kwargs.keys()))
            )
        super().__init__(
            num_actor_obs,
            num_critic_obs,
            num_actions,
            actor_hidden_dims,
            critic_hidden_dims,
            activation,
            init_noise_std,
            noise_std_type,
        )
        if num_actions != G1_NUM_JOINTS:
            raise ValueError(f"ActorCriticG1 expects {G1_NUM_JOINTS} actions, got {num_actions}")

        self.add_encoder = add_encoder
        self.add_vae = add_vae
        self.num_joints = G1_NUM_JOINTS
        activation_name = activation
        predict_dim = g1_current_obs_dim()

        if self.add_encoder:
            self.actor: EncoderActorG1 | nn.Module = EncoderActorG1(
                num_actor_obs,
                num_actions,
                velocity_encoder_hidden_dims=[64, 32],
                contact_encoder_hidden_dims=[256, 128, 64],
                predict_encoder_hidden_dims=[256, 128, 64],
                low_level_net_hidden_dims=list(actor_hidden_dims),
                activation=activation_name,
                num_latent=num_latent,
                height_scan_latent_dim=height_scan_latent_dim,
                height_scan_encoder_hidden_dims=height_scan_encoder_hidden_dims,
                fusion_latent_dim=fusion_latent_dim,
                feet_height_latent_dim=feet_height_latent_dim,
                feet_height_encoder_hidden_dims=feet_height_encoder_hidden_dims,
                use_feet_height_encoder=use_feet_height_encoder,
            )
            self.predict_decoder: MLP = MLP(num_latent, predict_dim, [64, 128, 256], activation_name)
            height_dim = critic_height_scan_dim
            self.critic_height_scan_dim = height_dim
            self.critic_body_height_scan_total_dim = height_dim
            self.num_contact_bodies = infer_g1_contact_bodies(num_critic_obs, height_dim)
            self.critic_prefix_dim = g1_critic_prefix_dim()
            self.critic_height_scan_start = (
                self.critic_prefix_dim + 4 * self.num_contact_bodies
            )
            feet_dim = num_critic_obs - self.critic_height_scan_start - height_dim
            self.critic_feet_height_scan_dim = feet_dim
            if feet_dim != 0:
                raise ValueError(
                    f"G1 critic has {feet_dim} dims after the body height map. "
                    "Foot-map observations are not part of this layout."
                )
            if self.actor.use_height_scan_encoder:
                self.height_scan_decoder: MLP | None = MLP(
                    height_scan_latent_dim,
                    self.actor.height_scan_history_dim,
                    [64, 128, 256],
                    activation_name,
                )
            else:
                self.height_scan_decoder = None
            if self.actor.use_feet_height_encoder:
                raise ValueError(
                    "G1 critic has no foot height maps, so use_feet_height_encoder must stay false."
                )
            self.feet_height_decoder = None
        else:
            self.critic_height_scan_dim = 0
            self.critic_body_height_scan_total_dim = 0
            self.critic_feet_height_scan_dim = 0
            self.critic_height_scan_start = num_critic_obs
            self.num_contact_bodies = 0
            self.height_scan_decoder = None
            self.feet_height_decoder = None
            self.actor = MLP(num_actor_obs, num_actions, list(actor_hidden_dims), activation_name)

        self.critic = MLP(num_critic_obs, 1, list(critic_hidden_dims), activation_name)
        if self.add_vae:
            if not self.add_encoder:
                raise ValueError("G1 VAE contact loss requires the proprio contact encoder.")
            contact_force_dim = 3 * self.num_contact_bodies
            self.critic_vae_encoder = VAEEncoder(contact_force_dim, num_latent, (256, 128), activation_name)
            self.critic_vae_decoder = VAEDecoder(contact_force_dim, num_latent, (128, 256), activation_name)

        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        self.distribution = None
        Normal.set_default_validate_args(False)

        print(f"G1 Actor: {self.actor}")
        if getattr(self, "height_scan_decoder", None) is not None:
            print(f"G1 body height decoder (z^b -> H^b {G1_HEIGHT_SCAN_DIM}): {self.height_scan_decoder}")
        print(
            f"G1 critic contact bodies: {getattr(self, 'num_contact_bodies', 0)}, "
            f"height scan start: {getattr(self, 'critic_height_scan_start', 0)}"
        )

    def update_distribution(self, observations):
        # The stair policy that reached 20 cm stayed between 0.56 and 0.62.
        # Entropy then drove this from 0.73 to 1.26, and the pelvis hit every step.
        if self.noise_std_type == "scalar":
            self.std.data.clamp_(min=1.0e-6, max=0.65)
        elif self.noise_std_type == "log":
            self.log_std.data.clamp_(max=math.log(0.65))
        super().update_distribution(observations)

    def predict_target(self, critic_obs: torch.Tensor) -> torch.Tensor:
        """Next-step target: COM lin/ang vel, gravity, joint pos/vel, last action.

        Critic ``[:, :3]`` / ``[:, 3:6]`` are whole-body COM linear velocity and
        equivalent angular velocity about the COM (body frame), not pelvis.
        The 3-D velocity command at ``[9:12]`` is skipped, matching the Go2
        predictor target. Joint width is 29 instead of 12.
        """
        joint_block = 3 * self.num_joints
        return torch.cat((critic_obs[:, 0:9], critic_obs[:, 12 : 12 + joint_block]), dim=-1)

    def contact_force_observation(self, critic_obs: torch.Tensor) -> torch.Tensor:
        """Privileged contact-force vector consumed by the critic VAE."""
        start = self.critic_prefix_dim + self.num_contact_bodies
        end = start + 3 * self.num_contact_bodies
        return critic_obs[:, start:end]

    def load_state_dict(self, state_dict, strict=True):
        """Load weights and skip tensors whose shapes changed.

        A flat checkpoint trained with a 64-d height-scan latent does not match
        a 32-d scan. Matching layers are copied. A shape mismatch returns False
        so the runner starts a new run instead of restoring the optimizer.
        """
        del strict
        own_state = self.state_dict()
        filtered = {}
        shape_mismatched = []
        for key, value in state_dict.items():
            if key not in own_state:
                continue
            if own_state[key].shape != value.shape:
                shape_mismatched.append((key, f"{tuple(value.shape)} -> {tuple(own_state[key].shape)}"))
                continue
            filtered[key] = value

        super(ActorCritic, self).load_state_dict(filtered, strict=False)

        if shape_mismatched:
            preview = ", ".join(f"{key} ({why})" for key, why in shape_mismatched[:8])
            more = f" ... (+{len(shape_mismatched) - 8} more)" if len(shape_mismatched) > 8 else ""
            print(
                f"[INFO] Partial load: skipped {len(shape_mismatched)} shape-mismatched keys: "
                f"{preview}{more}"
            )
            print("[INFO] Optimizer / iteration will not be restored (finetune from matched weights).")
            return False
        return True
