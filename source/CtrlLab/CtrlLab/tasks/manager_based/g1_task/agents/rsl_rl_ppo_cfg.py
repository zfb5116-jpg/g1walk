# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlRndCfg,
)

@configclass
class G1ActorCriticCfg(RslRlPpoActorCriticCfg):
    """ActorCriticG1: Go2 estimate-then-act heads, G1 joint and map widths."""

    # contact / predict / VAE latent width (was 32).
    num_latent: int = 64
    critic_height_scan_dim: int = 33 * 17
    height_scan_latent_dim: int = 64
    height_scan_encoder_hidden_dims: list[int] | None = None
    fusion_latent_dim: int = 128
    feet_height_latent_dim: int = 16
    feet_height_encoder_hidden_dims: list[int] | None = None
    use_feet_height_encoder: bool = False


@configclass
class G1StairsPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 100
    experiment_name = "g1_stair_closeeye"
    empirical_normalization = True
    empirical_normalize_height_scan: bool = False
    clip_actions = 100.0
    policy = G1ActorCriticCfg(
        class_name="ActorCriticG1",
        init_noise_std=1.0,
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        num_latent=64,
        height_scan_latent_dim=64,
        height_scan_encoder_hidden_dims=[256, 128, 64],
        fusion_latent_dim=128,
        feet_height_latent_dim=16,
        feet_height_encoder_hidden_dims=[256, 128, 64],
        use_feet_height_encoder=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=None,
        rnd_cfg=RslRlRndCfg(
            weight=100.0,
            reward_normalization=True,
            state_normalization=True,
        ),
    )


@configclass
class G1Mid360PPORunnerCfg(G1StairsPPORunnerCfg):
    """Actor receives frozen Go2 LiDAR reconstruction; critic keeps ground truth."""

    experiment_name = "g1_mid360_reconstruction"


@configclass
class G1Mid360SPPORunnerCfg(G1StairsPPORunnerCfg):
    """G1 policy using the higher-resolution fine-tuned MID-360S profile."""

    experiment_name = "g1_mid360s_reconstruction"


@configclass
class G1UniversalArmPPORunnerCfg(G1StairsPPORunnerCfg):
    """G1 Universal-Arm baseline using ground-truth height scanner."""

    experiment_name = "g1_universal_arm_flat"


@configclass
class G1Mid360SUniversalArmPPORunnerCfg(G1Mid360SPPORunnerCfg):
    """Deployment-ready G1 Universal-Arm policy with MID-360S visual perception."""

    experiment_name = "g1_mid360s_universal_arm"

