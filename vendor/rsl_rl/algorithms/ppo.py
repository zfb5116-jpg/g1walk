# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from itertools import chain

from rsl_rl.modules import ActorCritic, ActorCriticDreamWaq, ActorCriticG1, ActorCriticOur
from rsl_rl.modules.encoder_actor import (
    CRITIC_HEIGHT_SCAN_START,
    PAPER_BODY_HEIGHT_SCAN_DIM,
)
from rsl_rl.modules.rnd import RandomNetworkDistillation
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import string_to_callable, mirror_obs_data, mirror_dof_data, js_divergence_diag_gaussians


class PPO:
    """Proximal Policy Optimization algorithm (https://arxiv.org/abs/1707.06347)."""

    policy: ActorCritic
    """The actor critic module."""

    def __init__(
            self,
            policy,
            num_learning_epochs=1,
            num_mini_batches=1,
            clip_param=0.2,
            gamma=0.998,
            lam=0.95,
            value_loss_coef=1.0,
            entropy_coef=0.0,
            learning_rate=1e-3,
            max_grad_norm=1.0,
            use_clipped_value_loss=True,
            schedule="fixed",
            desired_kl=0.01,
            device="cpu",
            normalize_advantage_per_mini_batch=False,
            # RND parameters
            rnd_cfg: dict | None = None,
            # Symmetry parameters
            symmetry_cfg: dict | None = None,
            # Distributed training parameters
            multi_gpu_cfg: dict | None = None,
    ):
        # device-related parameters
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None
        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # RND components
        if rnd_cfg is not None:
            # Extract learning rate and remove it from the original dict
            learning_rate = rnd_cfg.pop("learning_rate", 1e-3)
            # Create RND module
            self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg)
            # Create RND optimizer
            params = self.rnd.predictor.parameters()
            self.rnd_optimizer = optim.Adam(params, lr=learning_rate)
        else:
            self.rnd = None
            self.rnd_optimizer = None

        # Symmetry components
        if symmetry_cfg is not None:
            # Check if symmetry is enabled
            use_symmetry = symmetry_cfg["use_data_augmentation"] or symmetry_cfg["use_mirror_loss"]
            # Print that we are not using symmetry
            if not use_symmetry:
                print("Symmetry not used for learning. We will use it for logging instead.")
            # If function is a string then resolve it to a function
            if isinstance(symmetry_cfg["data_augmentation_func"], str):
                symmetry_cfg["data_augmentation_func"] = string_to_callable(symmetry_cfg["data_augmentation_func"])
            # Check valid configuration
            if symmetry_cfg["use_data_augmentation"] and not callable(symmetry_cfg["data_augmentation_func"]):
                raise ValueError(
                    "Data augmentation enabled but the function is not callable:"
                    f" {symmetry_cfg['data_augmentation_func']}"
                )
            # Store symmetry configuration
            self.symmetry = symmetry_cfg
        else:
            self.symmetry = None

        # PPO components
        self.policy: ActorCritic | ActorCriticOur = policy
        self.policy.to(self.device)
        # Create optimizer (skip frozen submodules, e.g. lidar reconstructor)
        self.optimizer = optim.Adam(
            (p for p in self.policy.parameters() if p.requires_grad),
            lr=learning_rate,
        )
        # Create rollout storage
        self.storage: RolloutStorage = None  # type: ignore
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch
        # Optional frozen/trainable perception module. When attached, rollout
        # samples are stored here and supervised against critic ground truth
        # alongside each PPO update.
        self.visual_reconstructor = None
        self.visual_optimizer = None
        self.visual_rollout = []
        self.visual_train_batch_size = 64
        self.visual_train_inner_steps = 1

    def attach_visual_reconstructor(self, model, learning_rate=5.0e-5, weight_decay=1.0e-4,
                                    train_batch_size=64, inner_steps=1):
        self.visual_reconstructor = model
        model.train()
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        self.visual_optimizer = optim.AdamW(
            model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
        )
        self.visual_train_batch_size = int(train_batch_size)
        self.visual_train_inner_steps = int(inner_steps)

    @staticmethod
    def _clear_visual_temporal_buffers(model):
        """Drop rollout-shaped temporal caches before changing batch ownership.

        The same reconstructor serves the 2048-env rollout and the visual
        optimizer's smaller supervised batches. These ring buffers are runtime
        state rather than model parameters, so they must be rebuilt for the
        next caller instead of being resized or indexed in place.
        """
        for attr in (
            "_tok_buf",
            "_tok_ptr",
            "_tok_fill",
            "_pose_rng",
            "_pose_mask",
            "_pose_pos",
            "_pose_quat",
            "_pose_ptr",
            "_pose_fill",
        ):
            if hasattr(model, attr):
                setattr(model, attr, None)

    def _update_visual_reconstructor(self):
        if self.visual_reconstructor is None or not self.visual_rollout:
            return None
        batches = self.visual_rollout
        keys = batches[0].keys()
        merged = {key: torch.cat([batch[key] for batch in batches], dim=0) for key in keys}
        total = int(merged["range"].shape[0])
        model = self.visual_reconstructor
        model.train()
        losses = []
        rough_l1 = []
        refined_l1 = []
        try:
            for _ in range(self.visual_train_inner_steps):
                count = min(self.visual_train_batch_size, total)
                indices = torch.randint(0, total, (count,), device=merged["range"].device)
                rng = merged["range"][indices].float()
                mask = merged["mask"][indices].float()
                proprio = merged["proprio"][indices].float()
                height_gt = merged["height_gt"][indices].float()
                # Rollout buffers are inference tensors shaped for the full
                # environment batch. Rebuild ordinary buffers for this small
                # supervised training batch.
                self._clear_visual_temporal_buffers(model)
                if model.use_height_splat:
                    h_rough, h_refined, _ = model.forward_height_splat(
                        rng,
                        mask,
                        merged["lidar_pos"][indices].float(),
                        merged["lidar_quat"][indices].float(),
                        merged["root_pos"][indices].float(),
                        merged["root_quat"][indices].float(),
                        proprio,
                        None,
                        merged["origin_b"][indices].float(),
                    )
                else:
                    h_rough, h_refined, _ = model(rng, mask, proprio, None)
                visual_loss, stats = model.loss(h_rough, h_refined, height_gt)
                self.visual_optimizer.zero_grad(set_to_none=True)
                visual_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
                self.visual_optimizer.step()
                losses.append(float(visual_loss.detach()))
                rough_l1.append(float(stats["l1_rough"]))
                refined_l1.append(float(stats["l1_plain"]))
        finally:
            # The next environment reset/rollout must never see optimizer-sized
            # caches, including when an exception interrupts training.
            self._clear_visual_temporal_buffers(model)
            model.eval()
            self.visual_rollout.clear()
        return {
            "vision_recon": sum(losses) / len(losses),
            "vision_l1_rough": sum(rough_l1) / len(rough_l1),
            "vision_l1_refined": sum(refined_l1) / len(refined_l1),
        }

    def init_storage(
            self, training_type, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, actions_shape
    ):
        # create memory for RND as well :)
        if self.rnd:
            rnd_state_shape = [self.rnd.num_states]
        else:
            rnd_state_shape = None
        # create rollout storage
        self.storage = RolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            actions_shape,
            rnd_state_shape,
            self.device,
        )

    def act(self, obs, critic_obs):
        if self.policy.is_recurrent:
            self.transition.hidden_states = self.policy.get_hidden_states()
        # compute the actions and values
        self.transition.actions = self.policy.act(obs).detach()
        self.transition.values = self.policy.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.privileged_observations = critic_obs
        return self.transition.actions

    def process_env_step(self, next_obs, next_privileged_obs, rewards, dones, infos):
        visual_batch = infos.get("visual_training") if isinstance(infos, dict) else None
        if self.visual_reconstructor is not None and visual_batch is not None:
            self.visual_rollout.append(
                {key: value.detach() for key, value in visual_batch.items()}
            )
        # Record the rewards and dones
        # Note: we clone here because later on we bootstrap the rewards based on timeouts
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones

        # Record next_obs and next_privileged_obs
        self.transition.next_observations = next_obs.clone()
        self.transition.next_privileged_observations = next_privileged_obs.clone()
        # -- handle done == 1 -> next_obs=obs
        done_mask = self.transition.dones == 1
        self.transition.next_observations[done_mask] = self.transition.observations[done_mask]
        self.transition.next_privileged_observations[done_mask] = self.transition.privileged_observations[done_mask]
        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # Obtain curiosity gates / observations from infos
            rnd_state = infos["observations"]["rnd_state"]
            # Compute the intrinsic rewards
            # note: rnd_state is the gated_state after normalization if normalization is used
            self.intrinsic_rewards, rnd_state = self.rnd.get_intrinsic_reward(rnd_state)
            # Add intrinsic rewards to extrinsic rewards
            self.transition.rewards += self.intrinsic_rewards
            # Record the curiosity gates
            self.transition.rnd_state = rnd_state.clone()

        # Bootstrapping on time outs
        if "time_outs" in infos:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * infos["time_outs"].unsqueeze(1).to(self.device), 1
            )

        # record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, last_critic_obs):
        # compute value for the last step
        last_values = self.policy.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(
            last_values, self.gamma, self.lam, normalize_advantage=not self.normalize_advantage_per_mini_batch
        )

    def update(self):  # noqa: C901
        bake_flag = getattr(self.policy, "_lidar_bake_on_act", None)
        if bake_flag is not None:
            self.policy._lidar_bake_on_act = False
        try:
            return self._update_impl()
        finally:
            if bake_flag is not None:
                self.policy._lidar_bake_on_act = bake_flag

    def _update_impl(self):  # noqa: C901
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        mean_l2c2_actor_loss = 0
        mean_l2c2_critic_loss = 0
        # -- RND loss
        if self.rnd:
            mean_rnd_loss = 0
        else:
            mean_rnd_loss = None
        # -- Symmetry loss
        if self.symmetry:
            mean_symmetry_loss = 0
        else:
            mean_symmetry_loss = None
        # -- encoder loss
        if isinstance(self.policy, (ActorCriticOur, ActorCriticG1)) and self.policy.add_encoder:
            mean_encoder_loss = 0
            mean_predict_encoder_loss = 0
            mean_height_scan_recon_loss = (
                0 if getattr(self.policy.actor, "use_height_scan_encoder", False) else None
            )
            mean_feet_height_recon_loss = (
                0 if getattr(self.policy.actor, "use_feet_height_encoder", False) else None
            )
        else:
            mean_encoder_loss = None
            mean_predict_encoder_loss = None
            mean_height_scan_recon_loss = None
            mean_feet_height_recon_loss = None
        # -- vae loss
        if isinstance(self.policy, (ActorCriticOur, ActorCriticG1)) and self.policy.add_vae:
            mean_vae_loss = 0
            mean_latent_loss = 0
        else:
            mean_vae_loss = None
            mean_latent_loss = None
        # -- DreamWaq loss
        if isinstance(self.policy, ActorCriticDreamWaq):
            mean_dreamwaq_vel_loss = 0
            mean_dreamwaq_vae_loss = 0
        else:
            mean_dreamwaq_vel_loss = None
            mean_dreamwaq_vae_loss = None
        mean_lidar_recon_aux_loss = (
            0
            if (
                isinstance(self.policy, ActorCriticOur)
                and getattr(self.policy, "use_lidar_recon_hb", False)
                and not getattr(self.policy, "freeze_lidar_recon", True)
            )
            else None
        )

        # generator for mini batches
        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # iterate over batches
        for (
                obs_batch,
                critic_obs_batch,
                next_obs_batch,
                next_critic_obs_batch,
                actions_batch,
                target_values_batch,
                advantages_batch,
                returns_batch,
                old_actions_log_prob_batch,
                old_mu_batch,
                old_sigma_batch,
                hid_states_batch,
                masks_batch,
                rnd_state_batch,
        ) in generator:

            # number of augmentations per sample
            # we start with 1 and increase it if we use symmetry augmentation
            num_aug = 1
            # original batch size
            original_batch_size = obs_batch.shape[0]

            # check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # returned shape: [batch_size * num_aug, ...]
                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch, actions=actions_batch, env=self.symmetry["_env"], obs_type="policy"
                )
                critic_obs_batch, _ = data_augmentation_func(
                    obs=critic_obs_batch, actions=None, env=self.symmetry["_env"], obs_type="critic"
                )
                # compute number of augmentations per sample
                num_aug = int(obs_batch.shape[0] / original_batch_size)
                # repeat the rest of the batch
                # -- actor
                old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
                # -- critic
                target_values_batch = target_values_batch.repeat(num_aug, 1)
                advantages_batch = advantages_batch.repeat(num_aug, 1)
                returns_batch = returns_batch.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: we need to do this because we updated the policy with the new parameters
            # -- actor. Trainable lidar recon: supervise on a small subset (full-batch CNN OOM).
            lidar_recon_aux_loss = None
            act_obs = obs_batch
            if (
                isinstance(self.policy, ActorCriticOur)
                and getattr(self.policy, "use_lidar_recon_hb", False)
                and not getattr(self.policy, "freeze_lidar_recon", True)
                and self.policy.lidar_reconstructor is not None
            ):
                n = int(original_batch_size)
                k = min(256, n)
                idx = torch.randperm(n, device=obs_batch.device)[:k]
                _, h_hat = self.policy.bake_lidar_hb_with_grad(obs_batch[idx])
                hs_dim = int(getattr(self.policy, "critic_height_scan_dim", 0) or h_hat.shape[-1])
                height_scan_gt = critic_obs_batch[
                    idx,
                    CRITIC_HEIGHT_SCAN_START : CRITIC_HEIGHT_SCAN_START + hs_dim,
                ]
                lidar_recon_aux_loss = (h_hat - height_scan_gt.detach()).abs().mean()
            self.policy.act(act_obs, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            # -- critic
            value_batch = self.policy.evaluate(critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
            # -- entropy
            # we only keep the entropy of the first augmentation (the original one)
            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]

            # KL
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate
                    # Perform this adaptation only on the main process
                    # TODO: Is this needed? If KL-divergence is the "same" across all GPUs,
                    #       then the learning rate should be the same across all GPUs.
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # Surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()
            if lidar_recon_aux_loss is not None:
                coef = float(getattr(self.policy, "lidar_recon_loss_coef", 0.1))
                loss += coef * lidar_recon_aux_loss

            # Actor Critic Our
            if isinstance(self.policy, (ActorCriticOur, ActorCriticG1)):
                if self.policy.add_encoder:
                    policy_obs_for_aux = obs_batch[:original_batch_size]
                    proprio_history = self.policy.actor._get_proprio_history(policy_obs_for_aux)
                    v_hat = self.policy.actor.velocity_encoder(proprio_history)
                    v_true = critic_obs_batch[:original_batch_size, :3]
                    encoder_loss = (v_hat - v_true.detach()).pow(2).mean()
                    loss += 0.1 * encoder_loss
                    # predictor loss
                    h_p = self.policy.actor.predict_encoder(proprio_history)
                    next_obs_hat = self.policy.predict_decoder(h_p)
                    next_critic = next_critic_obs_batch[:original_batch_size]
                    if hasattr(self.policy, "predict_target"):
                        next_obs_gt = self.policy.predict_target(next_critic)
                    else:
                        next_obs_gt = torch.cat([
                            next_critic[:, 0:9],
                            next_critic[:, 12:48],
                        ], dim=-1)
                    predict_encoder_loss = (next_obs_hat - next_obs_gt.detach()).pow(2).mean()
                    loss += 0.1 * predict_encoder_loss

                    height_scan_recon_loss = torch.zeros((), device=obs_batch.device)
                    feet_height_recon_loss = torch.zeros((), device=obs_batch.device)
                    if (
                        self.policy.height_scan_decoder is not None
                        and self.policy.actor.use_height_scan_encoder
                    ):
                        # z^b AE: decode(encode(Ĥ)) ≈ Ĥ (policy H^b is baked recon output
                        # when use_lidar_recon_hb; otherwise it is GT H^b).
                        h_hs = self.policy.actor.encode_height_scan(policy_obs_for_aux)
                        height_scan_hat = self.policy.height_scan_decoder(h_hs)
                        hs_dim = int(
                            getattr(self.policy, "critic_height_scan_dim", 0)
                            or getattr(self.policy.actor, "height_scan_history_dim", 0)
                            or PAPER_BODY_HEIGHT_SCAN_DIM
                        )
                        hb_start = int(self.policy.actor.proprio_hist_end)
                        hb_target = policy_obs_for_aux[:, hb_start : hb_start + hs_dim]
                        height_scan_recon_loss = (height_scan_hat - hb_target.detach()).pow(2).mean()
                        loss += 0.1 * height_scan_recon_loss

                    if (
                        getattr(self.policy, "feet_height_decoder", None) is not None
                        and getattr(self.policy.actor, "use_feet_height_encoder", False)
                    ):
                        # Explicit feet branch: z^f -> decode H^f (critic privileged).
                        z_f = self.policy.actor.encode_feet_height(policy_obs_for_aux)
                        feet_hat = self.policy.feet_height_decoder(z_f)
                        feet_dim = getattr(self.policy, "critic_feet_height_scan_dim", 0)
                        body_total = getattr(self.policy, "critic_body_height_scan_total_dim", 0)
                        scan_start = int(getattr(self.policy, "critic_height_scan_start", CRITIC_HEIGHT_SCAN_START))
                        feet_start = scan_start + body_total
                        feet_gt = critic_obs_batch[
                            :original_batch_size,
                            feet_start : feet_start + feet_dim,
                        ]
                        feet_height_recon_loss = (feet_hat - feet_gt.detach()).pow(2).mean()
                        loss += 0.1 * feet_height_recon_loss

                # Vae loss
                if self.policy.add_vae:
                    # vae loss. Go2 contact forces sit at [109:166]. H2 exposes the same
                    # vector through contact_force_observation (3 values per body).
                    critic_for_vae = critic_obs_batch[:original_batch_size]
                    if hasattr(self.policy, "contact_force_observation"):
                        obs_gt = self.policy.contact_force_observation(critic_for_vae)
                    else:
                        obs_gt = critic_for_vae[:, 109:166]
                    z, z_mean, z_log_var = self.policy.critic_vae_encoder(obs_gt)
                    obs_hat = self.policy.critic_vae_decoder(z)
                    vae_recon_loss = (obs_hat - obs_gt.detach()).pow(2).mean()
                    vae_kl_loss = torch.mean(
                        -0.5 * torch.sum(1 + z_log_var - torch.square(z_mean) - torch.exp(z_log_var), dim=1)
                    )
                    vae_loss = vae_recon_loss + 1e-3 * vae_kl_loss

                    # latent loss
                    h_mean = self.policy.actor.contact_encoder(proprio_history)
                    latent_loss = (h_mean - z_mean.detach()).pow(2).mean()

                    loss += 0.1 * vae_loss
                    loss += 0.1 * latent_loss
            elif isinstance(self.policy, ActorCriticDreamWaq):
                v_and_z = self.policy.actor.context_aided_estimator(obs_batch[:original_batch_size, 3:])
                v_hat = v_and_z[:, 0:3]
                v_true = critic_obs_batch[:original_batch_size, :3]
                dreamwaq_vel_loss = (v_hat - v_true.detach()).pow(2).mean()
                next_obs_hat = self.policy.predict_decoder(v_and_z)
                next_obs_gt = next_critic_obs_batch[:original_batch_size, 0:48]
                dreamwaq_vae_loss = (next_obs_hat - next_obs_gt.detach()).pow(2).mean()
                loss += 0.1 * dreamwaq_vel_loss
                loss += 0.1 * dreamwaq_vae_loss

            # l2c2
            u = torch.rand_like(obs_batch[:, :1])
            interpolated_obs = obs_batch + (next_obs_batch - obs_batch) * u
            interpolated_critic_obs = critic_obs_batch + (next_critic_obs_batch - critic_obs_batch) * u

            interpolated_mu_batch = self.policy.act_inference(interpolated_obs)
            loss_a_dis = (interpolated_mu_batch - mu_batch.detach()).pow(2).mean()

            interpolated_value_batch = self.policy.evaluate(interpolated_critic_obs, masks=masks_batch,
                                                            hidden_states=hid_states_batch[1])
            loss_c_dis = (interpolated_value_batch - value_batch.detach()).pow(2).mean()
            loss += 0.01 * loss_a_dis + 0.1 * loss_c_dis

            # Symmetry loss
            if self.symmetry:
                # obtain the symmetric actions
                # if we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(
                        obs=obs_batch, actions=None, env=self.symmetry["_env"], obs_type="policy"
                    )
                    # compute number of augmentations per sample
                    num_aug = int(obs_batch.shape[0] / original_batch_size)

                # actions predicted by the actor for symmetrically-augmented observations
                mean_actions_batch = self.policy.act_inference(obs_batch.detach().clone())

                # compute the symmetrically augmented actions
                # note: we are assuming the first augmentation is the original one.
                #   We do not use the action_batch from earlier since that action was sampled from the distribution.
                #   However, the symmetry loss is computed using the mean of the distribution.
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"], obs_type="policy"
                )

                # compute the loss (we skip the first augmentation as it is the original one)
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:], actions_mean_symm_batch.detach()[original_batch_size:]
                )
                # add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # Random Network Distillation loss
            if self.rnd:
                # predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                # compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            # Compute the gradients
            # -- For PPO
            self.optimizer.zero_grad()
            loss.backward()
            # -- For RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()  # type: ignore
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients
            # -- For PPO
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            # -- For RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # Store the losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            mean_l2c2_actor_loss += loss_a_dis.item()
            mean_l2c2_critic_loss += loss_c_dis.item()
            # mean_mirror_loss += mirror_loss.item()
            # -- RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # -- Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()
            # -- Encoder loss
            if mean_encoder_loss is not None:
                mean_encoder_loss += encoder_loss.item()
            if mean_predict_encoder_loss is not None:
                mean_predict_encoder_loss += predict_encoder_loss.item()
            if mean_height_scan_recon_loss is not None:
                mean_height_scan_recon_loss += height_scan_recon_loss.item()
            if mean_feet_height_recon_loss is not None:
                mean_feet_height_recon_loss += feet_height_recon_loss.item()
            # -- Vae loss
            if mean_vae_loss is not None:
                mean_vae_loss += vae_loss.item()
            if mean_latent_loss is not None:
                mean_latent_loss += latent_loss.item()
            # -- DreamWaq loss
            if mean_dreamwaq_vel_loss is not None:
                mean_dreamwaq_vel_loss += dreamwaq_vel_loss.item()
            if mean_dreamwaq_vae_loss is not None:
                mean_dreamwaq_vae_loss += dreamwaq_vae_loss.item()
            if mean_lidar_recon_aux_loss is not None and lidar_recon_aux_loss is not None:
                mean_lidar_recon_aux_loss += float(lidar_recon_aux_loss.detach().item())

        # -- For PPO
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        mean_l2c2_actor_loss /= num_updates
        mean_l2c2_critic_loss /= num_updates
        # mean_mirror_loss /= num_updates
        # -- For RND
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        # -- For Symmetry
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates
        # -- For Encoder
        if mean_encoder_loss is not None:
            mean_encoder_loss /= num_updates
        if mean_predict_encoder_loss is not None:
            mean_predict_encoder_loss /= num_updates
        if mean_height_scan_recon_loss is not None:
            mean_height_scan_recon_loss /= num_updates
        if mean_feet_height_recon_loss is not None:
            mean_feet_height_recon_loss /= num_updates
        # -- For VAE
        if mean_vae_loss is not None:
            mean_vae_loss /= num_updates
        if mean_latent_loss is not None:
            mean_latent_loss /= num_updates
        # -- For DreamWaq
        if mean_dreamwaq_vel_loss is not None:
            mean_dreamwaq_vel_loss /= num_updates
        if mean_dreamwaq_vae_loss is not None:
            mean_dreamwaq_vae_loss /= num_updates
        if mean_lidar_recon_aux_loss is not None:
            mean_lidar_recon_aux_loss /= num_updates
        visual_metrics = self._update_visual_reconstructor()
        # -- Clear the storage
        self.storage.clear()

        # construct the loss dictionary
        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "l2c2_actor": mean_l2c2_actor_loss,
            "l2c2_critic": mean_l2c2_critic_loss,
            # "mirror": mean_mirror_loss
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss
        if mean_encoder_loss is not None:
            loss_dict["encoder"] = mean_encoder_loss
            loss_dict["predictor"] = mean_predict_encoder_loss
            if mean_height_scan_recon_loss is not None:
                loss_dict["height_scan_recon"] = mean_height_scan_recon_loss
            if mean_feet_height_recon_loss is not None:
                loss_dict["feet_height_recon"] = mean_feet_height_recon_loss
        if mean_vae_loss is not None:
            loss_dict["vae"] = mean_vae_loss
            loss_dict["latent"] = mean_latent_loss
        if mean_dreamwaq_vel_loss is not None:
            loss_dict["dreamwaq_vel"] = mean_dreamwaq_vel_loss
        if mean_dreamwaq_vae_loss is not None:
            loss_dict["dreamwaq_vae"] = mean_dreamwaq_vae_loss
        if mean_lidar_recon_aux_loss is not None:
            loss_dict["lidar_recon"] = mean_lidar_recon_aux_loss
        if visual_metrics is not None:
            loss_dict.update(visual_metrics)

        return loss_dict

    """
    Helper functions
    """

    def broadcast_parameters(self):
        """Broadcast model parameters to all GPUs."""
        # obtain the model parameters on current GPU
        model_params = [self.policy.state_dict()]
        if self.rnd:
            model_params.append(self.rnd.predictor.state_dict())
        # broadcast the model parameters
        torch.distributed.broadcast_object_list(model_params, src=0)
        # load the model parameters on all GPUs from source GPU
        self.policy.load_state_dict(model_params[0])
        if self.rnd:
            self.rnd.predictor.load_state_dict(model_params[1])

    def reduce_parameters(self):
        """Collect gradients from all GPUs and average them.

        This function is called after the backward pass to synchronize the gradients across all GPUs.
        """
        # Create a tensor to store the gradients
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        if self.rnd:
            grads += [param.grad.view(-1) for param in self.rnd.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)

        # Average the gradients across all GPUs
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size

        # Get all parameters
        all_params = self.policy.parameters()
        if self.rnd:
            all_params = chain(all_params, self.rnd.parameters())

        # Update the gradients for all parameters with the reduced gradients
        offset = 0
        for param in all_params:
            if param.grad is not None:
                numel = param.numel()
                # copy data back from shared buffer
                param.grad.data.copy_(all_grads[offset: offset + numel].view_as(param.grad.data))
                # update the offset for the next parameter
                offset += numel
