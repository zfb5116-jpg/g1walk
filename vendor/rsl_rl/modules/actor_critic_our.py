import torch
from pathlib import Path
from torch import nn
from torch.distributions import Normal

from rsl_rl.modules.actor_critic import ActorCritic
from rsl_rl.modules.encoder_actor import (
    CMD_DIM,
    PAPER_BODY_HEIGHT_SCAN_DIM,
    PAPER_LIDAR_CHANNELS,
    PAPER_LIDAR_FRAMES,
    PAPER_LIDAR_N_AZ,
    PROPRIO_HIST_DIM,
    EncoderActor,
    get_cur_obs,
    infer_critic_height_scan_layout,
    recon_proprio,
    split_policy_lidar,
    _split_extero_tail,
)
from rsl_rl.networks import MLP, VAEEncoder, VAEDecoder
from rsl_rl.networks.lidar_terrain_reconstructor import LidarTerrainReconstructor


class ActorCriticOur(ActorCritic):
    is_recurrent = False

    def __init__(
            self,
            num_actor_obs,
            num_critic_obs,
            num_actions,
            actor_hidden_dims: list[int] = (256, 256, 256),
            critic_hidden_dims: list[int] = (256, 256, 256),
            activation="elu",
            init_noise_std=1.0,
            noise_std_type: str = "scalar",
            add_encoder=True,
            add_vae=True,
            num_latent=32,
            height_scan_latent_dim=32,
            height_scan_encoder_hidden_dims=None,
            fusion_latent_dim=64,
            feet_height_latent_dim=16,
            feet_height_encoder_hidden_dims=None,
            use_feet_height_encoder=False,
            use_lidar_recon_hb: bool = False,
            lidar_recon_ckpt: str | None = None,
            freeze_lidar_recon: bool = True,
            lidar_recon_loss_coef: float = 0.1,
            **kwargs,
    ):
        if kwargs:
            print(
                "ActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__(
            num_actor_obs,
            num_critic_obs,
            num_actions,
            actor_hidden_dims,
            critic_hidden_dims,
            activation,
            init_noise_std,
            noise_std_type
        )
        activation_name = activation

        mlp_input_dim_a = num_actor_obs
        mlp_input_dim_c = num_critic_obs
        self.add_encoder = add_encoder
        self.add_vae = add_vae
        self.use_lidar_recon_hb = bool(use_lidar_recon_hb)
        self.freeze_lidar_recon = bool(freeze_lidar_recon)
        self.lidar_recon_loss_coef = float(lidar_recon_loss_coef)
        # PPO update re-calls act() on shuffled batches — must not re-bake / touch GRU
        # unless we explicitly re-bake with grad (trainable reconstructor).
        self._lidar_bake_on_act = True
        self._lidar_gru_hidden: torch.Tensor | None = None
        self.lidar_reconstructor: LidarTerrainReconstructor | None = None

        # H^b dim only (strip optional depth/lidar tails) — needed for z^b decoder layout.
        remaining = max(0, num_actor_obs - CMD_DIM - PROPRIO_HIST_DIM)
        policy_hb_dim, _, _ = _split_extero_tail(remaining)
        body_frame_dim, critic_body_total, feet_dim = infer_critic_height_scan_layout(
            num_critic_obs, policy_hb_dim
        )
        if use_feet_height_encoder is None:
            use_feet = feet_dim > 0
        else:
            use_feet = bool(use_feet_height_encoder)

        # policy
        if self.add_encoder:
            self.actor: EncoderActor | nn.Module = EncoderActor(
                num_actor_obs,
                num_actions,
                velocity_encoder_hidden_dims=[64, 32],
                contact_encoder_hidden_dims=[256, 128, 64],
                predict_encoder_hidden_dims=[256, 128, 64],
                low_level_net_hidden_dims=actor_hidden_dims,
                activation=activation_name,
                num_latent=num_latent,
                height_scan_latent_dim=height_scan_latent_dim,
                height_scan_encoder_hidden_dims=height_scan_encoder_hidden_dims,
                fusion_latent_dim=fusion_latent_dim,
                feet_height_latent_dim=feet_height_latent_dim,
                feet_height_encoder_hidden_dims=feet_height_encoder_hidden_dims,
                use_feet_height_encoder=use_feet,
            )
            self.predict_decoder: MLP = MLP(
                num_latent,
                45,
                [64, 128, 256],
                activation=activation_name
            )
            self.critic_height_scan_dim = body_frame_dim
            self.critic_body_height_scan_total_dim = critic_body_total
            self.critic_feet_height_scan_dim = feet_dim
            if self.actor.use_height_scan_encoder and body_frame_dim > 0:
                self.height_scan_decoder: MLP | None = MLP(
                    height_scan_latent_dim,
                    self.critic_height_scan_dim,
                    [64, 128, 256],
                    activation=activation_name,
                )
            else:
                self.height_scan_decoder = None
            if self.actor.use_feet_height_encoder and feet_dim > 0:
                self.feet_height_decoder: MLP | None = MLP(
                    self.actor.feet_height_latent_dim,
                    feet_dim,
                    [64, 128, 256],
                    activation=activation_name,
                )
            else:
                self.feet_height_decoder = None
        else:
            self.critic_height_scan_dim = 0
            self.critic_body_height_scan_total_dim = 0
            self.critic_feet_height_scan_dim = 0
            self.height_scan_decoder = None
            self.feet_height_decoder = None
            self.actor: MLP = MLP(
                mlp_input_dim_a,
                num_actions,
                actor_hidden_dims,
                activation=activation_name,
            )

        # value function
        self.critic: MLP = MLP(
            mlp_input_dim_c,
            1,
            critic_hidden_dims,
            activation=activation_name,
        )
        if self.add_vae:
            self.critic_vae_encoder = VAEEncoder(
                57,
                num_latent,
                (256, 128),
                activation_name
            )
            self.critic_vae_decoder = VAEDecoder(
                57,
                num_latent,
                (128, 256),
                activation_name
            )

        print(f"Actor MLP: {self.actor}")
        if getattr(self, "height_scan_decoder", None) is not None:
            print(f"Body Height Scan Decoder (z^b -> Ĥ^b/H^b): {self.height_scan_decoder}")
        if getattr(self, "feet_height_decoder", None) is not None:
            print(
                f"Feet Height Scan Decoder (z^f -> H^f, dim={self.critic_feet_height_scan_dim}): "
                f"{self.feet_height_decoder}"
            )
        print(f"Critic MLP: {self.critic}")
        print(f"Critic VAE MLP: {self.critic_vae_encoder}")
        print(f"Critic VAE MLP: {self.critic_vae_decoder}")

        # Action noise
        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        # Action distribution (populated in update_distribution)
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args(False)

        if self.use_lidar_recon_hb:
            self._init_lidar_reconstructor(lidar_recon_ckpt)

    def _init_lidar_reconstructor(self, ckpt: str | None) -> None:
        path = Path(ckpt) if ckpt else Path("logs/rsl_rl/yu_lidar_reconstructor/lidar_reconstructor_phase1.pt")
        if not path.is_file():
            raise FileNotFoundError(
                f"use_lidar_recon_hb=True but lidar reconstructor ckpt not found: {path}"
            )
        blob = torch.load(path, map_location="cpu", weights_only=False)
        n_ch = int(blob.get("n_ch", PAPER_LIDAR_CHANNELS))
        n_az = int(blob.get("n_az", PAPER_LIDAR_N_AZ))
        n_frames = int(blob.get("n_frames", PAPER_LIDAR_FRAMES))
        if n_frames != PAPER_LIDAR_FRAMES or n_az != PAPER_LIDAR_N_AZ or n_ch != PAPER_LIDAR_CHANNELS:
            raise RuntimeError(
                f"lidar reconstructor ckpt is {n_frames}×{n_ch}×{n_az}, "
                f"but the current lidar frame is {PAPER_LIDAR_CHANNELS}×{PAPER_LIDAR_N_AZ} "
                f"with {PAPER_LIDAR_FRAMES} stacked frames. "
                "Retrain the reconstructor."
            )
        gru_delay_steps = int(blob.get("gru_delay_steps", 0))
        sd = blob["model_state_dict"]
        w0 = sd.get("proprio_encoder.0.weight")
        proprio_dim = int(blob.get("proprio_dim", w0.shape[-1] if w0 is not None else 45))
        recon = LidarTerrainReconstructor(
            n_ch=n_ch,
            n_az=n_az,
            n_frames=n_frames,
            use_refine=True,
            proprio_dim=proprio_dim,
            gru_delay_steps=gru_delay_steps,
        )
        recon.load_state_dict(sd, strict=True)
        if self.freeze_lidar_recon:
            recon.eval()
            for p in recon.parameters():
                p.requires_grad_(False)
            mode = "Frozen"
        else:
            recon.train()
            for p in recon.parameters():
                p.requires_grad_(True)
            mode = "Trainable"
        self.lidar_reconstructor = recon
        if getattr(self, "actor", None) is not None and getattr(self.actor, "lidar_history_dim", 0) <= 0:
            print(
                "[WARN] use_lidar_recon_hb=True but policy obs has no lidar tail "
                "(set YU_LIDAR=1; auto skips lidar when num_envs>256).",
                flush=True,
            )
        print(
            f"[INFO] {mode} LidarTerrainReconstructor → Actor Ĥ^b  "
            f"({n_frames}×{n_ch}×{n_az}, proprio={proprio_dim}, gru_Δ={gru_delay_steps}) from {path}  "
            f"recon_loss_coef={self.lidar_recon_loss_coef}",
            flush=True,
        )

    def _lidar_recon_proprio(self, obs: torch.Tensor) -> torch.Tensor:
        """cur obs (+ policy hat_v when the reconstructor was trained with it)."""
        recon = self.lidar_reconstructor
        assert recon is not None
        in_dim = int(getattr(recon, "proprio_dim", recon.proprio_encoder[0].in_features))
        hat_v = None
        if in_dim > get_cur_obs(obs).shape[-1]:
            hat_v = self.actor.encode_base_vel(obs).detach()
        return recon_proprio(obs, hat_v, in_dim)

    def _bake_lidar_hb_inplace(self, obs: torch.Tensor) -> torch.Tensor:
        """Replace policy H^b with Ĥ^refined in-place (no grad; keeps GRU across rollouts)."""
        if self.lidar_reconstructor is None:
            return obs
        _, scan, mask = split_policy_lidar(obs)
        if scan is None or mask is None:
            raise RuntimeError(
                "use_lidar_recon_hb=True but lidar range/mask missing from policy obs "
                "(enable with YU_LIDAR=1)."
            )
        recon = self.lidar_reconstructor
        if next(recon.parameters()).device != obs.device:
            recon.to(obs.device)
        with torch.no_grad():
            h_hat, hidden = recon.predict(
                scan, mask, self._lidar_recon_proprio(obs), self._lidar_gru_hidden
            )
            self._lidar_gru_hidden = hidden.detach()
        start = CMD_DIM + PROPRIO_HIST_DIM
        end = start + PAPER_BODY_HEIGHT_SCAN_DIM
        if obs.shape[-1] < end:
            raise RuntimeError(f"policy obs dim {obs.shape[-1]} too short for H^b bake (need ≥{end})")
        obs[:, start:end] = h_hat.to(dtype=obs.dtype)
        return obs

    def bake_lidar_hb_with_grad(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Re-bake Ĥ from lidar with grad (no GRU). Returns ``(obs_with_ĥ, ĥ)``."""
        if self.lidar_reconstructor is None:
            raise RuntimeError("lidar reconstructor not initialized")
        _, scan, mask = split_policy_lidar(obs)
        if scan is None or mask is None:
            raise RuntimeError("lidar range/mask missing from policy obs")
        recon = self.lidar_reconstructor
        if next(recon.parameters()).device != obs.device:
            recon.to(obs.device)
        h_rough, h_hat, _ = recon(scan, mask, self._lidar_recon_proprio(obs), hidden=None)
        del h_rough
        start = CMD_DIM + PROPRIO_HIST_DIM
        end = start + PAPER_BODY_HEIGHT_SCAN_DIM
        obs_out = torch.cat([obs[:, :start], h_hat.to(dtype=obs.dtype), obs[:, end:]], dim=-1)
        return obs_out, h_hat

    def reset(self, dones=None):
        if dones is None:
            return
        done = dones.bool().view(-1)
        if not done.any():
            return
        done_ids = done.nonzero(as_tuple=False).squeeze(-1)
        if self.lidar_reconstructor is not None:
            self.lidar_reconstructor.reset_temporal_state(done_ids)
        if self._lidar_gru_hidden is not None:
            self._lidar_gru_hidden = self._lidar_gru_hidden.clone()
            self._lidar_gru_hidden[:, done] = 0.0

    def act(self, observations, **kwargs):
        if self.use_lidar_recon_hb and self._lidar_bake_on_act:
            self._bake_lidar_hb_inplace(observations)
        return super().act(observations, **kwargs)

    def act_inference(self, observations):
        if self.use_lidar_recon_hb and self._lidar_bake_on_act:
            self._bake_lidar_hb_inplace(observations)
        return super().act_inference(observations)

    def load_state_dict(self, state_dict, strict=True):
        """Load weights; skip tensors whose shapes changed (e.g. denser height_scan).

        Returns False when any parameter shape mismatched so the runner does not restore
        the optimizer / iteration (treat as finetune init, not full resume).
        """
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
            preview = ", ".join(f"{k} ({why})" for k, why in shape_mismatched[:8])
            more = f" ... (+{len(shape_mismatched) - 8} more)" if len(shape_mismatched) > 8 else ""
            print(
                f"[INFO] Partial load: skipped {len(shape_mismatched)} shape-mismatched keys: "
                f"{preview}{more}"
            )
            print("[INFO] Optimizer / iteration will not be restored (finetune from matched weights).")
            return False
        return True
