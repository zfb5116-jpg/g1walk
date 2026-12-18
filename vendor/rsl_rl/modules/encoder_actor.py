import math

import torch
import torch.nn as nn

from rsl_rl.networks import MLP

# Policy observation layout (order matches ObservationsCfg.PolicyCfg)
CMD_DIM = 3
PROPRIO_HIST_DIM = 420  # ang_vel, gravity, joint_pos, joint_vel, last_action (each x10)
CUR_OBS_DIM = 45
# Lidar reconstructor proprio: current-frame obs + policy hat_v (velocity_encoder).
RECON_PROPRIO_DIM = CUR_OBS_DIM + 3
# Legacy default height-scan history length (Rough uses 10; Yu TerProg H^b is 1 frame).
HEIGHT_SCAN_HISTORY_LEN = 10
# Paper body H^b single frame (33×17). Optional depth history may follow in the policy vector.
PAPER_BODY_HEIGHT_SCAN_DIM = 561
# START / Yu depth: delayed pair [d(t−2s) | d(t)], each 60×60 (reconstructor input; ignored by Actor).
PAPER_DEPTH_FRAME_DIM = 60 * 60
PAPER_DEPTH_PAIR_DIM = PAPER_DEPTH_FRAME_DIM * 2
# Yu lidar recon: 4 full frames, 16 ch × 1.6° × 360° (wrap drops last az).
# Must match Isaac Lab.
PAPER_LIDAR_CHANNELS = 16
PAPER_LIDAR_HORIZONTAL_FOV = (-180.0, 180.0)
PAPER_LIDAR_HORIZONTAL_RES = 1.6
PAPER_LIDAR_FRAMES = 4
PAPER_LIDAR_AZ_STRIDE = 1
_PAPER_LIDAR_N_AZ = math.ceil(
    (PAPER_LIDAR_HORIZONTAL_FOV[1] - PAPER_LIDAR_HORIZONTAL_FOV[0]) / PAPER_LIDAR_HORIZONTAL_RES
)
if abs(abs(PAPER_LIDAR_HORIZONTAL_FOV[0] - PAPER_LIDAR_HORIZONTAL_FOV[1]) - 360.0) < 1e-6:
    _PAPER_LIDAR_N_AZ -= 1
PAPER_LIDAR_N_AZ = int(_PAPER_LIDAR_N_AZ)
if PAPER_LIDAR_N_AZ % PAPER_LIDAR_AZ_STRIDE != 0:
    raise ValueError(
        f"lidar azimuth {PAPER_LIDAR_N_AZ} is not divisible by stride {PAPER_LIDAR_AZ_STRIDE}"
    )
PAPER_LIDAR_OBS_N_AZ = PAPER_LIDAR_N_AZ // PAPER_LIDAR_AZ_STRIDE
PAPER_LIDAR_HIST_DIM = PAPER_LIDAR_CHANNELS * PAPER_LIDAR_OBS_N_AZ
PAPER_LIDAR_NOW_DIM = PAPER_LIDAR_CHANNELS * PAPER_LIDAR_N_AZ
# Range stack: FRAMES full images, each CHANNELS × N_AZ.
PAPER_LIDAR_RANGE_DIM = (PAPER_LIDAR_FRAMES - 1) * PAPER_LIDAR_HIST_DIM + PAPER_LIDAR_NOW_DIM
# Two obs terms (range stack + mask stack).
PAPER_LIDAR_PAIR_DIM = PAPER_LIDAR_RANGE_DIM * 2

# Critic observation layout tail (order matches ObservationsCfg.CriticCfg)
CRITIC_HEIGHT_SCAN_START = 166
# Default Rough grid 17×11 = 187. Paper body map 33×17 = 561 (current frame only).
# Infer frame dim via get_height_scan_frame_dim (do not assume 187).
CRITIC_HEIGHT_SCAN_DIM = 187
# Paper foot maps: 4 × (0.2 m / 0.05 m)^2 = 4 × 25 = 100.
CRITIC_FEET_HEIGHT_SCAN_DIM = 100


def get_proprio_history(obs: torch.Tensor) -> torch.Tensor:
    """Proprioceptive history without velocity commands or height scan."""
    return obs[:, CMD_DIM : CMD_DIM + PROPRIO_HIST_DIM]


def get_height_scan_history(obs: torch.Tensor, height_scan_history_dim: int) -> torch.Tensor | None:
    if height_scan_history_dim <= 0:
        return None
    start = CMD_DIM + PROPRIO_HIST_DIM
    return obs[:, start : start + height_scan_history_dim]


def get_depth_history(obs: torch.Tensor, depth_history_dim: int) -> torch.Tensor | None:
    """Policy depth tail after H^b (Phase-0 / Phase-1 reconstructor input)."""
    if depth_history_dim <= 0:
        return None
    # Layout: [cmd+proprio | H^b | depth]
    start = CMD_DIM + PROPRIO_HIST_DIM + PAPER_BODY_HEIGHT_SCAN_DIM
    return obs[:, start : start + depth_history_dim]


def split_policy_extero(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return ``(H^b flat, depth flat or None)`` from a policy observation batch."""
    remaining = obs.shape[-1] - CMD_DIM - PROPRIO_HIST_DIM
    hb_dim, depth_dim, _lidar_dim = _split_extero_tail(remaining)
    start = CMD_DIM + PROPRIO_HIST_DIM
    hb = obs[:, start : start + hb_dim]
    depth = None if depth_dim <= 0 else obs[:, start + hb_dim : start + hb_dim + depth_dim]
    return hb, depth


def split_policy_lidar(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Return ``(H^b, lidar_range stack, lidar_mask stack)``; lidar None if absent.

    Range/mask flats are ``[t−1.5s | … | t]`` (``FRAMES × n_ch × obs_n_az`` each).
    """
    remaining = obs.shape[-1] - CMD_DIM - PROPRIO_HIST_DIM
    hb_dim, depth_dim, lidar_dim = _split_extero_tail(remaining)
    start = CMD_DIM + PROPRIO_HIST_DIM
    hb = obs[:, start : start + hb_dim]
    if lidar_dim <= 0:
        return hb, None, None
    lidar_start = start + hb_dim + depth_dim
    lidar = obs[:, lidar_start : lidar_start + lidar_dim]
    half = lidar_dim // 2
    return hb, lidar[:, :half], lidar[:, half:]


def get_height_scan_frame_dim(height_scan_history_dim: int) -> int:
    """Infer single-frame scan/depth dim from stacked history.

    Try longer history lengths first so Rough ``187×10`` is not read as ``935×2``.
    Do **not** special-case dim 187 before that — legacy stacked body maps
    ``561×2=1122`` are divisible by 187 and would be misread.
    """
    if height_scan_history_dim <= 0:
        return 0
    for hist_len in (10, 5, 2, 1):
        if height_scan_history_dim % hist_len == 0:
            return height_scan_history_dim // hist_len
    raise ValueError(f"Cannot infer frame dim from height_scan history dim {height_scan_history_dim}")


def _split_extero_tail(remaining: int) -> tuple[int, int, int]:
    """Split policy extero tail into ``(H^b hist, depth hist, lidar pair)``.

    Layout: ``[H^b | optional depth | optional lidar_range+mask]``.
    Depth and lidar are **not** fed to the body MLP encoder.
    """
    if remaining <= 0:
        return 0, 0, 0
    if remaining >= PAPER_BODY_HEIGHT_SCAN_DIM:
        tail = remaining - PAPER_BODY_HEIGHT_SCAN_DIM
        lidar = 0
        depth = tail
        if tail >= PAPER_LIDAR_PAIR_DIM:
            maybe_depth = tail - PAPER_LIDAR_PAIR_DIM
            if maybe_depth == 0 or (maybe_depth % PAPER_DEPTH_FRAME_DIM == 0):
                depth = maybe_depth
                lidar = PAPER_LIDAR_PAIR_DIM
        if lidar > 0 or depth == 0 or (depth % PAPER_DEPTH_FRAME_DIM == 0):
            return PAPER_BODY_HEIGHT_SCAN_DIM, depth, lidar
    # Stacked paper H^b only (e.g. 561×2), or Rough / other layouts.
    return remaining, 0, 0


def infer_critic_height_scan_layout(
    num_critic_obs: int,
    policy_height_scan_history_dim: int,
) -> tuple[int, int, int]:
    """Infer critic ``H^b`` / ``H^f`` layout after ``CRITIC_HEIGHT_SCAN_START``.

    Returns
    -------
    body_frame_dim
        Single-frame body heightmap size (decoder target for ``z^b``).
    critic_body_total_dim
        Full critic ``height_scanner`` term size (may include history).
    feet_dim
        Critic ``feet_height_scanner`` size (0 if absent, e.g. Rough).
    """
    if policy_height_scan_history_dim <= 0 or num_critic_obs <= CRITIC_HEIGHT_SCAN_START:
        return 0, 0, 0
    body_frame_dim = get_height_scan_frame_dim(policy_height_scan_history_dim)
    hist_len = policy_height_scan_history_dim // body_frame_dim
    tail = num_critic_obs - CRITIC_HEIGHT_SCAN_START
    # Prefer matching policy history length when critic also stacks frames (Yu).
    if tail >= body_frame_dim * hist_len:
        critic_body_total_dim = body_frame_dim * hist_len
    elif tail >= body_frame_dim:
        critic_body_total_dim = body_frame_dim
    else:
        return 0, 0, 0
    feet_dim = max(0, tail - critic_body_total_dim)
    return body_frame_dim, critic_body_total_dim, feet_dim


def get_cur_obs(obs: torch.Tensor) -> torch.Tensor:
    cmd = obs[:, 0:3]
    ang_vel = obs[:, 30:33]
    projected_gravity = obs[:, 60:63]
    joint_pos_rel = obs[:, 171:183]
    joint_vel_rel = obs[:, 291:303]
    action = obs[:, 411:423]
    return torch.cat([cmd, ang_vel, projected_gravity, joint_pos_rel, joint_vel_rel, action], dim=-1)


def recon_proprio(
    obs: torch.Tensor,
    hat_v: torch.Tensor | None = None,
    in_dim: int | None = None,
) -> torch.Tensor:
    """Current-frame proprio, optionally concatenated with policy hat_v.

    Old reconstructors (``in_dim=45``) drop hat_v; new ones (48) keep it.
    """
    cur = get_cur_obs(obs)
    out = cur if hat_v is None else torch.cat([cur, hat_v], dim=-1)
    if in_dim is None:
        return out
    if out.shape[-1] < int(in_dim):
        pad = out.new_zeros(out.shape[0], int(in_dim) - out.shape[-1])
        out = torch.cat([out, pad], dim=-1)
    return out[..., : int(in_dim)]


class EncoderActor(nn.Module):
    """Proprio encoders + body/feet heightmap encodings.

    ``o_t`` and ``z^b`` both enter fusion and the low-level Actor (with grad).
    Velocity / contact / predict codes are detached before fusion / Actor.
    """

    def __init__(
        self,
        num_actor_obs,
        num_actions,
        velocity_encoder_hidden_dims: list[int],
        contact_encoder_hidden_dims: list[int],
        predict_encoder_hidden_dims: list[int],
        low_level_net_hidden_dims: list[int],
        activation="elu",
        num_latent=32,
        num_v=3,
        height_scan_encoder_hidden_dims: list[int] | None = None,
        height_scan_latent_dim: int | None = None,
        fusion_latent_dim: int | None = None,
        feet_height_latent_dim: int | None = None,
        feet_height_encoder_hidden_dims: list[int] | None = None,
        use_feet_height_encoder: bool = False,
    ):
        super().__init__()
        self.input_dim = num_actor_obs
        self.num_latent = num_latent
        self.num_v = num_v
        self.fusion_latent_dim = fusion_latent_dim or num_latent

        self.cmd_dim = CMD_DIM
        self.proprio_hist_dim = PROPRIO_HIST_DIM
        self.proprio_hist_end = CMD_DIM + PROPRIO_HIST_DIM
        # Extero tail = [H^b hist | optional depth | optional lidar]. Actor only encodes H^b.
        remaining = max(0, num_actor_obs - CMD_DIM - PROPRIO_HIST_DIM)
        self.height_scan_history_dim, self.depth_history_dim, self.lidar_history_dim = _split_extero_tail(remaining)
        self.use_height_scan_encoder = self.height_scan_history_dim > 0
        # ``z^b``: encode policy body heightmap history.
        self.height_scan_latent_dim = height_scan_latent_dim or num_latent
        # ``z^f``: estimate foot-local maps from proprio + body map (no raw H^f to Actor).
        self.use_feet_height_encoder = bool(use_feet_height_encoder and self.use_height_scan_encoder)
        self.feet_height_latent_dim = feet_height_latent_dim or (num_latent if self.use_feet_height_encoder else 0)
        if height_scan_encoder_hidden_dims is None:
            height_scan_encoder_hidden_dims = [256, 128, 64]
        if feet_height_encoder_hidden_dims is None:
            feet_height_encoder_hidden_dims = [256, 128, 64]

        self.velocity_encoder: MLP = MLP(
            PROPRIO_HIST_DIM,
            num_v,
            velocity_encoder_hidden_dims,
            activation,
        )
        self.contact_encoder: MLP = MLP(
            PROPRIO_HIST_DIM,
            num_latent,
            contact_encoder_hidden_dims,
            activation,
        )
        self.predict_encoder: MLP = MLP(
            PROPRIO_HIST_DIM,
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
            feet_in_dim = PROPRIO_HIST_DIM + self.height_scan_history_dim
            self.feet_height_encoder: MLP | None = MLP(
                feet_in_dim,
                self.feet_height_latent_dim,
                feet_height_encoder_hidden_dims,
                activation,
            )
        else:
            self.feet_height_encoder = None

        # Fusion: cur + v + h_c + h_p (+ z^b) (+ z^f) → p
        # Actor: cur + v + p (+ z^b)  — z^b same path as o_t (not detached).
        fusion_input_dim = CUR_OBS_DIM + num_v + num_latent * 2
        low_level_input_dim = CUR_OBS_DIM + num_v + self.fusion_latent_dim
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

    def _get_cur_obs(self, obs: torch.Tensor) -> torch.Tensor:
        cmd = obs[:, 0:3]
        ang_vel = obs[:, 30:33]
        projected_gravity = obs[:, 60:63]
        joint_pos_rel = obs[:, 171:183]
        joint_vel_rel = obs[:, 291:303]
        action = obs[:, 411:423]
        return torch.cat([cmd, ang_vel, projected_gravity, joint_pos_rel, joint_vel_rel, action], dim=-1)

    def encode_base_vel(self, obs: torch.Tensor) -> torch.Tensor:
        """Policy hat_v from 10-step proprio history (same as Actor fusion)."""
        return self.velocity_encoder(self._get_proprio_history(obs))

    def encode_height_scan(self, obs: torch.Tensor) -> torch.Tensor | None:
        """Body heightmap encoding ``z^b``."""
        if not self.use_height_scan_encoder or self.height_scan_encoder is None:
            return None
        return self.height_scan_encoder(self._get_height_scan_history(obs))

    def encode_feet_height(self, obs: torch.Tensor) -> torch.Tensor | None:
        """Foot heightmap encoding ``z^f`` from proprio history + body map."""
        if not self.use_feet_height_encoder or self.feet_height_encoder is None:
            return None
        proprio = self._get_proprio_history(obs)
        body_map = self._get_height_scan_history(obs)
        return self.feet_height_encoder(torch.cat([proprio, body_map], dim=-1))

    def _fusion_map_latents(self, obs: torch.Tensor, z_b: torch.Tensor | None) -> list[torch.Tensor]:
        """Map codes for fusion. ``z^b`` keeps grad (like ``o_t``); ``z^f`` stays detached."""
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

    def _encode_z_b(self, obs: torch.Tensor) -> torch.Tensor | None:
        return self.encode_height_scan(obs)

    def forward(self, obs):
        proprio_history = self._get_proprio_history(obs)
        v = self.velocity_encoder(proprio_history)
        h_c = self.contact_encoder(proprio_history)
        h_p = self.predict_encoder(proprio_history)
        z_b = self._encode_z_b(obs)
        p = self.fusion_encoder(self._build_fusion_input(obs, v, h_c, h_p, z_b))
        return self.low_level_net(self._build_action_input(obs, v, p, z_b))

    def calc_latent(self, obs):
        proprio_history = self._get_proprio_history(obs)
        v = self.velocity_encoder(proprio_history)
        h_c = self.contact_encoder(proprio_history)
        h_p = self.predict_encoder(proprio_history)
        z_b = self._encode_z_b(obs)
        p = self.fusion_encoder(self._build_fusion_input(obs, v, h_c, h_p, z_b))
        return v, h_c, h_p, p
