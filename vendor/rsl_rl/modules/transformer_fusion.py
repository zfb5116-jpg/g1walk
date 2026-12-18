"""跨模态空间-时间 Transformer 融合模块。

将 10 帧本体历史与 10 帧高度扫描历史 token 化后，用 TransformerEncoder
做空间-时间自注意力融合，输出固定维度的融合潜变量 p，用于替换
``EncoderActor`` 中的 ``fusion_encoder`` MLP。

高度扫描布局说明（见 IsaacLab ``patterns.py`` 的 ``grid_pattern``）：
    GridPatternCfg(resolution=0.1, size=[1.6, 1.0]), ordering="xy" 默认
    -> torch.meshgrid(x, y, indexing="xy")，grid_x 形状 (11, 17)，flatten 行优先
    -> 每帧 187 维需 reshape 为 (11, 17)：rows=y=11（侧向）、cols=x=17（前向）。
"""

from typing import Optional

import torch
import torch.nn as nn

# 高度扫描网格布局（仅作文档；JIT 方法内改用 self._grid_rows/_grid_cols 实例属性）
HEIGHT_GRID_ROWS = 11  # y 方向（侧向，11 个 cell = 1.0 m）
HEIGHT_GRID_COLS = 17  # x 方向（前向，17 个 cell = 1.6 m）
HEIGHT_FRAME_DIM = HEIGHT_GRID_ROWS * HEIGHT_GRID_COLS  # 187


class TransformerFusion(nn.Module):
    """空间-时间 Transformer 融合层。

    Args:
        num_latent: 融合输出潜变量维度（保持与 MLP 版 fusion_encoder 输出一致）。
        d_embed: token 嵌入维度。
        n_heads: 注意力头数（须整除 d_embed）。
        num_fusion_layers: TransformerEncoder 层数。
        dim_ff: FFN 隐藏层维度。
        fusion_dropout: dropout 概率。
        height_patch_size: 高度图空间分块边长（单位：cell 数）。
        has_height_scan: 是否有高度扫描历史（无则仅本体时间 token）。
        proprio_frame_dim: 单帧本体观测维度（42 = 3+3+12+12+12）。
        num_frames: 历史帧数（与观测 history_length 一致，固定为 10）。
    """

    def __init__(
        self,
        num_latent: int = 32,
        d_embed: int = 64,
        n_heads: int = 4,
        num_fusion_layers: int = 2,
        dim_ff: int = 256,
        fusion_dropout: float = 0.1,
        height_patch_size: int = 3,
        has_height_scan: bool = True,
        proprio_frame_dim: int = 42,
        num_frames: int = 10,
        cur_obs_dim: int = 45,
    ):
        super().__init__()
        if d_embed % n_heads != 0:
            raise ValueError(f"d_embed ({d_embed}) 必须能被 n_heads ({n_heads}) 整除")

        # JIT 兼容：int/bool 属性必须显式类型注解；网格常量用实例属性（不用模块级全局）
        self.has_height_scan: bool = bool(has_height_scan)
        self.height_patch_size: int = int(height_patch_size)
        self.num_frames: int = int(num_frames)
        self._grid_rows: int = 11  # y 方向（侧向）
        self._grid_cols: int = 17  # x 方向（前向）

        # 本体历史时间 token 投影：单帧 42 维 -> d_embed（历史平均 token）
        self.proprio_proj = nn.Linear(proprio_frame_dim, d_embed)
        # 当前帧观测 token 投影：cur_obs 45 维 -> d_embed。
        # 让融合潜变量 p 能感知实时关节状态（否则 10 帧平均池化会稀释当前帧，
        # 策略无法区分四腿相位 → 学不出 trot 步态，见 pace 步态修复）。
        self.cur_state_proj = nn.Linear(cur_obs_dim, d_embed)

        # 高度图空间分块 token 投影：每个 patch（p*p 个 cell）-> d_embed。
        # 始终构建（即使 has_height_scan=False），保证 _tokenize_height 可被 JIT script。
        self.height_patch_embed = nn.Linear(height_patch_size * height_patch_size, d_embed)
        # pad 到 patch 边长的整数倍，避免丢弃边缘地形信息
        self.pad_h: int = -(-self._grid_rows // self.height_patch_size) * self.height_patch_size
        self.pad_w: int = -(-self._grid_cols // self.height_patch_size) * self.height_patch_size
        self.num_patches_per_frame: int = (self.pad_h // self.height_patch_size) * (self.pad_w // self.height_patch_size)
        if self.has_height_scan:
            self.num_height_tokens: int = self.num_patches_per_frame * self.num_frames
        else:
            # 无高度扫描：即使构建了 height_patch_embed（保证可 JIT script），token 数仍为 0
            self.num_height_tokens: int = 0

        # 本体 token：历史平均 1 个 + 当前帧 1 个（不再按 10 帧各自成 token，避免当前帧被稀释）
        self.num_proprio_tokens: int = 2
        self.num_tokens: int = self.num_height_tokens + self.num_proprio_tokens

        # 可学习位置编码（固定顺序：先高度 token，后本体 token），GPT 风格 N(0, 0.02) 初始化
        self.pos_embed = nn.Parameter(torch.randn(self.num_tokens, d_embed) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_embed,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=fusion_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-LN：RL 从近随机策略起步、无学习率 warmup，比 Post-LN 更稳定
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_fusion_layers)

        # 对所有 token 做 mean-pool 后投影到 num_latent，保持 low_level_net 输入维度不变
        self.pool_proj = nn.Linear(d_embed, num_latent)

        # 权重初始化：投影层 xavier_uniform + 零 bias（pos_embed 已按 N(0,0.02) 初始化）
        for m in (self.proprio_proj, self.cur_state_proj, self.height_patch_embed, self.pool_proj):
            if m is not None:
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def _tokenize_height(self, height_history: torch.Tensor) -> torch.Tensor:
        """高度历史 (N, 10*187) -> 空间-时间 token (N, 10*patches, d_embed)。"""
        N = height_history.shape[0]
        # (N, 10, 187) -> (N*10, 1, 11, 17)，再 pad 到 (pad_h, pad_w)
        grid = height_history.view(N, self.num_frames, self._grid_rows, self._grid_cols)
        grid = grid.reshape(N * self.num_frames, 1, self._grid_rows, self._grid_cols)
        grid = nn.functional.pad(
            grid,
            (0, self.pad_w - self._grid_cols, 0, self.pad_h - self._grid_rows),
            mode="constant",
            value=0.0,
        )
        # 非重叠分块: (N*10, 1, pad_h, pad_w) -> (N*10, p*p, num_patches)
        p = self.height_patch_size
        patches = nn.functional.unfold(grid, kernel_size=p, stride=p)
        patches = patches.transpose(1, 2)  # (N*10, num_patches, p*p)
        tokens = self.height_patch_embed(patches)  # (N*10, num_patches, d_embed)
        return tokens.view(N, self.num_height_tokens, -1)

    def _tokenize_proprio(self, proprio_history: torch.Tensor, cur_obs: torch.Tensor) -> torch.Tensor:
        """本体历史 + 当前帧 -> 2 个 token (N, 2, d_embed)。

        历史平均 token 保留时序信息；当前帧 token 让 p 感知实时关节状态
        （避免 10 帧平均池化稀释当前帧，导致学不出 trot 步态）。
        """
        N = proprio_history.shape[0]
        frames = proprio_history.view(N, self.num_frames, -1)  # (N, 10, 42)
        hist_token = self.proprio_proj(frames.mean(dim=1))    # (N, d_embed) 历史平均
        cur_token = self.cur_state_proj(cur_obs)              # (N, d_embed) 当前帧
        return torch.stack([hist_token, cur_token], dim=1)    # (N, 2, d_embed)

    def forward(
        self, height_history: Optional[torch.Tensor], proprio_history: torch.Tensor, cur_obs: torch.Tensor
    ) -> torch.Tensor:
        """空间-时间注意力融合。

        Args:
            height_history: (N, 10*187) 高度扫描历史；无高度扫描时传 None。
            proprio_history: (N, 10*42) 本体历史。
            cur_obs: (N, cur_obs_dim) 当前观测（含实时关节状态），单独成 token。

        Returns:
            (N, num_latent) 融合潜变量 p。
        """
        # JIT 兼容：用 `if height_history is not None` 收窄 Optional（比 assert 更可靠）
        tokens = []
        if height_history is not None:
            tokens.append(self._tokenize_height(height_history))
        tokens.append(self._tokenize_proprio(proprio_history, cur_obs))
        x = torch.cat(tokens, dim=1)  # (N, num_tokens, d_embed)

        x = x + self.pos_embed.unsqueeze(0)
        x = self.encoder(x)
        # 池化：本体 token（历史平均 + 当前帧）加权，高度 token 低权重。
        # 不用对所有 token 平均——那会把当前帧稀释到 1/N，使 p 无法感知实时关节状态
        # （pace 步态根因）。当前帧 token 是最后一个本体 token。
        if self.num_height_tokens > 0:
            # 前 num_height_tokens 个是高度 token，最后 2 个是本体 token
            height_part = x[:, : self.num_height_tokens].mean(dim=1)
            prop_part = x[:, self.num_height_tokens :].mean(dim=1)
            pooled = 0.25 * height_part + 0.75 * prop_part  # 本体信息主导 p
        else:
            pooled = x.mean(dim=1)
        p = self.pool_proj(pooled)
        return p


class SpatialTemporalFusion(nn.Module):
    """轻量空间-时间 Transformer 融合。

    设计目标：
    - 每帧高度图先做空间注意力（per-frame patch attention），压成 1 个 frame token；
    - 再与当前本体 token、速度/接触/预测编码器 token 一起做时序注意力；
    - 最终 token 数远小于 TransformerFusion（~14 vs 122），显存更低，可跑更多 env。

    Args:
        num_latent: 融合输出潜变量维度。
        d_embed: token 嵌入维度。
        n_heads: 注意力头数。
        num_spatial_layers: 每帧空间 Transformer 层数。
        num_temporal_layers: 跨帧/跨模态时序 Transformer 层数。
        dim_ff: FFN 隐藏层维度。
        fusion_dropout: dropout 概率。
        height_patch_size: 高度图空间分块边长（cell 数）。
        has_height_scan: 是否有高度扫描历史。
        cur_obs_dim: 当前观测维度（45）。
        use_sub_encoder_tokens: 是否把速度/接触/预测编码器输出作为 token 加入时序注意力。
        v_dim: 速度编码器输出维度（3）。
        latent_dim: 接触/预测编码器输出维度（32）。
    """

    def __init__(
        self,
        num_latent: int = 32,
        d_embed: int = 64,
        n_heads: int = 4,
        num_spatial_layers: int = 1,
        num_temporal_layers: int = 2,
        dim_ff: int = 128,
        fusion_dropout: float = 0.1,
        height_patch_size: int = 5,
        has_height_scan: bool = True,
        cur_obs_dim: int = 45,
        use_sub_encoder_tokens: bool = True,
        v_dim: int = 3,
        latent_dim: int = 32,
        proprio_frame_dim: int = 42,
        num_frames: int = 10,
    ):
        super().__init__()
        if d_embed % n_heads != 0:
            raise ValueError(f"d_embed ({d_embed}) 必须能被 n_heads ({n_heads}) 整除")

        self.has_height_scan: bool = bool(has_height_scan)
        self.height_patch_size: int = int(height_patch_size)
        self.num_frames: int = int(num_frames)
        self._grid_rows: int = 11
        self._grid_cols: int = 17

        # 空间分块参数
        p = self.height_patch_size
        self.pad_h: int = -(-self._grid_rows // p) * p
        self.pad_w: int = -(-self._grid_cols // p) * p
        self.num_patches_per_frame: int = (self.pad_h // p) * (self.pad_w // p)

        # 每帧空间编码：patch -> d_embed -> 空间自注意力 -> frame token
        self.height_patch_embed = nn.Linear(p * p, d_embed)
        self.spatial_pos = nn.Parameter(torch.randn(self.num_patches_per_frame, d_embed) * 0.02)
        spatial_layer = nn.TransformerEncoderLayer(
            d_model=d_embed,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=fusion_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spatial_encoder = nn.TransformerEncoder(spatial_layer, num_layers=num_spatial_layers)

        # 当前观测 token
        self.cur_state_proj = nn.Linear(cur_obs_dim, d_embed)

        # 子编码器 token（速度/接触/预测）
        self.use_sub_encoder_tokens: bool = bool(use_sub_encoder_tokens)
        if self.use_sub_encoder_tokens:
            self.v_proj = nn.Linear(v_dim, d_embed)
            self.h_c_proj = nn.Linear(latent_dim, d_embed)
            self.h_p_proj = nn.Linear(latent_dim, d_embed)
            self.num_sub_tokens: int = 3
        else:
            self.v_proj = None
            self.h_c_proj = None
            self.h_p_proj = None
            self.num_sub_tokens: int = 0

        # 时序 token 数：高度 frame token + 当前观测 token + 子编码器 token
        self.num_height_tokens: int = self.num_frames if self.has_height_scan else 0
        self.num_proprio_tokens: int = 1 + self.num_sub_tokens
        self.num_tokens: int = self.num_height_tokens + self.num_proprio_tokens

        self.temporal_pos = nn.Parameter(torch.randn(self.num_tokens, d_embed) * 0.02)
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=d_embed,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=fusion_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(temporal_layer, num_layers=num_temporal_layers)

        self.pool_proj = nn.Linear(d_embed, num_latent)

        # 权重初始化
        for m in (
            self.height_patch_embed,
            self.cur_state_proj,
            self.v_proj,
            self.h_c_proj,
            self.h_p_proj,
            self.pool_proj,
        ):
            if m is not None:
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def _encode_height_frames(self, height_history: torch.Tensor) -> torch.Tensor:
        """高度历史 (N, 10*187) -> 每帧 1 个空间 token (N, 10, d_embed)。"""
        N = height_history.shape[0]
        p = self.height_patch_size
        # (N, 10, 11, 17) -> (N*10, 1, 11, 17) -> pad
        grid = height_history.view(N, self.num_frames, self._grid_rows, self._grid_cols)
        grid = grid.reshape(N * self.num_frames, 1, self._grid_rows, self._grid_cols)
        grid = nn.functional.pad(
            grid,
            (0, self.pad_w - self._grid_cols, 0, self.pad_h - self._grid_rows),
            mode="constant",
            value=0.0,
        )
        # 非重叠分块: (N*10, 1, pad_h, pad_w) -> (N*10, p*p, num_patches)
        patches = nn.functional.unfold(grid, kernel_size=p, stride=p)
        patches = patches.transpose(1, 2)  # (N*10, num_patches, p*p)
        tokens = self.height_patch_embed(patches)  # (N*10, num_patches, d_embed)
        tokens = tokens + self.spatial_pos.unsqueeze(0)
        tokens = self.spatial_encoder(tokens)  # (N*10, num_patches, d_embed)
        frame_tokens = tokens.mean(dim=1)  # (N*10, d_embed)
        return frame_tokens.view(N, self.num_frames, -1)

    def forward(
        self,
        height_history: Optional[torch.Tensor],
        proprio_history: torch.Tensor,
        cur_obs: torch.Tensor,
        v: Optional[torch.Tensor] = None,
        h_c: Optional[torch.Tensor] = None,
        h_p: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """空间-时间注意力融合。

        Args:
            height_history: (N, 10*187) 高度扫描历史；无高度扫描时传 None。
            proprio_history: (N, 10*42) 本体历史（当前未直接使用，保留接口兼容）。
            cur_obs: (N, 45) 当前观测。
            v: (N, 3) 速度编码器输出。
            h_c: (N, 32) 接触编码器输出。
            h_p: (N, 32) 预测编码器输出。

        Returns:
            (N, num_latent) 融合潜变量 p。
        """
        tokens = []
        if height_history is not None:
            tokens.append(self._encode_height_frames(height_history))  # (N, 10, d)

        prop_tokens = [self.cur_state_proj(cur_obs).unsqueeze(1)]
        if self.use_sub_encoder_tokens:
            if v is not None:
                prop_tokens.append(self.v_proj(v).unsqueeze(1))
            if h_c is not None:
                prop_tokens.append(self.h_c_proj(h_c).unsqueeze(1))
            if h_p is not None:
                prop_tokens.append(self.h_p_proj(h_p).unsqueeze(1))
        prop_tokens = torch.cat(prop_tokens, dim=1)  # (N, 1+num_sub, d)
        tokens.append(prop_tokens)

        x = torch.cat(tokens, dim=1)  # (N, num_tokens, d)
        x = x + self.temporal_pos.unsqueeze(0)
        x = self.temporal_encoder(x)

        # 池化：高度 frame token 低权重，本体/子编码器 token 高权重。
        # 在本体 token 中显式提高“当前观测 token”权重，避免被 v/h_c/h_p 稀释，
        # 否则 p 对当前关节相位不敏感，容易退化成 bounding / pace。
        if self.num_height_tokens > 0:
            height_part = x[:, : self.num_height_tokens].mean(dim=1)
            prop_part = self._pool_prop(x[:, self.num_height_tokens :])
            pooled = 0.25 * height_part + 0.75 * prop_part
        else:
            pooled = self._pool_prop(x)
        return self.pool_proj(pooled)

    def _pool_prop(self, prop_tokens: torch.Tensor) -> torch.Tensor:
        """池化本体 token：直接取“当前观测 token”作为本体代表。

        速度/接触/预测 token 仍参与时序注意力，作为上下文影响当前 token；
        但最终池化不再平均它们，避免当前关节相位被稀释。
        """
        return prop_tokens[:, 0]


class MhaMapFusion(nn.Module):
    """CNN + Multi-Head Attention 地图编码（贴合 Attention-Based Map Encoding 论文）。

    输入：
        point_cloud: (N, L*W*3) 机器人中心坐标系下的地图点阵，每个点为 (x, y, z)。
        cur_obs:     (N, cur_obs_dim) 当前本体观测。

    流程：
        1. CNN 提取每个点附近的局部地形特征；
        2. 局部特征 + 3D 坐标 → 每个点一个 token；
        3. 本体观测投影为 Query；
        4. MHA 用 Query 查询地图点 token；
        5. 输出 map encoding p。
    """

    def __init__(
        self,
        num_latent: int = 32,
        d_embed: int = 64,
        n_heads: int = 4,
        dim_ff: int = 128,
        fusion_dropout: float = 0.1,
        grid_rows: int = 11,
        grid_cols: int = 17,
        cur_obs_dim: int = 45,
    ):
        super().__init__()
        if d_embed % n_heads != 0:
            raise ValueError(f"d_embed ({d_embed}) 必须能被 n_heads ({n_heads}) 整除")

        self.grid_rows: int = int(grid_rows)
        self.grid_cols: int = int(grid_cols)
        self.d_embed: int = int(d_embed)

        # 局部地形特征 CNN：kernel=5, zero padding，保持分辨率
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),
            nn.ELU(),
            nn.Conv2d(16, d_embed - 3, kernel_size=5, padding=2),
            nn.ELU(),
        )

        # 本体 Query 投影
        self.proprio_proj = nn.Linear(cur_obs_dim, d_embed)

        # MHA：1 个本体 query 查询所有地图点
        self.mha = nn.MultiheadAttention(
            embed_dim=d_embed,
            num_heads=n_heads,
            dropout=fusion_dropout,
            batch_first=True,
        )

        self.pool_proj = nn.Linear(d_embed, num_latent)

        # 权重初始化
        for m in (self.proprio_proj, self.pool_proj):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(
        self,
        point_cloud: torch.Tensor,
        cur_obs: torch.Tensor,
    ) -> torch.Tensor:
        """CNN + MHA 地图编码。

        Args:
            point_cloud: (N, L*W*3) 点阵，按行优先排列。
            cur_obs: (N, cur_obs_dim) 当前本体观测。

        Returns:
            (N, num_latent) map encoding p。
        """
        N = point_cloud.shape[0]
        points = point_cloud.view(N, self.grid_rows, self.grid_cols, 3)  # (N, L, W, 3)

        z = points[..., 2:3].permute(0, 3, 1, 2)      # (N, 1, L, W)
        feats = self.cnn(z)                           # (N, d-3, L, W)
        coords = points.permute(0, 3, 1, 2)           # (N, 3, L, W)
        tokens = torch.cat([feats, coords], dim=1)    # (N, d, L, W)
        tokens = tokens.flatten(2).transpose(1, 2)    # (N, L*W, d)

        query = self.proprio_proj(cur_obs).unsqueeze(1)  # (N, 1, d)
        attn_out, _ = self.mha(query, tokens, tokens)    # (N, 1, d)

        return self.pool_proj(attn_out.squeeze(1))       # (N, num_latent)


class MhaMapFootFusion(nn.Module):
    """CNN + MHA + 足端局部点云 token（MhaMap 阶段 3）。

    在 MhaMapFusion 基础上，额外提取四足周围局部点云 patch 作为 token，
    让模型能显式关注每只脚附近的边缘/间隙，更适合梅花桩精确落足。

    输入：
        point_cloud: (N, 11*17*3) 全局点云。
        cur_obs:     (N, cur_obs_dim) 当前本体观测。
        feet_pos:    (N, 4*3) 四足在 base 系下的位置。
    """

    def __init__(
        self,
        num_latent: int = 32,
        d_embed: int = 64,
        n_heads: int = 4,
        dim_ff: int = 128,
        fusion_dropout: float = 0.1,
        grid_rows: int = 11,
        grid_cols: int = 17,
        cur_obs_dim: int = 45,
        foot_patch_size: int = 5,
    ):
        super().__init__()
        if d_embed % n_heads != 0:
            raise ValueError(f"d_embed ({d_embed}) 必须能被 n_heads ({n_heads}) 整除")

        self.grid_rows: int = int(grid_rows)
        self.grid_cols: int = int(grid_cols)
        self.d_embed: int = int(d_embed)
        self.foot_patch_size: int = int(foot_patch_size)
        self.foot_radius: int = self.foot_patch_size // 2

        # 全局局部地形特征 CNN（与 MhaMapFusion 相同）
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),
            nn.ELU(),
            nn.Conv2d(16, d_embed - 3, kernel_size=5, padding=2),
            nn.ELU(),
        )

        # 本体 Query 投影
        self.proprio_proj = nn.Linear(cur_obs_dim, d_embed)

        # MHA：1 个本体 query 查询 全局 token + 足端局部 token
        self.mha = nn.MultiheadAttention(
            embed_dim=d_embed,
            num_heads=n_heads,
            dropout=fusion_dropout,
            batch_first=True,
        )

        self.pool_proj = nn.Linear(d_embed, num_latent)

        # 权重初始化
        for m in (self.proprio_proj, self.pool_proj):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def _encode_point_cloud(self, points: torch.Tensor) -> torch.Tensor:
        """对 (N, L, W, 3) 点云做 CNN + 坐标 concat，得到 (N, L*W, d_embed)。"""
        z = points[..., 2:3].permute(0, 3, 1, 2)      # (N, 1, L, W)
        feats = self.cnn(z)                           # (N, d-3, L, W)
        coords = points.permute(0, 3, 1, 2)           # (N, 3, L, W)
        tokens = torch.cat([feats, coords], dim=1)    # (N, d, L, W)
        return tokens.flatten(2).transpose(1, 2)      # (N, L*W, d)

    def _encode_foot_patches(self, points: torch.Tensor, feet_pos: torch.Tensor) -> torch.Tensor:
        """从全局点云中裁剪四足局部 patch，并编码为 token。

        Args:
            points: (N, L, W, 3)
            feet_pos: (N, 4, 3)

        Returns:
            (N, 4 * patch_size^2, d_embed)
        """
        N = points.shape[0]
        r = self.foot_radius
        p = self.foot_patch_size

        # 足端位置 -> 网格行列
        col = ((feet_pos[..., 0] + 0.8) / 0.1).round().long()  # (N,4)
        row = ((0.5 - feet_pos[..., 1]) / 0.1).round().long()  # (N,4)
        row = row.clamp(0, self.grid_rows - 1)
        col = col.clamp(0, self.grid_cols - 1)

        # 局部 patch 偏移
        dr = torch.arange(-r, r + 1, device=points.device, dtype=torch.long)
        dc = torch.arange(-r, r + 1, device=points.device, dtype=torch.long)

        # (N,4,5,5)
        row_idx = row.unsqueeze(-1).unsqueeze(-1) + dr.view(1, 1, -1, 1)
        col_idx = col.unsqueeze(-1).unsqueeze(-1) + dc.view(1, 1, 1, -1)
        row_idx = row_idx.clamp(0, self.grid_rows - 1)
        col_idx = col_idx.clamp(0, self.grid_cols - 1)

        # gather -> (N,4,5,5,3)
        batch_idx = torch.arange(N, device=points.device).view(N, 1, 1, 1)
        patches = points[batch_idx, row_idx, col_idx]

        # 编码每个 patch
        patches = patches.reshape(N * 4, p, p, 3)               # (N*4,5,5,3)
        tokens = self._encode_point_cloud(patches)              # (N*4, 25, d)
        return tokens.view(N, 4 * p * p, self.d_embed)          # (N, 4*25, d)

    def forward(
        self,
        point_cloud: torch.Tensor,
        cur_obs: torch.Tensor,
        feet_pos: torch.Tensor,
    ) -> torch.Tensor:
        """CNN + MHA + 足端局部 token 地图编码。

        Args:
            point_cloud: (N, 11*17*3) 全局点云。
            cur_obs: (N, cur_obs_dim) 当前本体观测。
            feet_pos: (N, 4*3) 四足在 base 系下的位置。

        Returns:
            (N, num_latent) map encoding p。
        """
        N = point_cloud.shape[0]
        points = point_cloud.view(N, self.grid_rows, self.grid_cols, 3)
        feet_pos = feet_pos.view(N, 4, 3)

        global_tokens = self._encode_point_cloud(points)        # (N,187,d)
        foot_tokens = self._encode_foot_patches(points, feet_pos)  # (N,100,d)
        tokens = torch.cat([global_tokens, foot_tokens], dim=1) # (N,287,d)

        query = self.proprio_proj(cur_obs).unsqueeze(1)         # (N,1,d)
        attn_out, _ = self.mha(query, tokens, tokens)           # (N,1,d)

        return self.pool_proj(attn_out.squeeze(1))              # (N,num_latent)
