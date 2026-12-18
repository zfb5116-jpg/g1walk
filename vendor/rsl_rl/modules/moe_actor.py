"""S27-C（2026-09-20）：**按指令分派的双动作头**（MoE）策略。

动机（S24_FINAL_STATUS §4.7.26 的双稳态判定）：单一共享动作头在"走路"与"转弯"之间
二选一 —— 7 轮参数搜索（v1~v7）都落在两簇吸引子里（绝对转角速率 ≈0.09~0.12 rad/s 的
"走路族" 或 ≈0.36 rad/s 的"转弯族"），中间取不到。原因是**信用分配/优化**而非可观测性：
指令向量 (vx, vy, ωz) 本身已能区分模式，但共享输出层让两条行为互相拉扯。

本模块把 `EncoderActor` 的**最后一层**换成两个头：
  · `moe_head_walk`：只在"非转向指令"（|ωz_cmd| < moe_split）的 env 上更新；
  · `moe_head_turn`：只在"转向指令"（|ωz_cmd| ≥ moe_split）的 env 上更新。
躯干（多编码器 + 融合）仍然共享，因此落点感知等能力共享，只有"动作映射"分派。
硬选择（`torch.where`）保证两头的梯度**互不干扰** ⇒ 走路头保住前进技能、转向头专心学转。

权重兼容：`ActorCriticOurMoE.load_state_dict` 会把旧检查点里**单头**的最后一层权重
复制到两个头（⇒ 初始行为与旧策略**完全一致**），再把旧键丢弃 ⇒ 可以直接从 v3/v5 这类
检查点续训，不需要重训。
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from rsl_rl.modules.encoder_actor import EncoderActor


def convert_actor_to_moe(actor: EncoderActor, moe_split: float = 0.20,
                         turn_scale: float = 1.0,
                         cut_layers: int = 1,
                         num_heads: int = 2,
                         split_yaw: float = 0.20) -> tuple[nn.Module, nn.Module]:
    """把 ``actor.low_level_net`` 末尾的 ``cut_layers`` 个 Linear 拆成两个头（原地修改 actor）。

    ``moe_split``：判定"转向指令"的 |ωz_cmd| 阈值（rad/s）。
    ``turn_scale``：转向头的输出缩放（1.0 = 与走路头同尺度）。
    ``cut_layers``：切几个 Linear 给"头"（默认 1 = 只切末层，即原设计）。
      ⚠️ 2026-09-23（§10.12）：只切末层时头是 `Linear(64→12)`（780 参数），
      在**冻结**的前向主干上练不出后退（400 迭代 progress 恒 0、"原地空踏"、
      reward 156→32 衰减）。切 2~3 层后头能拿到 128/256 维特征与上万参数，
      足以把"冻结的感知特征"重新映射成另一套步态；主干仍冻结 ⇒ 前向路径
      **逐位不变**（可用同一 ckpt 前后对比直接验证）。
    返回 (walk_head, turn_head)（``cut_layers>1`` 时是 ``nn.Sequential``）。
    两个头的初始权重**都等于原末尾若干层** ⇒ 与切之前行为逐位一致。
    """
    net: nn.Sequential = actor.low_level_net.net  # type: ignore[assignment]
    lin_idx = [i for i, layer in enumerate(net) if isinstance(layer, nn.Linear)]
    if not lin_idx:
        raise RuntimeError("EncoderActor.low_level_net 里找不到 Linear 层")
    k = max(1, min(int(cut_layers), len(lin_idx)))
    cut_idx = lin_idx[-k]                                  # 末尾第 k 个 Linear 的下标
    tail = nn.Sequential(*[net[i] for i in range(cut_idx, len(net))])
    if k == 1:
        # 保持原设计的**裸 Linear**（键名 `moe_head_walk.weight`）⇒ 与既有 MoE 检查点完全兼容
        walk: nn.Module = copy.deepcopy(tail[0])
        turn: nn.Module = copy.deepcopy(tail[0])
    else:
        walk = copy.deepcopy(tail)
        turn = copy.deepcopy(tail)
    # 用 Identity 替换尾部各层 ⇒ MLP 输出"头之前"的特征（Sequential 长度不变，索引不错位）
    for i in range(cut_idx, len(net)):
        net[i] = nn.Identity()
    actor.moe_head_walk = walk
    actor.moe_head_turn = turn
    actor.moe_cut_layers = k
    actor.moe_split = float(moe_split)
    # 路由信号：'yaw'（默认，转向 MoE）、'vx'（前进/后退 MoE，见 §10.2 第 2 步）
    # 或 'vxyaw'（**三头**：转向 / 后退 / 走路，见 §10.13）
    actor.moe_router = str(getattr(actor, "moe_router", "yaw"))
    actor.moe_turn_scale = float(turn_scale)
    if int(num_heads) >= 3:
        # 第三个头：后退头（`moe_head_back`）。用来把"转向头"还给**前向专才**的转向头，
        # 同时把后退技能放在独立的第三头上 ⇒ 前进/原地转向/后退三者互不干扰。
        actor.moe_head_back = copy.deepcopy(walk)
        actor.moe_split_yaw = float(split_yaw)
    actor.moe_num_heads = int(num_heads)

    patch_moe_forward(actor)
    return walk, turn


def patch_moe_forward(actor: EncoderActor) -> None:
    """把 MoE 版 forward 绑到**实例**上（读实例属性 `moe_router/moe_split/moe_head_*`）。

    单独抽出来是为了让**深拷贝出来的第二套 actor**（`switch_actor_critic.py`，§10.17）能重绑：
    绑定方法深拷贝后可能仍指向原对象 ⇒ 不重绑会静默算错（不报错）。
    """

    def _forward_moe(self, obs):  # noqa: ANN001
        proprio_history = self._get_proprio_history(obs)
        v = self.velocity_encoder(proprio_history)
        h_c = self.contact_encoder(proprio_history)
        h_p = self.predict_encoder(proprio_history)
        p = self._fuse(obs, v, h_c, h_p)
        z = self.low_level_net(self._build_action_input(obs, v, p))      # 头之前的特征
        router = getattr(self, "moe_router", "yaw")
        # 三头路由（§10.13）：|ωz_cmd| ≥ split_yaw ⇒ 转向头；vx_cmd < −split ⇒ 后退头；否则走路头。
        # 只在"确实有 env 用这个头"时才前向它（省算力：back-only 训练时另两个头根本不跑）。
        if router == "vxyaw" and hasattr(self, "moe_head_back"):
            wz = obs[:, 2].abs()
            turning = wz >= float(getattr(self, "moe_split_yaw", self.moe_split))
            backward = obs[:, 0] < -float(self.moe_split)
            out = self.moe_head_walk(z)
            if bool(backward.any()):
                out = torch.where(backward.unsqueeze(-1), self.moe_head_back(z) * self.moe_turn_scale, out)
            if bool(turning.any()):
                out = torch.where(turning.unsqueeze(-1), self.moe_head_turn(z) * self.moe_turn_scale, out)
            return out
        # 路由信号可切换（2026-09-23）：yaw = "转向/非转向"（原设计）；vx = "前进/后退"（双专家嫁接用）
        if router == "vx":
            # vx_cmd < -moe_split ⇒ 走"后退头"（嫁接自后退专才）；否则走"前向头"。
            # 全 back-only（或全 forward）时**只跑一个头**：省一半动作头算力（back-only 适配轮的实测场景）。
            backward = obs[:, 0] < -float(self.moe_split)
            if bool(backward.all()):
                return self.moe_head_turn(z) * self.moe_turn_scale
            if not bool(backward.any()):
                return self.moe_head_walk(z)
            return torch.where(backward.unsqueeze(-1), self.moe_head_turn(z) * self.moe_turn_scale,
                               self.moe_head_walk(z))
        wz = obs[:, 2].abs()
        turning = (wz >= self.moe_split).unsqueeze(-1)
        return torch.where(turning, self.moe_head_turn(z) * self.moe_turn_scale, self.moe_head_walk(z))

    actor.forward = _forward_moe.__get__(actor, type(actor))  # type: ignore[assignment]
