"""S27-C：`ActorCriticOur` + 按指令分派的双动作头（MoE），见 ``moe_actor.py`` 的说明。

用法（agent 配置里）：``policy.class_name = "ActorCriticOurMoE"``，
``policy.moe_split = 0.20``（|ωz_cmd| 阈值，rad/s），可选 ``policy.moe_turn_scale``。

从旧（单头）检查点续训：`load_state_dict` 会把旧最后一层权重复制到两个头（行为不变），
并丢弃旧键 ⇒ 无需重训、无需权重手术脚本。
"""

from __future__ import annotations

import torch

from rsl_rl.modules.actor_critic_our import ActorCriticOur
from rsl_rl.modules.moe_actor import convert_actor_to_moe


def _scalar(value, cast):
    """解包 dataclass 里 **误写成 `x: int = 2,`（值是元组）** 的字段。

    2026-09-24 踩坑：`moe_heads: int = 2,` 让值变成 `(2,)` ⇒ `int((2,))` 直接抛
    `TypeError`，整轮评测在 policy 构造阶段全挂（"Merge 检查点加载失败"表象下的真因）。
    """
    if isinstance(value, (tuple, list)):
        value = value[0] if value else None
    return cast(value)


class ActorCriticOurMoE(ActorCriticOur):
    """在 ``ActorCriticOur`` 基础上，把 actor 的输出层换成"走路头 + 转向头"。"""

    def __init__(self, *args, **kwargs):
        moe_split = _scalar(kwargs.pop("moe_split", 0.20), float)
        turn_scale = _scalar(kwargs.pop("moe_turn_scale", 1.0), float)
        # 路由信号（2026-09-23 §10.2）：yaw = 转向/非转向（原设计）；vx = 前进/后退（双专家嫁接）
        moe_router = str(kwargs.pop("moe_router", "yaw"))
        # 头深度（2026-09-23 §10.12）：1 = 只切末层（`Linear(64→12)`，780 参数，学不会后退）；
        # 2~4 = 把主干末尾 2~4 层一并切给头（各自上万参数），主干仍冻结 ⇒ 前向逐位不变。
        moe_cut_layers = _scalar(kwargs.pop("moe_cut_layers", 1) or 1, int)
        # 头数（2026-09-23 §10.13）：2 = 走路/转向（原设计，或用 vx 路由当前进/后退）；
        # 3 = **走路/转向/后退** 三头（router=vxyaw）⇒ 原地转向还给前向专才的转向头。
        moe_heads = _scalar(kwargs.pop("moe_heads", 2) or 2, int)
        moe_split_yaw = _scalar(kwargs.pop("moe_split_yaw", 0.20) or 0.20, float)
        super().__init__(*args, **kwargs)
        self.moe_split = moe_split
        self.moe_cut_layers = moe_cut_layers
        self.moe_heads = moe_heads
        if not hasattr(self, "actor") or not hasattr(self.actor, "low_level_net"):
            raise RuntimeError("ActorCriticOurMoE 需要 add_encoder=True 的 actor（当前不是 EncoderActor）")
        self.actor.moe_router = moe_router      # 必须在 convert 之前设，convert 会读它
        freeze_trunk = bool(kwargs.pop("moe_freeze_trunk", False))
        self.moe_freeze_trunk = freeze_trunk
        train_head = str(kwargs.pop("moe_train_head", "both"))
        convert_actor_to_moe(self.actor, moe_split=moe_split, turn_scale=turn_scale,
                             cut_layers=moe_cut_layers, num_heads=moe_heads, split_yaw=moe_split_yaw)
        if freeze_trunk:
            # **adapter 模式**：主干/编码器/critic 全部冻结，只训指定动作头。
            # 2026-09-23 踩坑：一开始"两个头都可训" ⇒ 前向头也被 50/50 混训带偏，
            # 前向实测 5.93 m/97% ⇒ 0.45 m/0%（frontier −1.00 ✗）。
            # ⇒ 必须**只训要适配的那个头**（turn=后退头 / walk=前向头 / both=两头）。
            target = {"turn": ("moe_head_turn",), "walk": ("moe_head_walk",),
                      "back": ("moe_head_back",),
                      "both": ("moe_head_walk", "moe_head_turn")}.get(train_head, ("moe_head_turn",))
            n_frozen = n_train = 0
            for name, param in self.named_parameters():
                if any(t in name for t in target):
                    param.requires_grad_(True); n_train += 1
                else:
                    param.requires_grad_(False); n_frozen += 1
            print(f"[MoE] adapter 模式：只训 {target} ⇒ 可训 {n_train} 组，冻结 {n_frozen} 组")

    # ------------------------------------------------------------------ #
    def load_state_dict(self, state_dict, strict: bool = True):  # type: ignore[override]
        """兼容旧的**单头**检查点：把旧末尾若干层权重复制到两个头，并丢弃旧键。

        ``moe_cut_layers=k``：复制源主干末尾 **k 个 Linear**（含激活之间的层），
        按顺序写进每个头的 Linear 槽位（Sequential 里下标 0,2,…,2k−2）。
        ``k=1`` 时键名是裸 Linear（``moe_head_walk.weight``）；``k>1`` 时是
        ``moe_head_walk.0.weight`` ⇒ 两种形态都识别。
        """
        sd = dict(state_dict)
        has_head = any("moe_head_walk" in k for k in sd)
        if not has_head:  # 旧检查点：找 low_level_net.net 里最后 k 个 Linear
            lin_keys = sorted(
                (int(k.split(".")[-2]), k)
                for k in sd
                if k.startswith("actor.low_level_net.net.") and k.endswith(".weight") and sd[k].dim() == 2
            )
            if lin_keys:
                k = max(1, int(getattr(self, "moe_cut_layers", 1) or 1))
                picked = lin_keys[-k:]
                if len(picked) < k:
                    raise RuntimeError(f"[MoE] 旧检查点只有 {len(picked)} 个 Linear，切不出 {k} 层")
                for head in ("moe_head_walk", "moe_head_turn"):
                    for slot, (idx, _wk) in enumerate(picked):
                        suffix = "" if k == 1 else f".{slot * 2}"
                        sd[f"actor.{head}{suffix}.weight"] = sd.pop(f"actor.low_level_net.net.{idx}.weight").clone()
                        bk = f"actor.low_level_net.net.{idx}.bias"
                        if bk in sd:
                            sd[f"actor.{head}{suffix}.bias"] = sd.pop(bk).clone()
                print(f"[MoE] 旧单头检查点：把 net.{picked[-1][0]} 起共 {k} 层的权重复制到两个头 "
                      f"⇒ 初始行为不变（cut_layers={k}）")
        # 剩余的旧键（如 net.<idx> 已不存在于新结构）忽略；缺失键必须为空
        model_keys = set(self.state_dict().keys())
        unexpected = [k for k in sd if k not in model_keys]
        for k in unexpected:
            sd.pop(k, None)
        missing = [k for k in model_keys if k not in sd]
        if missing:
            raise RuntimeError(f"[MoE] 检查点缺少 {len(missing)} 个权重键，例如 {missing[:3]}")
        return super().load_state_dict(sd, strict=strict)
