"""§10.17 **双专才打包策略**：一个 policy 里放两套完整 actor，按 `vx` 指令符号切换。

为什么需要（§10.16 的结论）
--------------------------
"共享感知 + 冻结前向 + 只训动作头"的单检查点路线**保不住后退**（实测后退 0.08 m ✗）：
后退要把脚放到"看不见的身后"，需要与前进**不同的感知**，而感知被冻住了。
已验证可行的做法是把两个**各自完整**的专才放进同一个检查点：

    vx_cmd < −split  ⇒ 后退专才（它的整条感知栈 + 主干 + 动作头）
    否则             ⇒ 前向专才

本模块提供能直接被 rsl_rl 加载的 policy 类（`policy.class_name = "SwitchActorCriticOur"`），
配合 `scripts/go2_terrain/switch_policy.py --merge` 生成的**合并检查点**使用。

检查点布局（`switch_policy.py --merge` 产出）
--------------------------------------------
    actor.fwd.<原 actor.*>     前向专才的完整 actor
    actor.back.<原 actor.*>    后退专才的完整 actor
    critic.* / std / 解码器     取前向专才的一份（推理用不到；训练辅助损失会用到）

⇒ 合并 ckpt 可直接 `load_state_dict(strict=True)` 加载到本类（键名**完全对齐**，无需改键）。

⚠️ 定位：**推理/部署用**（`act_inference` / `act`）。两套 actor 之间没有共享参数，
训练时梯度归属不明确（等价于同时训两个策略），所以本类只用于 rollout/评测/部署。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.actor_critic_our_moe import ActorCriticOurMoE
from rsl_rl.modules.actor_critic_our_moe import _scalar
from rsl_rl.modules.moe_actor import patch_moe_forward


class SwitchActor(nn.Module):
    """把两套完整 `EncoderActor` 包成一个 actor 模块：`obs[:,0] < −split` ⇒ 后退那套。"""

    def __init__(self, fwd: nn.Module, back: nn.Module, split: float = 0.10):
        super().__init__()
        self.fwd = fwd
        self.back = back
        self.split = float(split)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:  # noqa: D102
        backward = obs[:, 0] < -self.split
        # 只在真有 env 用某一边时才前向它（省一半动作网络算力；整批同向时尤其明显）
        if bool(backward.all()):
            return self.back(obs)
        if not bool(backward.any()):
            return self.fwd(obs)
        out = self.fwd(obs)
        return torch.where(backward.unsqueeze(-1), self.back(obs), out)

    def __getattr__(self, name: str):
        """未知属性转发给前向那套（PPO 的辅助损失会直接访问 `actor.velocity_encoder` 等）。"""
        try:
            return super().__getattr__(name)  # type: ignore[misc]
        except AttributeError:
            fwd = self.__dict__.get("_modules", {}).get("fwd")
            if fwd is not None:
                return getattr(fwd, name)
            raise


class SwitchActorCriticOur(ActorCriticOurMoE):
    """`ActorCriticOurMoE` + 第二个 actor（`actor.back`），按 `vx` 符号硬切换（推理用）。"""

    def __init__(self, *args, switch_split: float = 0.10, **kwargs):
        super().__init__(*args, **kwargs)          # 建好 `self.actor`（MoE 形态）= 前向那套
        fwd = self.actor
        back = _clone_actor(fwd)                   # 同结构、权重先复制（随后由 ckpt 覆盖）
        self.switch_split = _scalar(switch_split, float)
        self.actor = SwitchActor(fwd, back, self.switch_split)

    # ------------------------------------------------------------------ #
    def load_state_dict(self, state_dict, strict: bool = True):  # type: ignore[override]
        """支持两种来源：
        ① **合并 ckpt**（`actor.fwd.*` / `actor.back.*`）⇒ 键名天然对齐，直接加载；
        ② 旧的**单专才** ckpt ⇒ 只填前向那套，后退那套保持同权重（便于冒烟）。
        """
        sd = dict(state_dict)
        model_keys = set(self.state_dict().keys())
        if not any(k.startswith("actor.fwd.") for k in sd):
            remap = {}
            for k, v in list(sd.items()):
                if k.startswith("actor."):
                    remap[f"actor.fwd.{k[6:]}"] = v
                    remap[f"actor.back.{k[6:]}"] = v
                elif k in model_keys:
                    remap[k] = v
            print("[Switch] 检测到单专才 ckpt ⇒ 两套 actor 都填同一份权重（仅用于冒烟）")
            sd = remap
        missing = [k for k in model_keys if k not in sd]
        if missing:
            raise RuntimeError(f"[Switch] 合并检查点缺少 {len(missing)} 个权重键，例如 {missing[:3]}")
        for k in [k for k in sd if k not in model_keys]:
            sd.pop(k, None)                       # 多余键（如另一套的辅助模块）忽略
        return super().load_state_dict(sd, strict=strict)


def _clone_actor(actor: nn.Module) -> nn.Module:
    """深拷贝一个已转 MoE 的 actor，并**重新绑定** MoE forward。

    为什么要重绑：MoE 的 forward 是挂在**实例**上的绑定方法，深拷贝后可能仍指向原对象
    ⇒ 不重绑的话后退那套会算出前向那套的结果（这种错不会报错，只会静默错误）。
    """
    import copy

    clone = copy.deepcopy(actor)
    patch_moe_forward(clone)
    return clone
