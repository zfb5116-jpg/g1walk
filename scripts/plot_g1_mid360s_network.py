"""Draw the implemented G1 + MID-360S vision and walking network."""

from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parents[1] / "docs" / "g1_mid360s_walking_network.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(28, 18))
fig.patch.set_facecolor("#f4f7fb")
ax.set_facecolor("#f4f7fb")
ax.set_xlim(0, 280)
ax.set_ylim(0, 180)
ax.axis("off")

COL = {
    "ink": "#17212b",
    "muted": "#52606d",
    "blue": "#e5f1fb",
    "blue_e": "#2474a6",
    "purple": "#eee7f8",
    "purple_e": "#7251a5",
    "green": "#e5f4ea",
    "green_e": "#287a58",
    "orange": "#fff0da",
    "orange_e": "#b56814",
    "red": "#fde7e5",
    "red_e": "#b1423b",
    "gray": "#e8edf2",
    "gray_e": "#697784",
}


def box(x, y, w, h, title, body="", *, kind="gray", title_size=13, body_size=10.5, dashed=False):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.45,rounding_size=1.2",
        linewidth=1.8,
        edgecolor=COL[f"{kind}_e"],
        facecolor=COL[kind],
        linestyle="--" if dashed else "-",
        zorder=2,
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center", fontsize=title_size,
                fontweight="bold", color=COL["ink"], zorder=3)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=body_size,
                color=COL["muted"], linespacing=1.25, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size,
                fontweight="bold", color=COL["ink"], zorder=3)


def arrow(x1, y1, x2, y2, *, color="#52606d", width=2.0, style="-|>", dashed=False, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle=style,
            mutation_scale=17,
            linewidth=width,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            linestyle="--" if dashed else "-",
            zorder=1,
        )
    )


def panel(x, y, w, h, title, color):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.5",
            linewidth=2.0, edgecolor=color, facecolor="#ffffff", alpha=0.68, zorder=0,
        )
    )
    ax.text(x + 1.2, y + h - 2.8, title, fontsize=17, fontweight="bold", color=color, zorder=4)


ax.text(140, 174, "G1 + MID-360S 带视觉行走网络（当前实际训练版本）", ha="center", va="center",
        fontsize=28, fontweight="bold", color=COL["ink"])
ax.text(
    140, 168.5,
    "头部官方安装 · 32×448 距离图 · 3 m 量程 · 17×33 重建高度图 · Actor 1494 维输入 / 29 维动作",
    ha="center", va="center", fontsize=14, color=COL["muted"],
)

# Legend
legend_items = [
    ("传感器/观测", "blue"),
    ("视觉重建（行走训练中联合更新）", "purple"),
    ("行走 Actor", "green"),
    ("Critic / 辅助监督", "orange"),
]
lx = 5
for text, kind in legend_items:
    ax.add_patch(FancyBboxPatch((lx, 161.5), 33, 4.2, boxstyle="round,pad=0.25",
                                facecolor=COL[kind], edgecolor=COL[f"{kind}_e"], linewidth=1.2))
    ax.text(lx + 16.5, 163.6, text, ha="center", va="center", fontsize=10.5, color=COL["ink"])
    lx += 35

# ---------------- MID-360S and visual reconstructor ----------------
panel(2, 70, 137, 89, "① MID-360S 感知与地形重建网络", COL["purple_e"])

box(5, 136, 30, 16, "头部 MID-360S", "torso_link 官方外参\n32×448 · 0.1–3 m", kind="blue")
box(40, 136, 43, 16, "球形距离图", "range + mask：14,336 / 帧\nray_dirs：3×32×448", kind="blue")
box(88, 136, 47, 16, "RangeEncoder", "4 帧重复拼接：11×32×448\nConv 32→64→128→128\n输出 128×4×28", kind="purple")
arrow(35, 144, 40, 144)
arrow(83, 144, 88, 144)

box(5, 113, 30, 16, "视觉本体输入", "48 维\n指令3 + IMU6\n12腿 q/dq/动作36\nCOM 线速度3", kind="blue", body_size=9.8)
box(40, 114, 23, 14, "本体编码器", "48→128→64", kind="purple")
box(68, 110, 30, 22, "时空特征融合", "CNN池化特征 128\n+ 本体特征 64\n= 192\nGRU 隐藏 256\n延迟环 75 步", kind="purple", body_size=9.7)
arrow(35, 121, 40, 121)
arrow(63, 121, 68, 121)
arrow(98, 136, 86, 132)

box(103, 110, 32, 22, "RoughHead", "空间特征插值到 17×33\n与 GRU风格32维拼接\n561 维粗略高度图", kind="purple")
box(103, 84, 32, 21, "Refine U-Net", "17×33 高度图\n32通道 U-Net 残差精修\n输出 561 维", kind="purple")
arrow(98, 120, 103, 120)
arrow(119, 110, 119, 105)

box(5, 84, 30, 20, "历史与脚底补全", "4×4 m 滚动历史图\n优先复用已见地形\n无历史时：腿部FK\n+ 落地脚接触先验", kind="blue", body_size=9.7)
box(40, 86, 57, 18, "观测补全 / 输出", "仅回填未见脚底格，保留当前雷达观测\n17×33 = 561 维重建高度图\n供 Actor 使用", kind="purple", body_size=9.7)
arrow(35, 94, 40, 94)
arrow(97, 95, 103, 95)
arrow(135, 94, 142, 94)

box(5, 77, 67, 4.8, "视觉权重由 g1_mid360s_finetuned.pt 初始化，行走训练中持续更新", kind="red", title_size=10.5, dashed=True)
box(75, 77, 60, 4.8, "训练真值路径：Critic 使用原始 17×33 高度图", kind="orange", title_size=10.5)

# ---------------- G1 Actor ----------------
panel(2, 3, 151, 65, "② G1 行走 Actor（推理时使用）", COL["green_e"])

box(5, 47, 36, 15, "策略观测 1494 维", "速度指令 3\n+ 10帧本体历史 930\n+ 重建地形 561", kind="blue")
box(44, 49, 22, 10, "本体历史", "930 = 10×93", kind="blue", title_size=11.5, body_size=9.5)
box(44, 36, 22, 10, "重建地形", "561 = 17×33", kind="blue", title_size=11.5, body_size=9.5)
box(44, 23, 22, 10, "当前本体", "96 = cmd3 + 最新93", kind="blue", title_size=11.2, body_size=9.2)
arrow(41, 55, 44, 54)
arrow(41, 51, 44, 41)
arrow(41, 48, 44, 28)

box(70, 49, 22, 10, "速度编码器", "930→64→32→3", kind="green", title_size=11.2, body_size=9.3)
box(70, 36, 22, 11, "接触编码器", "930→256→128→64→64", kind="green", title_size=11.2, body_size=9.2)
box(70, 23, 22, 11, "预测编码器", "930→256→128→64→64", kind="green", title_size=11.2, body_size=9.2)
box(70, 9, 22, 11, "地形编码器", "561→256→128→64→64", kind="green", title_size=11.2, body_size=9.2)
arrow(66, 54, 70, 54)
arrow(66, 42, 70, 41.5)
arrow(66, 28, 70, 28.5)
arrow(66, 38, 70, 14.5)

box(96, 33, 21, 25, "融合编码器", "291→256→128→128\n\n输入：\n当前96 + v3\n+ h_c64 + h_p64\n+ z_b64", kind="green", title_size=11.7, body_size=9.0)
box(121, 36, 28, 24, "低层动作网络 → 29维动作", "291→256→128→64→29\n输入：当前96 + v3\n+ 融合特征128 + 地形码64\n动作缩放0.25 + 默认偏移", kind="green", title_size=11.3, body_size=9.0)
arrow(92, 49, 96, 48)
arrow(92, 42, 96, 43)
arrow(92, 29, 96, 38)
arrow(92, 15, 96, 38, rad=-0.25)
arrow(117, 46, 121, 46)

ax.text(76, 6.2, "注：v / h_c / h_p 在融合与动作头前 detach；融合结果 p 保留梯度。", fontsize=9.5, color=COL["muted"])

# ---------------- Critic and training losses ----------------
panel(156, 91, 122, 68, "③ Critic 与辅助监督（仅训练时）", COL["orange_e"])
box(
    160, 124, 76, 25,
    "Critic 输入 878 维",
    "COM线/角速度3+3 · 重力3 · 指令3 · q/dq/动作/力矩 29×4\n"
    "COM与关节加速度35 · 足端位置6 · 接触状态37 · 接触力111\n"
    "真值高度图17×33=561",
    kind="orange", title_size=13, body_size=9.2,
)
box(240, 125, 34, 23, "Critic MLP", "878→512→256\n→128→1", kind="orange", title_size=12, body_size=9.7)
arrow(236, 136, 240, 136)
box(160, 98, 114, 20, "PPO / RND + 视觉监督", "PPO 更新 Actor、Critic、辅助头；RND 提供探索辅助奖励\n二阶段视觉监督用 AdamW 更新 MID-360S 重建网络", kind="orange", title_size=12, body_size=9.5)
arrow(257, 125, 257, 118)

panel(156, 3, 122, 84, "④ 辅助监督分支", COL["red_e"])
box(160, 62, 49, 18, "速度估计监督", "velocity_encoder：930→3\n目标：Critic 的 COM 线速度3", kind="red", title_size=11.5, body_size=9.3)
box(214, 62, 60, 18, "状态预测监督", "predict_encoder 64 → decoder → 96\n预测下一时刻当前本体状态", kind="red", title_size=11.5, body_size=9.3)
box(160, 38, 49, 19, "Contact VAE", "Critic 足端接触力111\n与潜在64、Actor接触编码64对齐", kind="red", title_size=11.5, body_size=9.2)
box(214, 38, 60, 19, "地形自编码监督", "Actor 地形码64 → 重建561\n对 Critic 真值高度图监督", kind="red", title_size=11.5, body_size=9.2)
box(160, 10, 114, 20, "优化边界", "行走策略：PPO + Actor/Critic 辅助损失；视觉网络：Rough MSE + Refined L1、AdamW\nMID-360S 距离图不直接进入 Critic，Critic 使用仿真真值高度图", kind="red", title_size=12, body_size=9.5)

# Connect conceptual training paths as dashed arrows.
arrow(121, 111, 160, 72, color="#b1423b", dashed=True, rad=0.12)
arrow(130, 76, 215, 47, color="#b1423b", dashed=True, rad=-0.09)
arrow(142, 92, 160, 136, color="#b06b1b", dashed=True, rad=-0.10)
arrow(147, 103, 160, 138, color="#b06b1b", dashed=True, rad=-0.05)

ax.text(140, 0.5, "推理：MID-360S → 联合训练视觉重建器 → 561维高度图 → Actor → 29维动作；Critic 与辅助监督不参与部署",
        ha="center", va="center", fontsize=12, fontweight="bold", color=COL["ink"])

plt.tight_layout(pad=0.3)
fig.savefig(OUT, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
fig.savefig(OUT.with_suffix(".svg"), bbox_inches="tight", facecolor=fig.get_facecolor())
print(OUT)
