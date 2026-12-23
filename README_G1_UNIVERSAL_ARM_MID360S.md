# Unitree G1 Universal-Arm + MID-360S 真机部署训练说明

本方案将 H2 `Unitree-H2-Velocity-Universal-Arm`（`h2_universal_arm_rewards_2026-12-22`）的**去模板化通用步态与自然摆臂奖励体系**完整迁移至 **Unitree G1（29 DoF）**，并补齐了面向实机部署的 **MID-360S 激光雷达地形重建感知链路**。

## 1. H2 → G1 关键物理与代码适配

| 项 | 原 H2 配置 | 迁移后的 G1 适配 | 说明 |
| :--- | :--- | :--- | :--- |
| 足部刚体 | `left/right_ankle_pitch_link` | `left/right_ankle_roll_link` | 匹配 `g1_29dof_torsobase_simplified.urdf` |
| 足底采样点（`FootTerrainCost`） | x ∈ `[-0.06, +0.14]`，y 偏置 `±0.0376`，z=`-0.0543` | x ∈ `[-0.045, +0.120]`，y ∈ `[-0.022, +0.022]`，z=`-0.039` | 严格对应 G1 URDF 碰撞盒 `origin=(0.036, 0, -0.024), size=(0.18, 0.054, 0.03)` |
| 手部刚体（`ArmSwingCenter`） | `left/right_hand_link` | `left/right_rubber_hand` | 匹配 G1 URDF 末端连杆名 |
| 摆臂中心区间 | `[-0.05, +0.10]` m | `[-0.04, +0.08]` m | 按 G1 臂长缩放，默认站姿手相对肩前向偏移 `+0.024 m` 位于区间中段 |
| 支撑参考骨盆高度（`SupportHeightBand`） | `0.946 ± 0.04` m | `0.751 ± 0.035` m（`G1_STANCE_HEIGHT`） | 对齐 G1 站姿高度 `0.790 - 0.039 = 0.751 m` |
| 步宽区间（`step_width_band`） | `[0.18, 0.45]` m | `[0.14, 0.38]` m | 对齐 G1 髋宽（约 `0.23 m`） |
| 步态时间窗（`StepCost`） | 腾空 `(0.05, 0.20, 0.60, 0.90)`<br>支撑 `(0.05, 0.30, 0.80, 1.20)` | 腾空 `(0.05, 0.18, 0.55, 0.85)`<br>支撑 `(0.05, 0.25, 0.75, 1.15)` | 适配 G1 较短腿长自然摆动周期 |
| 力矩软限位（`dof_tor_limits`） | 标量 `360 N·m × 0.75` | `joint_tor_limits_per_joint`（逐关节真实限位 × `0.75`） | 保护 G1 5 N·m 手腕～139 N·m 膝关节硬件安全 |
| 实机默认站姿导出一致性 | `export_g1_mid360s.py` 旧值 `-0.20/0.42/-0.22` | 同步 `assets/robot.py` 为 `-0.16/0.32/-0.16` | 消除训练与实机 `joint_pos_rel` / `q_target` 偏差 |

## 2. 面向实机的 MID-360S 视觉感知链路

新增任务 `Unitree-G1-Velocity-Universal-Arm-MID360S`（配置类 `RobotUniversalArmMid360SEnvCfg`）：

- **Actor 观测（1494D，可部署）**：`cmd (3)` + `10 帧本体历史 (930, 经验归一化)` + `MID-360S 重建高程图 (561, ×0.2 直通)`。
  - 视觉前端使用 `torso_link` 挂载的 `32×448` MID-360S 雷达仿真与 `LidarTerrainReconstructor`（初始化自 `assets/checkpoints/g1_mid360s_finetuned.pt`），支持通过 `G1_JOINT_VISION_TRAIN=1` 与策略联合微调。
- **Critic（878D）与 `FootTerrainCost` 奖励**：仅在仿真训练期读取 `height_scanner` 真值高程栅格，提供精确的摆动离地间隙与支撑面几何监督，部署时完全剥离。
- **Sim-to-Real 域随机化**：保留地面摩擦 `(0.4, 1.2)`、PD/电机强度 `(0.9, 1.1)`、周期推力扰动 `(±0.25 m/s)`、观测噪声与 `DelayedPDActuator` 延迟。

## 3. 已注册任务（与 H2 一致的两阶段训练路线）

- **Stage 1**：`Unitree-G1-Velocity-Balanced-Flat-MID360S`（及其 `-Play`）
  - 保留 `FootTimingWindow`（`feet_air_time` / `feet_contact_time`）正向步态引导 + 全向速度/转向/站立课程 + MID-360S 联合视觉重建，用于从零快速建立稳定的正常抬腿行走步态。
- **Stage 2**：`Unitree-G1-Velocity-Universal-Arm-MID360S`（及其 `-Play`）
  - 从 Stage 1 已学会行走的检查点续训，切换为 `StepCost` + `FootTerrainCost` + `ArmSwingCenter`（去除事件正奖励、用几何代价和自然摆臂收敛出高泛化步态）。
- 对照基线：`Unitree-G1-Velocity-Universal-Arm`（真值高程图）

## 4. 两阶段训练、评估与真机导出

### Stage 1：Balanced-Flat + MID-360S 从零建立行走步态

```bash
export PYTHON_BIN=/opt/conda/envs/isaaclab/bin/python
NUM_ENVS=2048 MAX_ITERATIONS=5000 RUN_NAME=g1_stage1_balanced_flat_mid360s \
  bash scripts/g1/train_balanced_flat_mid360s.sh
```

### Stage 2：切入 Universal-Arm + MID-360S 续训（1000～3000 轮）

Stage 1 达到高存活、正常抬脚与满速课程后，传入其检查点启动 Stage 2（默认保持上肢动作全开与完整速度区间）：

```bash
export PYTHON_BIN=/opt/conda/envs/isaaclab/bin/python
RESUME_CHECKPOINT=logs/rsl_rl/g1_mid360s_universal_arm/<stage1_run>/model_4000.pt \
NUM_ENVS=2048 MAX_ITERATIONS=2000 RUN_NAME=g1_stage2_universal_arm_mid360s \
  bash scripts/g1/train_universal_arm_mid360s.sh
```

### 导出实机部署包并自检

```bash
PYTHONPATH=source/CtrlLab/CtrlLab/tasks/manager_based:vendor \
python scripts/deploy/export_g1_mid360s.py \
  --checkpoint logs/rsl_rl/g1_mid360s_universal_arm/<run>/model_10000.pt \
  --output-dir deployment/g1_mid360s_universal_arm \
  --motion-scope universal_arm_omnidirectional \
  --command-range -1.0 1.2

python deployment/g1_mid360s_universal_arm/runtime/verify_bundle.py \
  --bundle deployment/g1_mid360s_universal_arm --device cpu
```
