# G1 + MID-360S V4.2 从零训练与部署说明

## 1. 本包用途

此训练包用于在另一台 GPU 服务器上从随机策略开始运行 **V4.2-B**：

- 任务：`Unitree-G1-Velocity-Flat-MID360S-V42`
- 并行环境：2048
- 总迭代：5000
- 平地低速大步幅：初期 `0.2～0.5 m/s`，中期 `0.3～0.6 m/s`，最终 `0.4～0.75 m/s`
- 不加载 `model_1300`、`model_1900`、`model_3000` 或其他旧行走策略

本包包含完整源码、本地 RSL-RL 分支、G1 资源、MID-360S 视觉基础权重和视觉微调数据，不包含旧训练日志和旧行走模型。

## 2. 环境要求

原训练环境：

- Ubuntu 22.04
- Python 3.11
- NVIDIA RTX 4090 24 GB
- Isaac Sim 5.0.0
- Isaac Lab v2.2.1（`isaaclab==0.45.9`）
- `rsl-rl-lib==2.3.3`，训练入口会优先加载项目内 `vendor/rsl_rl`
- PyTorch `2.7.0+cu128`

在 Isaac Lab Python 环境内执行：

```bash
python -m pip install "rsl-rl-lib==2.3.3" tensorboard packaging toml
python -m pip install -e source/CtrlLab
```

解压：

```bash
tar -xzf g1_v42_from_scratch_transfer_2026-12-18.tar.gz
cd g1_stair_closeeye
```

## 3. 从零启动

```bash
export PYTHON_BIN=/path/to/isaaclab-env/bin/python
bash scripts/g1/train_v42_from_scratch.sh
```

脚本不会传入 `--resume` 或 `--checkpoint`，Actor/Critic/PPO 从随机初始化开始。MID-360S 视觉网络从 `assets/checkpoints/g1_mid360s_finetuned.pt` 初始化，并与行走策略一起继续训练。

常用调整：

```bash
NUM_ENVS=2048 \
MAX_ITERATIONS=5000 \
RUN_NAME=g1_v42_from_scratch \
SEED=2025 \
PYTHON_BIN=/path/to/python \
bash scripts/g1/train_v42_from_scratch.sh
```

V4.2 默认使用附件中的“V4.2 初始建议”权重。完成前期稳定训练后，可通过环境变量切换到最终建议权重：

```bash
G1_V42_USE_FINAL_WEIGHTS=1 bash scripts/g1/train_v42_from_scratch.sh
```

## 4. 接触消抖逻辑

训练奖励和评估统一使用 `RobotEnv.update_debounced_contact_state()`：

- 开启接触力：15 N
- 关闭接触力：5 N
- 开启确认：连续 0.04 s（50 Hz 下2帧）
- 关闭确认：连续 0.04 s（2帧）

可用环境变量覆盖：

```bash
G1_CONTACT_ON_FORCE=15.0
G1_CONTACT_OFF_FORCE=5.0
G1_CONTACT_ON_TIME=0.04
G1_CONTACT_OFF_TIME=0.04
```

环境中缓存确认后的：

- 双脚接触状态
- 确认落地 `debounced_touchdown`
- 确认起脚 `debounced_touchup`
- 确认腾空/支撑时间
- 两次确认落地间隔
- 距离上次落地时间

所有V4.2步长、短步、步频、前向摆动、周期、单脚支撑和防腾空奖励共用同一状态，避免接触力在1 N阈值附近抖动导致奖励事件漏洞。

## 5. V4.2奖励设计

默认初始权重大致为：

| 奖励 | 权重 | 作用 |
|---|---:|---|
| `feet_step_length_tracking` | 50 | 已消抖落地事件上的大步长奖励 |
| `feet_swing_time` | 10 | 在确认落地后评分完整摆动时间 |
| `feet_single_stance` | 6 | 单脚支撑时长 |
| `feet_clearance` | 4 | 随动态摆动周期变化的脚底离地目标 |
| `feet_step_frequency_tracking` | 2 | 动态目标步频正向跟踪 |
| `feet_high_frequency_penalty` | -2 | 连续惩罚高于目标步频的部分 |
| `feet_gait` | 0.5 | 弱同步、独立长周期相位时钟 |
| `feet_short_step_penalty` | -10 | 对所有确认落地生效，不要求交替 |
| `feet_swing_forward_tracking` | 4 | 摆动阶段连续前向轨迹奖励 |
| `feet_overdue_penalty` | -2 | 避免长时间不换脚 |
| 左右步长/腾空平衡、防滑 | V4.1 Balance | 保持左右对称和接触稳定 |

设置 `G1_V42_USE_FINAL_WEIGHTS=1` 后，单脚支撑、抬脚、步频、高频惩罚、相位奖励、短步惩罚、前向摆动和逾期惩罚使用附件中的最终建议权重。

四个关键修复：

1. 所有关键奖励使用消抖接触状态。
2. `feet_swing_time` 改为落地时评分已完成摆动，低于0.55 s仍有连续上升奖励，消除0.25 s死区。
3. 高步频改为连续平方惩罚，不再只是“失去一点正奖励”。
4. 新增摆动脚前向轨迹奖励，在落地前提供密集迈步反馈。

周期奖励使用独立目标时钟，周期内正常推进，每步只允许最多0.02周期的小幅落地修正，防止快速换脚反向带动时钟加速。

统一最终目标：

```text
Ld = clip(0.8 * vx_cmd, 0.30, 0.50) m
Tstep = Ld / vx_cmd
Tcycle = 2 * Tstep
Tswing = 0.4 * Tcycle
```

## 6. 日志与检查点

TensorBoard和检查点位于：

```text
logs/rsl_rl/g1_mid360s_reconstruction/<时间>_<RUN_NAME>/
```

每100轮保存一次。查看训练：

```bash
tensorboard --logdir logs/rsl_rl/g1_mid360s_reconstruction --port 6006 --host 0.0.0.0
```

重点观察：

- `feet_swing_time`：是否结束长期为0
- `feet_high_frequency_penalty`：高步频是否持续受到惩罚
- `feet_swing_forward_tracking`：摆动脚是否持续向目标落脚点前进
- `feet_overdue_penalty`：是否出现长时间不换脚
- `feet_step_length_tracking`、`feet_short_step_penalty`
- `body` 姿态终止、平均回合长度、线速度误差

## 7. 评估

评估脚本已经与训练共享消抖接触状态，输出：

- 原始与消抖后的接触事件数量
- 实际步频、严格有效落地步频
- 实际单步长、目标步长
- 单脚支撑时间和占比
- 双脚支撑占比
- 摆动脚离地高度
- 骨盆高度、速度、偏航

示例：

```bash
LD_LIBRARY_PATH=/path/to/torch/lib \
G1_V4_LOCAL_STEP_OFFSET=0 \
python scripts/rsl_rl/eval_policy.py \
  --checkpoint <训练检查点.pt> \
  --video outputs/eval_v42_30s \
  --task Unitree-G1-Velocity-Flat-MID360S-V42 \
  --num_envs 1 \
  --steps 1500 \
  --episode_length_s 31 \
  --upper_body_alpha 1.0 \
  --follow_camera \
  --stats_json outputs/eval_v42_30s/stats.json \
  --headless
```

## 8. 当前实例的对照实验

当前服务器执行的是V4.2-A：

- 从 `model_3000.pt` 续训
- 500轮：3000 → 3500
- 使用V4.2初始建议权重
- 入口：`scripts/g1/train_v42_balance_from3000_500.sh`

另一台服务器执行V4.2-B：

- 随机初始化
- 从0训练，默认5000轮
- 使用同一套修复后奖励函数
- 入口：`scripts/g1/train_v42_from_scratch.sh`

训练完成后的模型部署导出与之前一致：

```bash
PYTHONPATH=source/CtrlLab/CtrlLab/tasks/manager_based:vendor \
python scripts/deploy/export_g1_mid360s.py \
  --checkpoint <最终检查点.pt> \
  --output-dir deployment/g1_mid360s_final
```

该导出包含Actor、经验归一化、MID-360S重建网络及部署manifest，不需要Critic和仿真真值。



## 9. 最新训练快照

当前已将 checkpoint 12900 和导出的部署包提交到本仓库，详见 `POLICY_12900.md`。
