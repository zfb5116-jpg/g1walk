# Unitree G1 闭眼楼梯训练

从 H2 楼梯训练工程迁移到 29 自由度 G1。训练任务为 `Unitree-G1-Velocity-Stairs-CloseEye`，从平地开始，逐级进入直线楼梯的上行和下行。首次启动从随机初始化开始。

策略输入共 933 维，包括 3 维速度指令，以及 10 步角速度、投影重力、相对关节位置、关节速度和上一动作。输出为 29 维关节位置动作。33 × 17 地形扫描用于训练 critic 和奖励。关节顺序、站姿、力矩和速度限制见 [G1 配置](source/CtrlLab/CtrlLab/tasks/manager_based/g1_task/assets/robot.py)。

G1 URDF 和网格随包提供，来自 InstinctLab 的 Unitree G1 资源。训练入口自动加载本目录的 RSL-RL 分支。

## 安装

在已配置 NVIDIA GPU、Isaac Sim 5.0.0 和 Isaac Lab v2.2.1 的 Python 环境中，从项目根目录执行：

```bash
python -m pip install "rsl-rl-lib==2.3.3" tensorboard
python -m pip install -e source/CtrlLab
```

## 启动

Linux 上先用 32 个仿真环境跑一轮：

```bash
NUM_ENVS=32 MAX_ITERATIONS=1 bash scripts/g1/train_stairs.sh
```

也可以直接调用 Python 入口。该命令可用于 PowerShell：

```text
python scripts/rsl_rl/train.py --task Unitree-G1-Velocity-Stairs-CloseEye --num_envs 32 --max_iterations 1 --headless
```

正式训练默认使用 4096 个环境和 20000 次迭代，可通过 `NUM_ENVS` 和 `MAX_ITERATIONS` 调整：

```bash
bash scripts/g1/train_stairs.sh
```

权重及 TensorBoard 日志位于 `logs/rsl_rl/g1_stair_closeeye/`。续训时向脚本传入 `--resume --load_run <运行目录名> --checkpoint <权重文件名>`。

G1 的上、下楼表现和可达台阶高度需要实际仿真训练验证。

## Go2 LiDAR 重建网络移植

已集成 Go2 的 16 × 224 球形距离图重建网络和可用 checkpoint：

- 网络输入：距离图、有效掩码、48 维本体状态
- 网络输出：561 维，即 G1 机体坐标下的 17 × 33 高度图
- 脚下补全：优先查询 4 m 范围内的世界坐标历史可见高度图，历史缺失时再用 G1 足端运动学预测
- checkpoint：`assets/checkpoints/go2_lidar_reconstructor_phase1.pt`
- 仿真任务：`Unitree-G1-Velocity-Flat-MID360`、`Unitree-G1-Velocity-Stairs-MID360`
- 策略 Actor 输入：1494 维，其中新增 561 维重建地形
- Critic 继续使用真值高度图，训练时监督 Actor 使用可部署的雷达观测

实物 MID360 点云应位于雷达坐标系，单位为米。使用
`g1_task.perception.Mid360TerrainReconstructor.infer_from_points()` 时，还需提供雷达世界位姿、G1 根部世界位姿和 48 维本体状态。安装位姿必须与实机外参一致，否则重建高度图会发生旋转或平移偏差。

高度图本体窗口为前方 `-0.5～1.1 m`、横向 `±0.4 m`，其中包含 G1 站立时脚下区域。雷达过去在前方看到的地面或台阶会记录到随机器人移动的滚动历史图，进入脚下盲区后直接复用。历史没有覆盖的初始格使用两脚足端位置周围约 `0.20 m` 的预测回填。落地脚采用当前足底高度；摆动脚使用落地脚支撑高度，避免把抬脚高度误当成地形。

楼梯训练入口：

```bash
NUM_ENVS=512 MAX_ITERATIONS=20000 bash scripts/g1/train_mid360.sh
```

### G1 MID-360S 高分辨率配置

`G1_MID360S_PROFILE` 独立使用以下设置，不改变当前 16×224 MID360 任务：

- 32 通道 × 448 方位像素，4 帧，48 维 G1 腿部本体输入
- 最大量程默认 `3.0 m`，可通过 `G1_MID360S_MAX_RANGE=4.0` 扩到 4 m
- 雷达自身垂直 FOV 默认 `-7°～52°`，水平 `360°`
- 使用官方 G1 头部安装点：`torso_link` 上平移 `(0.0002835, 0.00003, 0.41618) m`，安装旋转 `rpy=(0, 3.101, 3.1415)`
- 上述外参换算到躯干坐标系后的垂直覆盖约为 `-54.3°～9.3°`
- 实机可用 `G1_MID360S_VFOV_MIN/MAX` 覆盖雷达自身标定值
- GRU 延迟步数按 `delay_s / control_dt` 自动换算，默认 1.5 s / 0.02 s = 75
- 保留 256 维 GRU、128 维地图特征、32 维风格特征、17×33 输出和 4 m 历史图
- 使用完整距离图 CNN→GRU→Rough→Refine 分支，从而实际利用 32×448 和更远量程
- 从 Go2 checkpoint 继承全部形状兼容的权重，跳过尺寸不匹配的 `ray_dirs`

已使用 G1 仿真采集的 4,096 帧平地和楼梯数据完成 2,000 步监督微调。独立验证集 256 帧结果：Rough MSE `0.0471 → 0.00168`，Refined L1 `1.226 → 0.0277`。适配后的权重位于 `assets/checkpoints/g1_mid360s_finetuned.pt`，MID-360S 任务默认自动加载该文件。

微调数据是 `.npz` 或 `.pt`，需要字段：`range`、`mask`、`proprio`、`lidar_pos`、`lidar_quat`、`root_pos`、`root_quat`、`height_gt`，可选 `origin_b` 和 `hidden`。

```bash
python scripts/lidar/finetune_reconstructor.py \
  --data /path/to/g1_mid360s_data.pt \
  --init-checkpoint assets/checkpoints/go2_lidar_reconstructor_phase1.pt \
  --output assets/checkpoints/g1_mid360s_finetuned.pt \
  --profile mid360s --steps 2000 --lr 0.0003 --headless
```

微调时使用实际推理分支，并对距离编码器、GRU、Rough/Refine 和输出头设置不同学习率。可用 `CTRLLAB_G1_MID360S_CHECKPOINT` 覆盖默认权重路径。

## G1 可部署策略导出

`scripts/deploy/export_g1_mid360s.py` 会把行走检查点导出为不依赖 Isaac Lab 的部署包。导出内容包括：

- 固化观测归一化的 TorchScript Actor，输入 1494 维、输出 29 维
- 与 Actor 一同训练或单独加载的 32×448 MID-360S 视觉重建网络
- 50 Hz 策略推理、10 帧本体历史、1.5 s 视觉时间环和 4×4 m 历史地形
- G1 关节映射、默认站姿、位置限幅、PD 增益、力矩限制及雷达外参
- Unitree G1 LowState/LowCmd 与 ROS 2 点云/骨盆里程计运行入口

联合训练可使用 `G1_JOINT_VISION_TRAIN=1` 开启。PPO 在每轮更新后另用
AdamW 和视觉监督损失更新重建网络，视觉状态与优化器状态都会写入训练检查点。
导出工具会检查 Actor 与训练归一化路径的逐元素一致性、视觉检查点射线坐标系，
并拒绝视觉几何已发生双重旋转的检查点。

候选部署包位于 `deployment/g1_mid360s_candidate/`。新的联合训练完成后，
后台任务自动将最终检查点导出到远端 `deployment/g1_mid360s_final/`。机器人侧
输入约定、启动命令与离线校验方式见部署包内的 `README.md`。
