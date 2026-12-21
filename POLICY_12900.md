# G1 V4.2 最新策略（checkpoint 12900）与部署包

## 来源

- 仓库 commit：`0b9d819 Match H2 stair forward progress reward`
- 训练任务：`Unitree-G1-Velocity-Flat-MID360S-V42`
- 训练配置：3×A100（GPU 5/6/7），3 × 342 = **1026 并行环境**，**20000 轮**，seed 2025
- 从头训练，行走策略与 MID-360S 视觉重建网络联合训练（`G1_JOINT_VISION_TRAIN=1`）
- 检查点：`checkpoints/g1_v42_3gpu_1026_vision_12900.pt`
- 训练运行名：`g1_v42_3gpu_1026_vision_20k_r2`

## 部署包

`deployment/g1_mid360s_final/` 由 `scripts/deploy/export_g1_mid360s.py` 导出，包含：

- `weights/actor_normalized.ts.pt`：TorchScript Actor + 经验归一化 + 高度图直通
- `weights/visual_reconstructor.pt`：MID-360S 视觉重建网络
- `manifest.json`：观测顺序、关节顺序、PD、频率、雷达外参
- `runtime/`：G1 50 Hz 推理与 Unitree SDK2/ROS 2 入口
- `checksums.json`、`assets/`、`README.md`

导出校验：

- checkpoint iteration：12900
- TorchScript actor parity：0.0
- visual ray direction error：0.0

## 行为验证与限制（重要）

- 导出包在格式和数值上自洽，但**尚未在真机上验证**。
- 训练日志与 10900 检查点 500 步/10 秒回放显示：机器人能存活、能产生前向速度，但存在明显偏航/转圈：
  - 12900 附近训练指标：`error_vel_yaw` 约 4.8 rad/s，`error_vel_xy` 约 0.45 m/s，`Mean vision_recon loss` 约 0.003
  - 10900 检查点回放：`vx` 平均 0.57 m/s，`vy` 平均 -0.35 m/s，`wz` 平均绝对值 2.84 rad/s，航向漂移约 -2.24 rad
- 因此该策略**不适合直接用于真机部署**，仅作为当前训练快照和部署格式验证；真机使用前必须完成直线行走验证、急停/保护测试和 sim2sim 检查。
