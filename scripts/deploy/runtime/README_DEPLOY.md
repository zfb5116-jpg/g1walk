# G1 + MID-360S 可直接部署策略包

本目录是训练检查点导出的推理包。机器人侧只加载 Actor、观测归一化参数、
32×448 MID-360S 视觉重建网络及其 4×4 m 历史地图，不包含 Critic、接触力真值、
特权高度图或 Isaac Lab 依赖。

## 包内文件

| 文件 | 用途 |
|---|---|
| `weights/actor_normalized.ts.pt` | TorchScript Actor，已固化经验归一化和高度图直通 |
| `weights/visual_reconstructor.pt` | MID-360S 完整距离图重建网络 |
| `manifest.json` | 观测顺序、关节顺序、限幅、PD、频率、雷达外参 |
| `runtime/policy_runtime.py` | 单机器人 50 Hz 推理与历史状态 |
| `runtime/foot_kinematics.py` | 用随包 URDF 计算脚部与躯干位姿 |
| `runtime/unitree_g1.py` | Unitree SDK2 Python 低层 DDS 读写 |
| `runtime/run_unitree_g1.py` | ROS 2 输入与 G1 实机运行入口 |
| `checksums.json` | 导出文件 SHA-256 |

## 部署运行

G1 侧 Python 环境需要 `torch`、`numpy`、`unitree_sdk2py` 和 ROS 2 Python。
运行前由外部提供以下话题，坐标约定必须与 `manifest.json` 一致。

| 话题 | 类型 | 含义 |
|---|---|---|
| `/livox/lidar` | `sensor_msgs/msg/PointCloud2` | MID-360S 原始传感器坐标系点云，XYZ 有效 |
| `/g1/odometry` | `nav_msgs/msg/Odometry` | 重力对齐世界系下的骨盆位姿；twist 为骨盆/机体坐标系 |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | 仅使用前进速度；运行入口限制为 0～0.5 m/s，其余置零 |

示例：

```bash
cd g1_mid360s_deployable
python3 runtime/run_unitree_g1.py \
  --bundle . \
  --device cuda \
  --network-interface eth0 \
  --vx 0.30 \
  --enable-actuation
```

去掉 `--enable-actuation` 会完整接收状态、点云与里程计并运行网络，但不向
`rt/lowcmd` 发命令。启用驱动机器人前需要确认：

1. 机器人已进入允许低层 PD 的调试/PR 模式，且急停可用。
2. `/g1/odometry` 的位姿为骨盆、世界 Z 轴与重力方向相反，twist 在机体系。
3. `/livox/lidar` 的点坐标是 MID-360S 原始传感器坐标系，不能提前旋成躯干系。
4. 雷达外参 FOV、安装旋转与随包 `manifest.json` 一致。

入口先用 `--stand-seconds` 把目标从当前姿态平滑过渡到训练站姿并渐变增益，
然后以 50 Hz 运行 Actor、以 200 Hz 发布 PD 指令。它不会自动从低趴姿态起身，
也不会自动切换 Unitree 高层运动模式。

## 输入约定

Actor 原始输入共 1494 维：

1. 命令 3 维：`[vx, vy, yaw_rate]`。
2. 10 帧本体历史 930 维，按项分组、旧到新排列：角速度×0.2、投影重力、
   关节位置相对默认站姿、关节速度×0.05、上一步原始动作。
3. 重建高度图 561 维，进入 Actor 前乘 0.2；该尾部保持原值，不参与均值方差归一化。

视觉网络本体输入 48 维：

`[命令(3), 角速度×0.2(3), 重力(3), 双腿关节位置相对量(12), 双腿关节速度×0.05(12), 双腿上一步动作(12), 机体线速度(3)]`。

高度图原始输出范围为 `[-1, 1]`，网格 17×33，分辨率 5 cm。网络同时维护 75 步
（1.5 s）时间环和 4×4 m 世界高度历史；脚底不可见区域优先用历史观测，
没有历史时才使用当前腿部运动学预测。

雷达外参按 `manifest.json`：

```text
mount_translation = (0.0002835, 0.00003, 0.41618) m  # torso_link -> MID-360S
mount_rpy         = (0.0, 3.101, 3.1415) rad
sensor grid       = 32 × 448, vertical FOV -7°～52°, horizontal FOV 360°
range             = 0.1～3.0 m
```

`lidar_quat_world_wxyz` 是躯干姿态，`lidar_pos_world` 是躯干原点加安装平移
后的世界位置。模型内部射线已旋转到 `torso_link`；输入点云仍保持原始
MID-360S 坐标系，因此不会双重旋转。

## 关节控制

网络输出 29 个原始动作，目标关节位置为：

```text
q_target = default_joint_pos + 0.25 * raw_action
```

训练关节顺序、Unitree SDK 索引映射、默认站姿、位置上下限、PD 增益和力矩
上限都写在 `manifest.json`，不能使用其他 G1 策略的 YAML 顺序替代。

导出工具在保存前完成两项数值校验：TorchScript Actor 与训练端归一化网络
逐元素一致，视觉检查点只旋转一次并严格等于躯干系 32×448 射线网格。
