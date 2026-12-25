#!/usr/bin/env python3
"""Hardware entrypoint for the exported G1 + MID-360S policy.

Required inputs:
  * ``sensor_msgs/msg/PointCloud2`` from MID-360S in the raw sensor frame
  * ``nav_msgs/msg/Odometry`` for the pelvis pose in a stable world frame
  * Unitree G1 LowState through ``unitree_sdk2py``

The Odometry convention follows ROS REP-105: ``pose`` is pelvis in world and
``twist`` is expressed in the child/body frame. The model requires odometry
with gravity aligned world-Z; a LiDAR-inertial odometry system supplies it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch


BUNDLE_ROOT = Path(__file__).resolve().parents[1]
if str(BUNDLE_ROOT) not in sys.path:
    sys.path.insert(0, str(BUNDLE_ROOT))

from runtime.policy_runtime import G1Mid360sRuntime  # noqa: E402
from runtime.unitree_g1 import UnitreeG1IO, projected_gravity_body  # noqa: E402


def quaternion_wxyz_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quaternion.reshape(4).double()
    return torch.tensor(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=torch.float64,
    )


def cloud_xyz(message) -> torch.Tensor:
    offsets = {}
    for field in message.fields:
        offsets[field.name] = int(field.offset)
    if not all(name in offsets for name in ("x", "y", "z")):
        raise ValueError("PointCloud2 must contain x, y, z fields")
    step = int(message.point_step)
    raw = bytes(message.data)
    count = len(raw) // step
    if count == 0:
        return torch.empty(0, 3)

    dtype_names = []
    dtype_formats = []
    dtype_offsets = []
    endian = ">" if message.is_bigendian else "<"
    for name in ("x", "y", "z"):
        dtype_names.append(name)
        dtype_formats.append(endian + "f4")
        dtype_offsets.append(offsets[name])
    dtype = np.dtype(
        {
            "names": dtype_names,
            "formats": dtype_formats,
            "offsets": dtype_offsets,
            "itemsize": step,
        }
    )
    cloud = np.frombuffer(raw[: count * step], dtype=dtype)
    xyz = np.stack((cloud["x"], cloud["y"], cloud["z"]), axis=-1).astype(np.float32)
    xyz = xyz[np.isfinite(xyz).all(axis=-1)]
    return torch.from_numpy(xyz)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=BUNDLE_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--network-interface", default="eth0")
    parser.add_argument("--domain-id", type=int, default=0)
    parser.add_argument("--cloud-topic", default="/livox/lidar")
    parser.add_argument("--odometry-topic", default="/g1/odometry")
    parser.add_argument("--command-topic", default="/cmd_vel")
    parser.add_argument("--vx", type=float, default=0.15, help="Target forward velocity command (m/s) after the initial zero-velocity hold.")
    parser.add_argument("--stand-seconds", type=float, default=3.0)
    parser.add_argument("--hold-zero-seconds", type=float, default=1.0, help="Seconds to hold vx=vy=yaw=0.0 after entering policy mode before commanding motion.")
    parser.add_argument("--vel-ramp-seconds", type=float, default=0.5, help="Seconds to smoothly ramp velocity from 0 to target after the hold phase (0 for immediate step).")
    parser.add_argument("--enable-actuation", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()

    bundle = args.bundle.resolve()
    runtime = G1Mid360sRuntime(bundle, device=args.device)
    manifest = runtime.manifest
    profile = manifest["visual"]["profile"]
    mount_translation = torch.tensor(
        profile["mount_translation_m"], dtype=torch.float64
    )

    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import PointCloud2

    rclpy.init()
    node = rclpy.create_node("g1_mid360s_policy_runner")
    input_lock = threading.Lock()
    latest = {
        "points": None,
        "points_time": 0.0,
        "root_pos": None,
        "root_quat_wxyz": None,
        "linear_velocity_body": None,
        "command": torch.tensor([args.vx, 0.0, 0.0]),
    }

    def on_cloud(message) -> None:
        points = cloud_xyz(message)
        with input_lock:
            latest["points"] = points
            latest["points_time"] = time.monotonic()

    def on_odom(message) -> None:
        pose = message.pose.pose
        twist = message.twist.twist
        position = torch.tensor(
            [pose.position.x, pose.position.y, pose.position.z], dtype=torch.float32
        )
        oriented = pose.orientation
        quaternion = torch.tensor(
            [oriented.w, oriented.x, oriented.y, oriented.z], dtype=torch.float32
        )
        linear = torch.tensor(
            [twist.linear.x, twist.linear.y, twist.linear.z], dtype=torch.float32
        )
        with input_lock:
            latest["root_pos"] = position
            latest["root_quat_wxyz"] = quaternion
            latest["linear_velocity_body"] = linear

    def on_command(message) -> None:
        values = torch.tensor(
            [message.linear.x, message.linear.y, message.angular.z], dtype=torch.float32
        )
        with input_lock:
            latest["command"] = values

    subscriptions = (
        node.create_subscription(PointCloud2, args.cloud_topic, on_cloud, 1),
        node.create_subscription(Odometry, args.odometry_topic, on_odom, 1),
        node.create_subscription(Twist, args.command_topic, on_command, 1),
    )
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    io = UnitreeG1IO(
        args.network_interface,
        manifest["robot"]["joint_mapping_training_to_sdk"],
        domain_id=args.domain_id,
    )
    kp = torch.tensor(manifest["robot"]["kp"], device=runtime.device)
    kd = torch.tensor(manifest["robot"]["kd"], device=runtime.device)
    target_lock = threading.Lock()
    target_command = {
        "target": torch.zeros_like(runtime.default_joint_pos),
        "kp": torch.zeros_like(kp),
        "kd": torch.zeros_like(kd),
    }
    stop_event = threading.Event()
    pd_active = threading.Event()

    def pd_loop() -> None:
        period = 1.0 / float(manifest["control"]["pd_command_rate_hz"])
        next_time = time.monotonic()
        while not stop_event.is_set():
            with target_lock:
                target = target_command["target"].clone()
                gains_p = target_command["kp"].clone()
                gains_d = target_command["kd"].clone()
            if args.enable_actuation and pd_active.is_set():
                io.send_pd(target, gains_p, gains_d)
            next_time += period
            delay = next_time - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_time = time.monotonic()

    publisher_thread = threading.Thread(target=pd_loop, daemon=True)
    publisher_thread.start()

    print("[deploy] waiting for G1 state, MID-360S cloud, and pelvis odometry", flush=True)
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        try:
            state = io.state()
            with input_lock:
                ready = (
                    latest["points"] is not None
                    and latest["root_pos"] is not None
                    and time.monotonic() - latest["points_time"] < 1.0
                )
            if ready:
                break
        except RuntimeError:
            pass
        time.sleep(0.05)
    else:
        raise TimeoutError("Timed out waiting for Unitree LowState / point cloud / odometry")

    # Move smoothly from the observed posture to the trained standing posture.
    start_q = io.state().joint_positions.to(runtime.device)
    with target_lock:
        target_command["target"] = start_q.clone()
        target_command["kp"] = kp * 0.25
        target_command["kd"] = kd * 0.25
    pd_active.set()
    stand_steps = max(1, int(round(args.stand_seconds * 50.0)))
    for index in range(stand_steps):
        ratio = (index + 1) / stand_steps
        blended = start_q + ratio * (runtime.default_joint_pos - start_q)
        with target_lock:
            target_command["target"] = blended
            target_command["kp"] = kp * (0.25 + 0.75 * ratio)
            target_command["kd"] = kd
        time.sleep(0.02)
    runtime.reset()
    loop_period = float(manifest["control"]["policy_dt_s"])
    hold_steps = max(0, int(round(max(0.0, float(args.hold_zero_seconds)) / loop_period)))
    ramp_steps = max(0, int(round(max(0.0, float(args.vel_ramp_seconds)) / loop_period)))
    print(
        f"[deploy] policy active: actuation={args.enable_actuation} "
        f"device={runtime.device} scope={manifest['control']['motion_scope']} "
        f"hold_zero={args.hold_zero_seconds:.2f}s ramp={args.vel_ramp_seconds:.2f}s target_vx={args.vx:.2f}m/s",
        flush=True,
    )

    next_time = time.monotonic()
    step = 0
    try:
        while rclpy.ok():
            with input_lock:
                points = latest["points"]
                points_time = latest["points_time"]
                root_pos = latest["root_pos"].clone()
                root_quat = latest["root_quat_wxyz"].clone()
                linear_velocity_body = latest["linear_velocity_body"].clone()
                command = latest["command"].clone()
            state = io.state()
            if time.monotonic() - points_time > 0.20:
                raise RuntimeError("MID-360S point cloud is stale (>200 ms)")

            # Clamp velocity commands to safe real-robot envelope.
            command = torch.stack(
                (
                    command[0].clamp(-0.5, 0.8),
                    command[1].clamp(-0.20, 0.20),
                    command[2].clamp(-0.5, 0.5),
                )
            )
            # Hold zero velocity immediately after entering policy mode, then smoothly
            # transition to the commanded velocity (default 0.15 m/s).
            if step < hold_steps:
                command = torch.zeros_like(command)
            else:
                if step == hold_steps and hold_steps > 0:
                    print(
                        f"[deploy] hold complete ({args.hold_zero_seconds:.2f}s), "
                        f"entering commanded velocity vx={float(command[0]):.2f} m/s",
                        flush=True,
                    )
                if ramp_steps > 0 and (step - hold_steps) < ramp_steps:
                    scale = float(step - hold_steps + 1) / float(ramp_steps)
                    command = command * scale
            joint_positions = state.joint_positions.to(runtime.device)
            joint_velocities = state.joint_velocities.to(runtime.device)
            torso_pos, torso_quat = runtime.foot_kinematics.torso_pose_world_from_pelvis(
                root_pos, root_quat, joint_positions, runtime.joint_names
            )
            # Training URDF is rooted at torso_link, so projected_gravity & base_ang_vel
            # are expressed in torso_link frame.
            gravity_body = projected_gravity_body(torso_quat).to(runtime.device)
            if step == 0:
                if float(gravity_body[2]) > -0.80:
                    raise RuntimeError(
                        f"Refusing to activate policy: torso projected_gravity={gravity_body.tolist()} "
                        "is not upright (gz must be < -0.80). Check /g1/odometry orientation frame."
                    )
                g_pelvis_odom = projected_gravity_body(root_quat)
                g_pelvis_imu = projected_gravity_body(state.quaternion_wxyz)
                imu_odom_diff = float((g_pelvis_odom - g_pelvis_imu).abs().max())
                if imu_odom_diff > 0.25:
                    raise RuntimeError(
                        f"Refusing to activate policy: /g1/odometry gravity {g_pelvis_odom.tolist()} "
                        f"disagrees with G1 pelvis IMU gravity {g_pelvis_imu.tolist()} (max diff {imu_odom_diff:.3f}). "
                        "Check that /g1/odometry is in pelvis gravity-aligned frame (not upside-down LiDAR frame)."
                    )
            torso_rotation = quaternion_wxyz_to_matrix(torso_quat)
            pelvis_rotation = quaternion_wxyz_to_matrix(root_quat)
            # Transform pelvis IMU gyroscope into torso_link frame and account for waist angular rates.
            # In training URDF (torso -> pitch_y -> roll_x -> yaw_z -> pelvis), omega_torso = R_tp @ omega_pelvis - w_rel.
            r_torso_from_pelvis = torso_rotation.transpose(0, 1) @ pelvis_rotation
            q_wp = float(state.joint_positions[14])
            q_wr = float(state.joint_positions[13])
            dq_wy = float(state.joint_velocities[12])
            dq_wr = float(state.joint_velocities[13])
            dq_wp = float(state.joint_velocities[14])
            cy_p, sy_p = math.cos(q_wp), math.sin(q_wp)
            cr_r, sr_r = math.cos(q_wr), math.sin(q_wr)
            rot_y = torch.tensor([[cy_p, 0.0, sy_p], [0.0, 1.0, 0.0], [-sy_p, 0.0, cy_p]], dtype=torch.float64)
            rot_x = torch.tensor([[1.0, 0.0, 0.0], [0.0, cr_r, -sr_r], [0.0, sr_r, cr_r]], dtype=torch.float64)
            w_rel_torso = (
                torch.tensor([0.0, dq_wp, 0.0], dtype=torch.float64)
                + rot_y @ torch.tensor([dq_wr, 0.0, 0.0], dtype=torch.float64)
                + (rot_y @ rot_x) @ torch.tensor([0.0, 0.0, dq_wy], dtype=torch.float64)
            )
            torso_ang_vel = (r_torso_from_pelvis @ state.gyroscope.double() - w_rel_torso).float()
            lidar_pos = torso_pos.double() + torso_rotation @ mount_translation
            result = runtime.step(
                points_sensor=points,
                lidar_pos_world=lidar_pos.float(),
                lidar_quat_world_wxyz=torso_quat,
                root_pos_world=root_pos,
                root_quat_world_wxyz=root_quat,
                command=command,
                base_ang_vel=torso_ang_vel,
                gravity_body=gravity_body,
                linear_velocity_body=linear_velocity_body,
                joint_positions=joint_positions,
                joint_velocities=joint_velocities,
            )
            with target_lock:
                target_command["target"] = result["target_joint_positions"].detach().clone()
            step += 1
            if step == 1 or step % 100 == 0:
                action = result["action"].detach().cpu()
                print(
                    json.dumps(
                        {
                            "step": step,
                            "vx": float(command[0]),
                            "action_min": float(action.min()),
                            "action_max": float(action.max()),
                            "height_min": float(result["height_map"].min()),
                            "height_max": float(result["height_map"].max()),
                        }
                    ),
                    flush=True,
                )
            if args.max_steps > 0 and step >= args.max_steps:
                break
            next_time += loop_period
            delay = next_time - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_time = time.monotonic()
    finally:
        stop_event.set()
        publisher_thread.join(timeout=2.0)
        spin_thread.join(timeout=2.0)
        for subscription in subscriptions:
            node.destroy_subscription(subscription)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
