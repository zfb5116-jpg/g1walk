"""Unitree G1 low-level DDS adapter used by the deployment entrypoint."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import torch


@dataclass
class G1LowState:
    timestamp: float
    joint_positions: torch.Tensor
    joint_velocities: torch.Tensor
    joint_efforts: torch.Tensor
    quaternion_wxyz: torch.Tensor
    gyroscope: torch.Tensor
    accelerometer: torch.Tensor
    mode_machine: int


def projected_gravity_body(quaternion_wxyz: torch.Tensor) -> torch.Tensor:
    """Rotate world gravity ``[0, 0, -1]`` into the body frame.

    Matches Isaac Lab ``quat_apply_inverse(q, [0, 0, -1]) = -R(q)^T[:, 2]``:
    pitching forward (+Y rotation) yields positive ``g_x``; rolling right
    (+X rotation) yields negative ``g_y``.
    """
    w, x, y, z = quaternion_wxyz.reshape(4).float()
    norm = torch.sqrt(w * w + x * x + y * y + z * z).clamp_min(1.0e-8)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return torch.stack(
        (
            2.0 * (w * y - x * z),
            -2.0 * (y * z + w * x),
            -(1.0 - 2.0 * (x * x + y * y)),
        )
    )


class UnitreeG1IO:
    """Thread-safe Unitree SDK2 Python bridge.

    The process intentionally does not switch the robot into a high-level
    locomotion mode. Put G1 into the supported debug/PR low-level mode first.
    """

    LOW_CMD_TOPIC = "rt/lowcmd"
    LOW_STATE_TOPIC = "rt/lowstate"

    def __init__(
        self,
        network_interface: str,
        joint_mapping_training_to_sdk: list[int],
        domain_id: int = 0,
    ):
        try:
            from unitree_sdk2py.core.channel import (
                ChannelFactoryInitialize,
                ChannelPublisher,
                ChannelSubscriber,
            )
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
            from unitree_sdk2py.utils.crc import CRC
        except ImportError as exc:
            raise RuntimeError(
                "Unitree SDK2 Python is required for real-robot actuation. "
                "Install unitree_sdk2_python in the robot runtime environment."
            ) from exc

        self._low_cmd_type = LowCmd_
        self._default_cmd = unitree_hg_msg_dds__LowCmd_
        self._crc = CRC()
        self.training_to_sdk = [int(index) for index in joint_mapping_training_to_sdk]
        # Training URDF (g1_29dof_torsobase_simplified.urdf) is rooted at torso_link
        # with waist joints reversed (torso -> waist_roll -> waist_yaw -> pelvis) while
        # keeping positive axes, so waist_yaw/roll/pitch (training indices 12, 13, 14)
        # have opposite sign to Unitree G1 hardware SDK2 (pelvis -> torso).
        self.training_joint_signs = [
            -1.0 if index in (12, 13, 14) else 1.0 for index in range(29)
        ]
        self._lock = threading.Lock()
        self._state: G1LowState | None = None

        ChannelFactoryInitialize(int(domain_id), network_interface)
        self._publisher = ChannelPublisher(self.LOW_CMD_TOPIC, LowCmd_)
        self._publisher.Init()
        self._subscriber = ChannelSubscriber(self.LOW_STATE_TOPIC, LowState_)
        self._subscriber.Init(self._on_state, 1)

    def _on_state(self, message) -> None:
        motors = message.motor_state
        positions = [0.0] * 29
        velocities = [0.0] * 29
        efforts = [0.0] * 29
        for training_index, sdk_index in enumerate(self.training_to_sdk):
            motor = motors[sdk_index]
            sign = self.training_joint_signs[training_index]
            positions[training_index] = sign * float(motor.q)
            velocities[training_index] = sign * float(motor.dq)
            efforts[training_index] = sign * float(motor.tau_est)
        imu = message.imu_state
        state = G1LowState(
            timestamp=time.monotonic(),
            joint_positions=torch.tensor(positions, dtype=torch.float32),
            joint_velocities=torch.tensor(velocities, dtype=torch.float32),
            joint_efforts=torch.tensor(efforts, dtype=torch.float32),
            quaternion_wxyz=torch.tensor(
                [float(value) for value in imu.quaternion], dtype=torch.float32
            ),
            gyroscope=torch.tensor(
                [float(value) for value in imu.gyroscope], dtype=torch.float32
            ),
            accelerometer=torch.tensor(
                [float(value) for value in imu.accelerometer], dtype=torch.float32
            ),
            mode_machine=int(message.mode_machine),
        )
        with self._lock:
            self._state = state

    def state(self) -> G1LowState:
        with self._lock:
            state = self._state
        if state is None:
            raise RuntimeError("No G1 low-state packet has been received yet")
        return state

    def send_pd(
        self,
        target_joint_positions: torch.Tensor,
        kp: torch.Tensor,
        kd: torch.Tensor,
        torque_feedforward: torch.Tensor | None = None,
    ) -> None:
        """Publish one 29-DoF position-PD command in training joint order."""
        state = self.state()
        target = target_joint_positions.detach().cpu().float().reshape(-1)
        gains_p = kp.detach().cpu().float().reshape(-1)
        gains_d = kd.detach().cpu().float().reshape(-1)
        feedforward = (
            torch.zeros(29)
            if torque_feedforward is None
            else torque_feedforward.detach().cpu().float().reshape(-1)
        )
        if any(tensor.numel() != 29 for tensor in (target, gains_p, gains_d, feedforward)):
            raise ValueError("G1 PD command vectors must all have 29 elements")

        command = self._default_cmd()
        command.mode_pr = 0
        command.mode_machine = state.mode_machine
        motors = command.motor_cmd
        for training_index, sdk_index in enumerate(self.training_to_sdk):
            motor = motors[sdk_index]
            sign = self.training_joint_signs[training_index]
            motor.mode = 1
            motor.q = sign * float(target[training_index])
            motor.dq = 0.0
            motor.kp = float(gains_p[training_index])
            motor.kd = float(gains_d[training_index])
            motor.tau = sign * float(feedforward[training_index])
        command.crc = int(self._crc.Crc(command))
        self._publisher.Write(command)

