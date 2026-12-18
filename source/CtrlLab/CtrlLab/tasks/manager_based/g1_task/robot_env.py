import os
from typing import Sequence

import torch
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg, VecEnvStepReturn
from isaaclab.utils.math import quat_apply_inverse

from .manager import CtrlLabActionManager


class RobotEnv(ManagerBasedRLEnv):
    def __init__(self, cfg: ManagerBasedRLEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.asset: Articulation = self.scene["robot"]
        self.masses = torch.sum(self.asset.root_physx_view.get_masses(), dim=-1).to(self.device)

        # feet buffer
        feet_body_names = getattr(cfg, "feet_body_names", ".*foot")
        self.feet_id_b, feet_names = self.asset.find_bodies(feet_body_names)
        self.num_feet = len(self.feet_id_b)
        if self.num_feet == 0:
            raise ValueError(f"No foot bodies matched feet_body_names={feet_body_names!r}; got {feet_names}.")
        self.feet_pos_b = torch.zeros(self.num_envs, self.num_feet, 3, dtype=torch.float32, device=self.device)
        self.prev_feet_pos_b = torch.zeros_like(self.feet_pos_b)
        self.feet_vel_b = torch.zeros_like(self.feet_pos_b)
        self._debounced_contact_ready = False
        self._debounced_cache_token = -1

    def _reset_idx(self, env_ids: Sequence[int]):
        super()._reset_idx(env_ids)
        self.update_feet_state()
        self.prev_feet_pos_b[env_ids] = self.feet_pos_b[env_ids]
        self.feet_vel_b[env_ids] = 0.0
        self.reset_debounced_contact_state(env_ids)

    def load_managers(self):
        super().load_managers()
        self.action_manager = CtrlLabActionManager(self.cfg.actions, self)

    def update_feet_state(self):
        base_quat = self.asset.data.root_quat_w.unsqueeze(1).expand(-1, self.num_feet, -1)
        base_pos_w = self.asset.data.root_pos_w.unsqueeze(1)
        feet_pos_w = self.asset.data.body_pos_w[:, self.feet_id_b, :]
        self.feet_pos_b[:] = quat_apply_inverse(base_quat, feet_pos_w - base_pos_w)
        self.feet_vel_b[:] = (self.feet_pos_b - self.prev_feet_pos_b) / self.step_dt

    def _init_debounced_contact_state(self) -> None:
        """Allocate shared hysteresis state for the two contact sensor feet."""
        sensor = self.scene.sensors.get("contact_forces")
        if sensor is None:
            self._debounced_contact_ready = False
            return
        foot_names = [self.asset.body_names[int(i)] for i in self.feet_id_b]
        sensor_names = list(sensor.body_names)
        if any(name not in sensor_names for name in foot_names):
            self._debounced_contact_ready = False
            return
        self._debounced_contact_sensor_ids = [
            sensor_names.index(name) for name in foot_names
        ]
        self._debounced_on_force = float(os.environ.get("G1_CONTACT_ON_FORCE", "15.0"))
        self._debounced_off_force = float(os.environ.get("G1_CONTACT_OFF_FORCE", "5.0"))
        self._debounced_on_steps = max(
            1, int(round(float(os.environ.get("G1_CONTACT_ON_TIME", "0.04")) / self.step_dt))
        )
        self._debounced_off_steps = max(
            1, int(round(float(os.environ.get("G1_CONTACT_OFF_TIME", "0.04")) / self.step_dt))
        )
        shape = (self.num_envs, len(self.feet_id_b))
        self.debounced_foot_contact = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.debounced_touchdown = torch.zeros_like(self.debounced_foot_contact)
        self.debounced_touchup = torch.zeros_like(self.debounced_foot_contact)
        self._debounced_on_count = torch.zeros(shape, dtype=torch.long, device=self.device)
        self._debounced_off_count = torch.zeros(shape, dtype=torch.long, device=self.device)
        self.debounced_air_time = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self.debounced_contact_time = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self._debounced_last_touch_step = torch.full(
            (self.num_envs,), -1, dtype=torch.long, device=self.device
        )
        self.debounced_step_interval_s = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self.debounced_time_since_touchdown = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._debounced_step_index = 0
        self._debounced_cache_token = -1
        self._debounced_contact_ready = True

    def reset_debounced_contact_state(self, env_ids: Sequence[int]) -> None:
        if not getattr(self, "_debounced_contact_ready", False):
            return
        if isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).reshape(-1)
        self.debounced_foot_contact[ids] = False
        self.debounced_touchdown[ids] = False
        self.debounced_touchup[ids] = False
        self._debounced_on_count[ids] = 0
        self._debounced_off_count[ids] = 0
        self.debounced_air_time[ids] = 0.0
        self.debounced_contact_time[ids] = 0.0
        self._debounced_last_touch_step[ids] = -1
        self.debounced_step_interval_s[ids] = 0.0
        self.debounced_time_since_touchdown[ids] = 0.0
        self._debounced_cache_token = -1

    def update_debounced_contact_state(self) -> None:
        """Update shared 15N-on / 5N-off, two-frame-confirmed foot contacts.

        All functions called in the same control step share this snapshot.
        Training rewards and evaluation use the same state fields, eliminating
        event chatter around a one-Newton threshold.
        """
        if not getattr(self, "_debounced_contact_ready", False):
            self._init_debounced_contact_state()
        if not getattr(self, "_debounced_contact_ready", False):
            return
        token = int(self.common_step_counter)
        if token == self._debounced_cache_token:
            return
        sensor = self.scene.sensors["contact_forces"]
        force = sensor.data.net_forces_w[
            :, self._debounced_contact_sensor_ids, :
        ].norm(dim=-1)
        state = self.debounced_foot_contact
        raw_on = force >= self._debounced_on_force
        raw_off = force <= self._debounced_off_force
        self._debounced_on_count[:] = torch.where(
            raw_on & ~state, self._debounced_on_count + 1, torch.zeros_like(self._debounced_on_count)
        )
        self._debounced_off_count[:] = torch.where(
            raw_off & state, self._debounced_off_count + 1, torch.zeros_like(self._debounced_off_count)
        )
        turn_on = (~state) & (self._debounced_on_count >= self._debounced_on_steps)
        turn_off = state & (self._debounced_off_count >= self._debounced_off_steps)
        updated = (state | turn_on) & ~turn_off
        state[:] = updated
        self.debounced_touchdown[:] = turn_on
        self.debounced_touchup[:] = turn_off
        self.debounced_air_time[:] = torch.where(
            updated, torch.zeros_like(self.debounced_air_time), self.debounced_air_time + self.step_dt
        )
        self.debounced_contact_time[:] = torch.where(
            updated, self.debounced_contact_time + self.step_dt, torch.zeros_like(self.debounced_contact_time)
        )

        any_touchdown = turn_on.any(dim=1)
        interval = torch.zeros_like(self.debounced_step_interval_s)
        valid_interval = any_touchdown & (self._debounced_last_touch_step >= 0)
        interval[valid_interval] = (
            self._debounced_step_index - self._debounced_last_touch_step[valid_interval]
        ).to(dtype=interval.dtype) * self.step_dt
        self.debounced_step_interval_s[:] = interval
        self._debounced_last_touch_step[any_touchdown] = self._debounced_step_index
        self.debounced_time_since_touchdown[:] = torch.where(
            any_touchdown,
            torch.zeros_like(self.debounced_time_since_touchdown),
            self.debounced_time_since_touchdown + self.step_dt,
        )
        self._debounced_step_index += 1
        self._debounced_cache_token = token

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        self.prev_feet_pos_b[:] = self.feet_pos_b
        self.update_feet_state()
        result = super().step(action)
        visual_batch = getattr(self, "_g1_visual_training_batch", None)
        if visual_batch is not None and len(result) == 5 and isinstance(result[4], dict):
            n_samples = min(64, int(action.shape[0]))
            ids = torch.arange(n_samples, device=action.device)
            result[4]["visual_training"] = {
                key: value[ids] if value.ndim > 0 and value.shape[0] == action.shape[0] else value
                for key, value in visual_batch.items()
            }
        return result
