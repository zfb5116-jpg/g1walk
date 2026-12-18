from pathlib import Path

import mujoco

model_path = Path(__file__).resolve().parents[1] / "assets/mujoco/g1.xml"
model = mujoco.MjModel.from_xml_path(str(model_path))
data = mujoco.MjData(model)
if model.nkey:
    mujoco.mj_resetDataKeyframe(model, data, 0)
else:
    mujoco.mj_resetData(model, data)
for _ in range(1000):
    mujoco.mj_step(model, data)
print(f"MuJoCo loaded G1: nq={model.nq}, nv={model.nv}, actuators={model.nu}")
print(f"1 second simulation: base_z={data.qpos[2]:.3f} m, base_speed={data.qvel[0]:.3f} m/s")
