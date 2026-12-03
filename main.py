import mujoco
import numpy as np
from PIL import Image
import time
import mujoco.viewer
# from IPython.display import display
# import cv2


def show(label):
    with np.printoptions(precision=5, floatmode='fixed', suppress=True):
        print(f"\n--- {label} ---")
        print(f"time = {data.time: .3f}")
        print(f"qpos = {data.qpos}")
        print(f"qvel = {data.qvel}")
        print(f"qacc = {data.qacc}")

def take_snapshot(model, data):
    mujoco.mj_forward(model, data)

    with mujoco.Renderer(model) as renderer:
        renderer.update_scene(data)
        image = Image.fromarray(renderer.render())
    return image

def run_viewer(model, data, period=5.0):
    end_time = data.time + period

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running() and data.time < end_time:
            start = time.perf_counter()

            mujoco.mj_step(model, data)
            viewer.sync()

            elapsed = time.perf_counter() - start
            time.sleep(max(0, model.opt.timestep - elapsed))

def run_viewer_2(model, data):
    next_report = 0.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            start = time.perf_counter()

            mujoco.mj_step(model, data)
            
            if data.time >= next_report:
                x, y, z = data.qpos[:3]
                print(f"t={data.time:.2f} s | pos=({x:.2f}, {y:.2f}, {z:.2f})")
                next_report += 0.5

            viewer.sync()

            elapsed = time.perf_counter() - start
            time.sleep(max(0, model.opt.timestep - elapsed))


model = mujoco.MjModel.from_xml_path("./demo.xml")

data = mujoco.MjData(model)

mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)
run_viewer_2(model, data)

# mujoco.mj_forward(model, data)
# print(f"Simulation time 1: {data.time:.3f} s")
# image = take_snapshot(model, data)
# image.show()

# mujoco.mj_step(model, data)
# print(f"Simulation time 2: {data.time:.3f} s")
# image = take_snapshot(model, data)
# image.show()

# target_time = data.time + 0.4
# while data.time < target_time:
#     mujoco.mj_step(model, data)
# print(f"Simulation time 3: {data.time:.3f} s")
# image = take_snapshot(model, data)
# image.show()

# mujoco.mj_resetData(model, data)

# mujoco.mj_kinematics(model, data)
# show("kinematic")

# mujoco.mj_forward(model, data)
# show("forward")

# mujoco.mj_step(model, data)
# show("step")

# with mujoco.Renderer(model) as renderer:
#     renderer.update_scene(data)
#     image = Image.fromarray(renderer.render())
# image.show()

