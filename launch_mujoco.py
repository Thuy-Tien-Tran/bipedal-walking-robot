import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("./demo.xml")
mujoco.viewer.launch(model)