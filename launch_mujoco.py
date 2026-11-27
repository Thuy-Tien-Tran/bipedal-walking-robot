import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("./joints.xml")
mujoco.viewer.launch(model)