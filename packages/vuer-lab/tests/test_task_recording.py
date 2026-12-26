from types import SimpleNamespace

import numpy as np
import pytest
from vuer_env.spaces import JointSpace
from vuer_lab.task_recording import Measured


def test_command_and_measured_axes():
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <body><joint name="arm"/><joint name="finger" type="slide"/>
        <geom type="sphere" size=".02"/></body>
      <body name="cube"><freejoint/><geom type="box" size=".02 .02 .02"/></body>
    </worldbody></mujoco>""")
    data = mj.MjData(model)
    env = SimpleNamespace(
        scene=SimpleNamespace(model=model, data=data),
        action_space=JointSpace(["finger"], np.array([0.0]), np.array([1.0])),
        step=lambda action: mj.mj_step(model, data),
    )
    measured = Measured(env, "bot")
    measured.step(np.array([0.01]))
    demo = measured.finish()
    assert len(demo) == 2
    signals = demo.metadata["signals"]
    assert signals["robots.bot.joints.finger.position.target"]["unit"] == "m"
    assert signals["robots.bot.joints.arm.position.measured"]["unit"] == "rad"
    view = demo.select(entity="cube", joint="bot/finger")
    assert len(view.metadata["signals"]) == 2
    binding = view.metadata["signals"]["robots.bot.joints.finger.position.measured"]
    assert binding["width"] == 1 and binding["index"] == 0
    np.testing.assert_equal(view.columns["/entities/cube/pose"][0, 3:], [0, 0, 0, 1])
    env.action_space = JointSpace(["absent"], np.array([0.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="Action names"):
        Measured(env, "bot")
