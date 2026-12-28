from types import SimpleNamespace

import numpy as np
import pytest
from vuer_env.spaces import JointSpace
from vuer_lab.task_recording import Measured


@pytest.fixture
def task():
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
    return env


def test_command_and_measured_axes(task):
    env = task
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


@pytest.mark.parametrize("save", [False, True])
def test_tracks_receive_only_real_actions(task, save):
    from unittest.mock import Mock

    channels = {}
    tracks = Mock(side_effect=lambda name: channels.setdefault(name, Mock()))
    run = SimpleNamespace(tracks=tracks)
    measured = Measured(task, "bot", dash=run, save=save)
    assert (measured.writer is not None) == save
    measured.step(np.array([0.01]))
    channels["robots/bot/ctrl"].append.assert_called_once_with(_ts=0.0, value=[0.01])
    assert channels["robots/bot/joints"].append.call_count == 1
    result = measured.finish()
    assert (result is not None) == save
    assert channels["robots/bot/ctrl"].append.call_count == 1
    for topic in ["robots/bot/joints", "entities/cube/pose"]:
        rows = [c.kwargs for c in channels[topic].append.call_args_list]
        assert [r["_ts"] for r in rows] == [0.0, task.scene.data.time]
        if save:
            np.testing.assert_equal(
                [r["value"] for r in rows], result.columns["/" + topic]
            )
    tracks.flush.assert_called_once_with()


def test_dash_requires_project():
    from vuer_lab.dash import trajectory_run

    with pytest.raises(ValueError, match="NAMESPACE/PROJECT"):
        with trajectory_run("team", "task", 0):
            pytest.fail("invalid project")


def test_cli_passes_open_run_to_unroll(monkeypatch, tmp_path, capsys):
    import json
    from contextlib import nullcontext
    from unittest.mock import Mock

    from vuer_lab.cli import main

    run = SimpleNamespace(id="test-run")
    start = Mock(return_value=nullcontext(run))
    record = Mock(return_value={"length": 1})
    monkeypatch.setattr("vuer_lab.dash.trajectory_run", start)
    monkeypatch.setattr("vuer_lab.unroll.unroll", record)
    main(
        [
            "--bundle",
            str(tmp_path),
            "--task",
            "lift",
            "unroll",
            "nop",
            "--dash",
            "team/project",
        ]
    )
    start.assert_called_once_with("team/project", "lift", 0)
    assert record.call_args.kwargs["dash"] is run
    assert record.call_args.kwargs["directory"] is None
    assert json.loads(capsys.readouterr().out) == {"length": 1, "dash_id": "test-run"}
