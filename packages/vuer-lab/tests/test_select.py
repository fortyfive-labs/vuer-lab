import json

import numpy as np
import pytest
from vuer_lab.cli import main
from vuer_lab.record import Playback, Recorder


def test_select_state():
    writer = Recorder(metadata={"joint_order": {"arm": ["a", "b"]}})
    writer.add(
        {
            "/entities/cube/pose": [1],
            "/entities/cube2/pose": [2],
            "/robots/arm/joints": [3, 4],
            "/robots/arm/joints:vel": [5, 6],
            "/robots/arm/ctrl": [7],
        },
        time=0,
    )
    demo = writer.recording()
    view = demo.select(entity="cube", joint="arm/b")
    assert set(view.columns) == {
        "/entities/cube/pose",
        "/robots/arm/joints/b",
        "/robots/arm/joints/b:vel",
    }
    np.testing.assert_equal(view.columns["/robots/arm/joints/b"], [[4]])
    assert set(demo.select(robot="arm").columns) == {
        "/robots/arm/joints",
        "/robots/arm/joints:vel",
    }
    with pytest.raises(KeyError):
        demo.select(joint="arm/missing")
    demo.metadata["capture"] = "observations"
    with pytest.raises(ValueError, match="observations"):
        Playback(demo, None)


def test_check(tmp_path, capsys):
    policy, provider = tmp_path / "manifest.json", tmp_path / "provider.json"
    spec = {
        "interface": "example/1",
        "action": {"width": 7},
        "runner": {"action_hz": 50},
        "robot": {"order": ["a", "b"]},
    }
    policy.write_text(json.dumps({"format": "policy-package/1", "requires": spec}))
    provider.write_text(json.dumps(spec))
    main(["verify-policy", str(policy), str(provider)])
    spec["action"]["width"] = 8
    spec["runner"]["action_hz"] = 25
    spec["robot"]["order"].reverse()
    provider.write_text(json.dumps(spec))
    with pytest.raises(SystemExit) as error:
        main(["verify-policy", str(policy), str(provider)])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert all(
        k in message for k in ["action.width", "runner.action_hz", "robot.order[0]"]
    )
