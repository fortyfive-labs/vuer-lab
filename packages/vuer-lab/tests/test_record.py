import numpy as np
import pytest
from vuer_lab.record import Playback, Recorder, Recording

POSE = "/objects/cube/pose"
CTRL = "/robot/arm/ctrl"
EXTRA = "/objects/new/pose"


def episode():
    writer = Recorder(metadata={"seed": 7})
    value = np.zeros(1)
    for i in range(3):
        value[0] = i
        writer.add({POSE: value, CTRL: [i + 1]}, time=1 + 0.2 * i)
    return writer


class Target:
    tick_s = 0.1

    def __init__(self):
        self.channel_sizes = {EXTRA: 1, CTRL: 1, POSE: 1}
        self.state = {EXTRA: [10]}
        self.events = []

    def restore_measured(self, row):
        self.events.append("restore")
        self.state.update(row["state"])
        return self.state[POSE].item()

    def step(self, action, *, dt_s):
        self.events.append("step")
        self.state[POSE] += action[CTRL] * dt_s
        return self.state[POSE].item()


def test_restore_by_name_leaves_added_entity_alone():
    demo = episode().recording()
    target = Target()
    p = Playback(demo, target)
    assert p.missing == [EXTRA] and p.unused == []
    assert list(p.kinematic()) == [0, 1, 2]
    assert target.events == ["restore"] * 3
    assert target.state[EXTRA] == [10]
    assert demo.sample(1.3)[POSE].item() == 1
    assert demo.sample(-1)[POSE].item() == 0
    assert demo.sample(3)[POSE].item() == 2


def test_controls_advance_physics_without_overwriting_result():
    target = Target()
    demo = episode().recording()
    assert list(Playback(demo, target).resimulate()) == pytest.approx([0.2, 0.6])
    assert target.events == ["restore", "step", "step"]
    assert demo.frame(0)[POSE].item() == 0


def test_validate_before_restoring_target():
    target = Target()
    demo = episode().recording()
    target.tick_s = 0.12
    with pytest.raises(ValueError, match="whole number"):
        list(Playback(demo, target).resimulate())
    del target.channel_sizes[CTRL]
    with pytest.raises(ValueError, match="controls"):
        list(Playback(demo, target).resimulate())
    target.channel_sizes[POSE] = 2
    with pytest.raises(ValueError, match="Width"):
        Playback(demo, target)
    assert target.events == []


def test_reject_inconsistent_samples():
    writer = episode()
    for row, t in [
        ({POSE: [0]}, 2),
        ({POSE: [0], CTRL: [1]}, 1),
        ({POSE: [0], CTRL: [np.nan]}, 2),
    ]:
        with pytest.raises(ValueError):
            writer.add(row, t)


def test_parquet_and_legacy(tmp_path):
    pytest.importorskip("pyarrow")
    yaml = pytest.importorskip("yaml")
    path = episode().save(tmp_path / "run")
    with pytest.raises(FileExistsError):
        episode().save(path)
    assert Recording.open(path).metadata == {"seed": 7}
    manifest = path / "composition.yaml"
    data = yaml.safe_load(manifest.read_text())
    data["format"] = "rigs.recording/1"
    manifest.write_text(yaml.safe_dump(data))
    assert Recording.open(path).columns[POSE].tolist() == [[0], [1], [2]]
    data["columns"][POSE]["size"] = 2
    manifest.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="layout"):
        Recording.open(path)


def test_demo_actions_keep_timing_and_copy_controls():
    writer = Recorder()
    for i, t in enumerate([1.5, 1.55, 1.7]):
        writer.add({POSE: [i], CTRL: [i, 2], "/hand/ctrl": [-i]}, t)
    demo = writer.recording()
    rows = list(demo.actions())
    assert [dt for _, dt in rows] == pytest.approx([0.05, 0.15])
    assert set(rows[0][0]) == {CTRL, "/hand/ctrl"}
    assert rows[1][0][CTRL].tolist() == [1, 2]
    rows[0][0][CTRL][0] = 99
    assert demo.frame(0)[CTRL][0] == 0
    assert set(next(demo.actions(CTRL))[0]) == {CTRL}
    for channels in [(CTRL, CTRL), (POSE,), (CTRL, "/missing/ctrl")]:
        with pytest.raises(ValueError):
            next(demo.actions(*channels))


def test_demo_actions_require_controls_and_an_interval():
    writer = Recorder()
    writer.add({CTRL: [0]}, 0)
    with pytest.raises(ValueError, match="two frames"):
        next(writer.recording().actions())
    writer = Recorder()
    writer.add({POSE: [0]}, 0)
    writer.add({POSE: [1]}, 1)
    with pytest.raises(ValueError, match="control channels"):
        next(writer.recording().actions())
