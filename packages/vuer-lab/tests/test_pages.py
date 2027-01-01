"""The pages of a merged evaluation: the score, one square for each start, and every start."""

import csv
import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from test_ledger import LIFT, ROOT, STORED
from test_plans import SEEDS, Shards

from vuer_lab import pages, playback
from vuer_lab.pages import OVERVIEW, interval

SCENE = """<mujoco><compiler angle="degree"/>
<asset>
  <texture name="wood" type="cube" builtin="flat" rgb1=".5 .3 .1" width="8" height="8"/>
  <texture name="tiles" type="2d" builtin="checker" width="8" height="4"/>
  <material name="wood" texture="wood"/>
  <material name="tiles" texture="tiles" texrepeat="5 5"/>
  <material name="gone" rgba="1 1 1 0"/>
  <mesh name="wedge" vertex="0 0 0 .2 0 0 0 .2 0 0 0 .2" texcoord="0 0 1 0 0 1 1 1"
        face="0 2 1 0 1 3 0 3 2 1 2 3"/>
  <hfield name="hill" nrow="2" ncol="2" size="1 1 .1 .1" elevation="0 1 .2 .6"/>
</asset>
<worldbody>
  <light pos="0 0 3" dir="0 0 -1"/>
  <camera name="first" pos="0 -3 1" xyaxes="1 0 0 0 0 1"/>
  <camera name="main" pos="3 0 1" xyaxes="0 1 0 0 0 1"/>
  <geom name="floor" type="plane" size="2 2 .1" material="tiles"/>
  <geom name="hill" type="hfield" hfield="hill" pos="0 1.6 .1"/>
  <geom name="hidden" type="sphere" size=".1" group="3"/>
  <geom name="clear" type="sphere" size=".1" material="gone"/>
  <geom name="wall" type="mesh" mesh="wedge" pos="0 9 0"/>
  <geom name="lamp" type="sphere" size=".1" pos="0 12 0"/>
  <body pos="-.6 0 .5" euler="0 0 30">
    <joint name="turn" axis="0 1 0" ref="40" pos=".1 0 0"/>
    <geom type="capsule" fromto="0 0 0 .3 0 .1" size=".04"/>
    <body pos=".3 0 .1">
      <joint type="slide" axis="1 0 0"/>
      <geom type="ellipsoid" size=".1 .05 .03" material="wood" euler="10 20 30"/>
    </body>
  </body>
  <body name="dice" pos=".3 .2 .6">
    <freejoint/>
    <geom type="box" size=".1 .08 .06" material="wood"/>
    <body pos="0 0 .2"><joint type="ball"/><geom type="sphere" size=".05"/></body>
  </body>
  <body name="hand" mocap="true" pos="0 .5 .5"><geom type="box" size=".1 .1 .02"/></body>
</worldbody></mujoco>"""


@STORED
class Pages(Shards):
    def merged(self, folders=None, **options):
        plan = self.plan()
        folders = folders or [self.score(plan, n) for n in range(3)]
        self.merge(plan, folders, **options)
        return self.files / "all"

    def read(self, *path):
        return json.loads((self.files / "all" / "/".join(path)).read_text())

    def test_the_page_has_the_score_and_a_square_for_each_start(self):
        out = self.merged(policy=self.policy)
        text = (out / "README.md").read_text()
        self.assertTrue(
            text.startswith("# 6 of 6 fair starts passed\n\n**100%**"), text
        )
        self.assertIn("| Starts | 7 |", text)
        self.assertIn("| Not fair, so they do not count | 1 |", text)
        self.assertNotIn("Why starts failed", text)
        self.assertEqual((out / "policy/lift.py").read_text(), LIFT)
        records = {
            r["attributes"]["seed"]: r for r in self.read("cicd.json")["records"]
        }
        self.assertEqual(len(records), len(SEEDS))
        self.assertEqual(records[2]["status"], "skipped")
        ninth = records[9]
        self.assertEqual((ninth["name"], ninth["status"]), ("Start 5", "passed"))
        self.assertEqual(ninth["attributes"]["row"], "1-10")
        self.assertEqual(ninth["attributes"]["column"], "5")
        self.assertEqual(ninth["attributes"]["folder"], "starts/passed/start-005")
        view = self.read(".dreamrc")["views"][0]
        self.assertEqual(view["title"], "6 of 6 fair starts passed")
        self.assertIn('episodes: "*/*/"', OVERVIEW)
        if ROOT:
            for file in (out, *out.rglob("*")):
                self.assertEqual(file.stat().st_uid, self.files.stat().st_uid, file)

    def test_every_start_has_its_curves(self):
        out = self.merged()
        self.assertEqual(len(list((out / "starts").glob("*/start-*"))), len(SEEDS))
        self.assertTrue((out / "starts/not_evaluated/start-004").is_dir())
        with (out / "starts/passed/start-001/steps.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(list(rows[0]), ["t", "height_m", "reward", "rise_m"])
        self.assertEqual(len(rows), 6)
        self.assertAlmostEqual(float(rows[2]["t"]), 0.02)
        self.assertEqual([float(row["height_m"]) for row in rows[:2]], [0.3, 0.9])
        told = self.read("starts/passed/start-001/episode.json")
        self.assertEqual(
            (told["seed"], told["verdict"], told["frames"]), (7, "passed", 6)
        )
        self.assertNotIn("sim", told)  # this simulator has no scene for a browser
        views = self.read("starts/.dreamrc")["views"]
        kinds = [view["view"] for view in views]
        self.assertEqual(kinds, ["metaPanel", "timeline", *["lineChart"] * 3])

    def test_an_unfinished_evaluation_says_so(self):
        plan = self.plan()
        out = self.merged([self.score(plan, 0), self.score(plan, 2)])
        text = (out / "README.md").read_text()
        self.assertTrue(
            text.startswith("# Not finished: 4 of 7 starts have a result\n")
        )
        self.assertNotIn("%", text)
        self.assertIn("| Without a result | 3 |", text)
        states = [record["status"] for record in self.read("cicd.json")["records"]]
        self.assertEqual(states.count("not_run"), 3)

    def test_a_policy_cannot_write_on_the_page(self):
        bad = "raise RuntimeError('` | [x](y) | `\\n# 100% passed')"
        self.policy.write_text(
            f"class Policy:\n    def __call__(self, now):\n        {bad}\n"
        )
        out = self.merged()
        text = (out / "README.md").read_text()
        self.assertTrue(text.startswith("# 0 of 6 fair starts passed\n"))
        self.assertEqual([line for line in text.splitlines() if line[:1] == "#"][1:], [
            "## Why starts failed", "## Failed starts", "## Files",
        ])  # fmt: skip
        self.assertIn("| `policy_error` | 6 |", text)
        row = next(line for line in text.splitlines() if line.startswith("| [1]("))
        self.assertEqual(row.count("`"), 2)
        self.assertEqual(row.replace("\\|", "").count("|"), 4)

    def test_another_policy_is_not_kept_as_the_one_that_was_scored(self):
        plan = self.plan()
        folders = [self.score(plan, n) for n in range(3)]
        other = self.files / "other.py"
        other.write_text(LIFT + "\n")
        with self.assertRaisesRegex(ValueError, "is not the policy of raise-1"):
            self.merge(plan, folders, policy=other)
        self.assertFalse((self.files / "all").exists())


for name in dir(Shards):  # they run with their own class
    if name.startswith("test_"):
        setattr(Pages, name, None)
del Shards


class Numbers(unittest.TestCase):
    def test_the_interval_of_a_pass_rate(self):
        low, high = interval(66, 100)
        self.assertEqual((round(low, 3), round(high, 3)), (0.563, 0.745))
        self.assertEqual(interval(5, 5)[1], 1.0)
        self.assertEqual(interval(0, 5)[0], 0.0)


@unittest.skipUnless(find_spec("mujoco"), "install mujoco")
class Playback(unittest.TestCase):
    def setUp(self):
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(SCENE)
        self.now = self.scene()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "playback"

    def scene(self, model=None):
        model = model or self.model
        return SimpleNamespace(model=model, data=self.mj.MjData(model))

    def play(self, track, *names):
        """Go through an episode of two steps for each name."""
        for name in names:
            track(self.now, 0)
            track(self.now, 1)
            track.save(name)
        return json.loads((self.out / playback.ABOUT).read_text())

    def test_the_scene_in_the_browser_moves_like_the_one_that_was_scored(self):
        data = self.now.data
        track = playback.Track(self.out)
        track(self.now, 0)
        data.qpos[:] = [0.9, 0.1, 0.4, 0.3, 0.7, 0.5, 0.5, -0.5, 0.5, 0.6, 0, 0.8, 0]
        data.mocap_pos[:], data.mocap_quat[:] = [1, 1, 1], [0.6, 0.8, 0, 0]
        self.mj.mj_forward(self.model, data)
        track(self.now, 1)
        track.save("seed-3")
        rows = np.load(self.out / "seed-3.npy")
        about = json.loads((self.out / playback.ABOUT).read_text())
        self.assertEqual(rows.shape, (2, 23))
        self.assertEqual(abs(about["camera"]["azimuth"]), 180.0)  # the one named main

        file = self.out / "model" / about["starts"]["seed-3"]
        shown = self.mj.MjModel.from_xml_path(str(file))
        now, at = self.mj.MjData(shown), 0
        for channel in about["channels"]:
            wide = len(channel.get("cols", "1"))
            if channel["kind"] == "joint":
                start = shown.joint(channel["mj"]).qposadr[0]
            else:
                start = shown.jnt_qposadr[shown.body(channel["mj"]).jntadr[0]]
            now.qpos[start : start + wide] = rows[1, at : at + wide]
            at += wide
        self.mj.mj_forward(shown, now)
        for b in range(self.model.nbody):
            name, old = self.model.body(b).name or f"body{b}", data.body(b)
            np.testing.assert_allclose(now.body(name).xpos, old.xpos, atol=1e-5)
            np.testing.assert_allclose(now.body(name).xmat, old.xmat, atol=1e-5)
        self.assertEqual(shown.ngeom, self.model.ngeom - 2)  # without hidden and clear
        self.assertEqual(about["left_out"], [])

    def export(self, model, **options):
        """What ``nearest`` left out, and the scene that a browser gets, at rest."""
        data = self.mj.MjData(model)
        self.mj.mj_forward(model, data)
        kept, left, files = playback.nearest(model, data, **options)
        self.out.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            (self.out / name).write_bytes(content)
        (self.out / "scene.xml").write_text(playback.scene_xml(model, kept))
        shown = self.mj.MjModel.from_xml_path(str(self.out / "scene.xml"))
        return (
            [name.partition(",")[0] for name in left],
            shown,
            sum(map(len, files.values())),
        )

    def test_a_mesh_keeps_its_look(self):
        """Each corner has the same point, normal and place in the picture as before."""

        def corners(model):
            data = self.mj.MjData(model)
            self.mj.mj_forward(model, data)
            at = next(g for g in range(model.ngeom) if model.geom_type[g] == 7)
            turn = data.geom_xmat[at].reshape(3, 3).T
            points = model.mesh_vert[model.mesh_face] @ turn + data.geom_xpos[at]
            normals = model.mesh_normal[model.mesh_facenormal] @ turn
            return points, normals, model.mesh_texcoord[model.mesh_facetexcoord]

        _, shown, _ = self.export(self.model)
        for new, old in zip(corners(shown), corners(self.model), strict=True):
            np.testing.assert_allclose(new, old, atol=1e-5)

    def test_a_heavy_robot_gets_coarser_and_loses_no_part(self):
        spec = self.mj.MjSpec()
        for n in range(3):
            mesh = spec.add_mesh(name=f"ball{n}")
            mesh.make_sphere(subdivision=4)
            mesh.scale = [0.03] * 3
            arm = spec.worldbody.add_body(pos=[n, 0, 0])
            arm.add_joint()
            arm.add_geom(type=self.mj.mjtGeom.mjGEOM_MESH, meshname=f"ball{n}")
        _, _, full = self.export(spec.compile())
        for share in (0.5, 0.01):  # not even the coarsest fits into the last
            left, shown, size = self.export(spec.compile(), budget=int(full * share))
            self.assertEqual((left, shown.ngeom), ([], 3))
            self.assertLess(size, full * 0.6)
            far = np.linalg.norm(shown.mesh_vert, axis=1)
            np.testing.assert_allclose(far, 0.03, atol=0.004)

    def test_far_things_are_left_out_when_everything_is_too_much(self):
        self.assertEqual(self.export(self.model)[0], [])
        self.assertEqual(self.export(self.model, budget=1600)[0], ["wall", "lamp"])
        self.assertEqual(self.export(self.model, budget=1800)[0], ["lamp"])

    def test_a_start_with_other_sizes_has_a_scene_of_its_own(self):
        track = playback.Track(self.out)
        about = self.play(track, "seed-1", "seed-2")
        self.assertEqual(about["starts"]["seed-1"], about["starts"]["seed-2"])
        self.model.geom("lamp").size[0] = 0.2
        about = self.play(track, "seed-3")
        self.assertNotEqual(about["starts"]["seed-1"], about["starts"]["seed-3"])
        self.now = self.scene(self.mj.MjModel.from_xml_string(SCENE))
        about = self.play(track, "seed-4")  # the same scene, built again
        self.assertEqual(about["starts"]["seed-1"], about["starts"]["seed-4"])
        other = SCENE.replace('vertex="0 0 0 .2', 'vertex="0 0 0 .4')
        self.now = self.scene(self.mj.MjModel.from_xml_string(other))
        self.assertNotIn("seed-5", self.play(track, "seed-5")["starts"])

    def test_the_shards_share_their_scenes(self):
        runs = [self.out.parent / name for name in ("a", "b", "c", "d")]
        for n, run in enumerate(runs):
            self.out = run / playback.FOLDER
            if n == 1:
                self.model.geom("lamp").size[0] = 0.2
            if n == 2:
                other = SCENE.replace('vertex="0 0 0 .2', 'vertex="0 0 0 .4')
                self.now = self.scene(self.mj.MjModel.from_xml_string(other))
            self.play(playback.Track(self.out), f"seed-{n}")
        (self.out / "model/more.png").symlink_to("/etc/hostname")
        with self.assertWarnsRegex(UserWarning, "there is a link in it"):
            found = pages._playbacks(self.out.parents[1] / "all", runs)
        self.assertEqual(
            [found[f"seed-{n}"][2]["path"] for n in range(3)],
            ["model/scene-1.xml", "model/scene-2.xml", "model-2/scene-1.xml"],
        )
        self.assertNotIn("seed-3", found)
        for _, _, model in found.values():
            at = self.out.parents[1] / "all" / model["path"]
            self.assertTrue(
                all((at.parent / file).is_file() for file in model["files"])
            )
            self.mj.MjModel.from_xml_path(str(at))

    def test_a_scene_that_cannot_be_written_only_ends_the_playback(self):
        self.out.parent.chmod(0o500)
        self.addCleanup(self.out.parent.chmod, 0o700)
        track = playback.Track(self.out if os.geteuid() else "/proc/no")
        with self.assertWarnsRegex(UserWarning, "No playback from here on"):
            track(self.now, 0)
        track(self.now, 1)
        track.save("seed-3")
        other = playback.Track(self.out)  # another simulator
        other(SimpleNamespace(model=object()), 0)
        other.save("seed-3")
