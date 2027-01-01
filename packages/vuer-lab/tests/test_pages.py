"""The pages of a merged evaluation: the score, one square for each start, and every start."""

import csv
import ctypes
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import warnings
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_ledger import LIFT, ROOT, STORED
from test_plans import SEEDS, Shards

from vuer_lab import mujoco_scene, pages, playback
from vuer_lab.pages import OVERVIEW, between, interval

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
  <light mode="targetbody" target="dice" pos="2 1 3" castshadow="false"/>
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
  <body name="cart" pos="1 1 1"><joint name="joint1" type="slide"/>
    <geom type="box" size=".1 .1 .1" material="tiles" rgba="1 0 0 .5"/></body>
  <body name="frame"><joint name="unseen"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
  <site name="goal" type="cylinder" size=".1 .01" pos=".5 .5 0" rgba="0 1 0 .5"/>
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

    def test_a_bad_playback_or_page_does_not_cost_the_score(self):
        plan = self.plan()
        folders = [self.score(plan, n) for n in range(3)]
        seeds = [seed for shard in plan["shards"] for seed in shard][:5]
        about = {"files": [], "channels": [], "camera": None, "away": 0, "hidden": []}
        kept = ["", "[]", '{"files": []}', json.dumps(about), json.dumps(about)]
        for seed, text in zip(seeds, kept, strict=True):
            run = next(
                f
                for f, part in zip(folders, plan["shards"], strict=True)
                if seed in part
            )
            at = run / playback.FOLDER
            at.mkdir(exist_ok=True)
            (at / f"seed-{seed}.json").write_text(text)
            (at / f"seed-{seed}.npy").write_bytes(b"")
        with self.assertWarnsRegex(UserWarning, "No playback of start 1"):
            answer = self.merge(plan, folders)
        self.assertEqual(answer["rate"], 1.0)
        self.assertEqual(len(list((self.files / "all/starts").glob("*/start-*"))), 7)
        shutil.rmtree(self.files / "all")
        with (
            patch("vuer_lab.pages._grid", side_effect=OSError("the disk is full")),
            self.assertWarnsRegex(UserWarning, "the disk is full"),
        ):
            self.assertEqual(self.merge(plan, folders), answer)
        self.assertEqual((self.files / "all/reward.txt").read_text(), "1.0\n")
        if ROOT:
            self.assertEqual(
                (self.files / "all/reward.txt").stat().st_uid, self.files.stat().st_uid
            )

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
        bad = "raise RuntimeError('` | [x](y) | `\\n# 100% passed \\\\| ![](z)')"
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
        self.assertEqual(row.count("|"), 4)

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
        self.assertEqual(between(1000, 1000), "95% interval over 99% to 100%")

    def test_a_rate_is_100_percent_only_without_an_exception(self):
        shown = [pages.percent(rate) for rate in (1.0, 0.999, 0.66, 0.001, 0.0)]
        self.assertEqual(shown, ["100%", "over 99%", "66%", "under 1%", "0%"])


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
        return [json.loads((self.out / f"{name}.json").read_text()) for name in names]

    def open(self, about):
        """The scene that a browser gets."""
        file = self.out / "model" / about["files"][0]
        return self.mj.MjModel.from_xml_path(str(file))

    def copy(self, model, **options):
        """The scene in its copy, and how many geoms and bytes it lacks and has."""
        export = mujoco_scene.Exporter(**options)
        files = export(model)
        self.out.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            (self.out / name).write_bytes(content)
        shown = self.mj.MjModel.from_xml_path(str(self.out / next(iter(files))))
        away = [model.geom(g).name for g in sorted(export.away)]
        return shown, away, sum(map(len, files.values()))

    def test_the_scene_in_the_browser_moves_like_the_one_that_was_scored(self):
        data = self.now.data
        track = playback.Track(self.out)
        track(self.now, 0)
        data.qpos[:13] = [0.9, 0.1, 0.4, 0.3, 0.7, 0.5, 0.5, -0.5, 0.5, 0.6, 0, 0.8, 0]
        data.qpos[13] = 0.2
        data.mocap_pos[:], data.mocap_quat[:] = [1, 1, 1], [0.6, 0.8, 0, 0]
        self.mj.mj_forward(self.model, data)
        track(self.now, 1)
        track.save("seed-3")
        rows = np.load(self.out / "seed-3.npy")
        about = json.loads((self.out / "seed-3.json").read_text())
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o700)
        self.assertEqual(rows.shape, (2, 24))  # without the joint of nothing
        self.assertEqual(abs(about["camera"]["azimuth"]), 180.0)  # the one named main
        self.assertEqual((about["away"], about["hidden"]), (0, []))

        shown = self.open(about)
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
            if name != "frame":
                np.testing.assert_allclose(now.body(name).xpos, old.xpos, atol=1e-5)
                np.testing.assert_allclose(now.body(name).xmat, old.xmat, atol=1e-5)
        rest = mujoco_scene.at_rest(self.model)
        np.testing.assert_allclose(now.light_xdir, rest.light_xdir, atol=1e-5)
        self.assertEqual(shown.light_castshadow.tolist(), [1, 0])
        # Without the hidden one, and with the site. The clear one could be shown later.
        self.assertEqual(shown.ngeom, self.model.ngeom - 1 + 1)
        # The view takes the colour of a material before the one of the geom.
        red = np.flatnonzero((shown.mat_rgba[:, :3] == [1, 0, 0]).all(1))
        self.assertEqual(shown.mat_rgba[red].tolist(), [[1, 0, 0, 0.5]])
        self.assertEqual((shown.geom_matid == red[0]).sum(), 1)
        self.assertGreaterEqual(shown.mat_texid[red[0]].max(), 0)

    def test_a_mesh_and_a_terrain_keep_their_look(self):
        """Each corner has the same point, normal and place in the picture as before."""

        def corners(model):
            data = self.mj.MjData(model)
            self.mj.mj_forward(model, data)
            at = next(g for g in range(model.ngeom) if model.geom_type[g] == 7)
            turn = data.geom_xmat[at].reshape(3, 3).T
            points = model.mesh_vert[model.mesh_face] @ turn + data.geom_xpos[at]
            normals = model.mesh_normal[model.mesh_facenormal] @ turn
            hill = next(g for g in range(model.ngeom) if model.geom_type[g] == 1)
            heights = (
                model.hfield_data * model.hfield_size[0, 2] + data.geom_xpos[hill, 2]
            )
            return (
                points,
                normals,
                model.mesh_texcoord[model.mesh_facetexcoord],
                heights,
            )

        self.model.hfield_data[:] = [0.2, 0.3, 0.6, 0.4]  # not from 0 to 1
        for new, old in zip(
            corners(self.copy(self.model)[0]), corners(self.model), strict=True
        ):
            np.testing.assert_allclose(new, old, atol=1e-5)

    def test_pictures_keep_their_pixels(self):
        rng, assets, made, worn = np.random.default_rng(1), {}, "", ""
        for n, (kind, high, channels, more) in enumerate((
            ("2d", 8, 3, ""), ("2d", 4, 1, ""), ("2d", 8, 4, ""), ("cube", 8, 3, ""),
            ("cube", 48, 3, 'gridsize="6 1" gridlayout="RLUDFB"'),
        )):  # fmt: skip
            pixels = rng.integers(0, 255, (high, 8, channels), np.uint8)
            assets[f"t{n}.png"] = mujoco_scene._png(pixels)
            made += f'''<texture name="t{n}" type="{kind}" file="t{n}.png" {more}
                nchannel="{channels}"/><material name="m{n}" texture="t{n}"/>'''
            worn += f'<geom size=".1" material="m{n}"/>'
        text = f"<mujoco><asset>{made}</asset><worldbody>{worn}</worldbody></mujoco>"
        model = self.mj.MjModel.from_xml_string(text, assets)
        shown = self.copy(model)[0]
        for name in ("tex_nchannel", "tex_height", "tex_type", "tex_data"):
            np.testing.assert_array_equal(getattr(shown, name), getattr(model, name))

    def test_a_heavy_robot_gets_coarser_and_loses_no_part(self):
        spec = self.mj.MjSpec()
        for n in range(3):
            mesh = spec.add_mesh(name=f"ball{n}")
            mesh.make_sphere(subdivision=4)
            mesh.scale = [0.03 + n / 1000] * 3
            arm = spec.worldbody.add_body(pos=[n, 0, 0])
            arm.add_joint()
            arm.add_geom(type=self.mj.mjtGeom.mjGEOM_MESH, meshname=f"ball{n}")
        full = self.copy(spec.compile())[2]
        for share in (0.5, 0.01):  # not even the coarsest fits into the last
            shown, away, size = self.copy(spec.compile(), budget=int(full * share))
            self.assertEqual((away, shown.ngeom), ([], 3))
            self.assertLess(size, full * 0.6)
            far = np.linalg.norm(shown.mesh_vert, axis=1)
            np.testing.assert_allclose(far, 0.031, atol=0.005)

    def test_far_things_are_left_out_when_everything_is_too_much(self):
        self.assertEqual(self.copy(self.model)[1], [])
        self.assertEqual(self.copy(self.model, budget=1900)[1], ["wall", "lamp"])
        self.assertEqual(self.copy(self.model, budget=2200)[1], ["lamp"])

    def test_a_start_may_change_the_scene(self):
        track = playback.Track(self.out)
        one, two = self.play(track, "seed-1", "seed-2")
        self.assertEqual(one, two)
        self.model.geom("lamp").size[0] = 0.2
        self.model.geom("wall").matid = self.model.mat("wood").id  # it had no picture
        self.model.geom("clear").rgba = [1, 1, 1, 1]
        (three,) = self.play(track, "seed-3")
        shown = self.open(three)
        self.assertIn(0.2, shown.geom_size[:, 0].round(6))
        self.now = self.scene(self.mj.MjModel.from_xml_string(SCENE))
        (four,) = self.play(track, "seed-4")  # the same scene, built again
        self.assertEqual(one, four)
        other = SCENE.replace('vertex="0 0 0 .2', 'vertex="0 0 0 .4')
        self.now = self.scene(self.mj.MjModel.from_xml_string(other))
        (five,) = self.play(track, "seed-5")
        wide = [
            np.ptp(self.open(about).mesh_vert, axis=0).max() for about in (one, five)
        ]
        self.assertGreater(wide[1], 1.4 * wide[0])

    def test_the_page_says_what_the_playback_lacks(self):
        ropes = SCENE.replace(
            "</worldbody>",
            """<site name="end" pos="0 0 1"/></worldbody>
            <tendon><spatial><site site="goal"/><site site="end"/></spatial></tendon>""",
        )
        self.now = self.scene(self.mj.MjModel.from_xml_string(ropes))
        track = playback.Track(self.out)
        track(self.now, 0)
        self.now.model.geom("lamp").rgba = [1, 0, 0, 1]
        track(self.now, 1)
        track.save("seed-1")
        about = json.loads((self.out / "seed-1.json").read_text())
        self.assertEqual(about["hidden"], ["tendons", "changes"])
        self.assertEqual(
            pages._shown({1: "", 2: ""}, [about | {"away": 4}]),
            "Every start with its curves, to play back (1 of them without a playback). Not "
            "shown: 4 things without room, tendons, changes during an episode that no joint "
            "makes, such as of a colour",
        )

    def test_a_change_of_a_picture_is_named_too(self):
        track = playback.Track(self.out)
        track(self.now, 0)
        self.now.model.tex_data[:5] += 9
        track.save("seed-1")
        about = json.loads((self.out / "seed-1.json").read_text())
        self.assertEqual(about["hidden"], ["changes"])

    def test_the_shards_share_their_files(self):
        runs, out = [self.out.parent / name for name in "ab"], self.out.parent / "all"
        for n, run in enumerate(runs):
            self.out = run / playback.FOLDER
            self.model.geom("lamp").size[0] = 0.1 + n / 10
            self.play(playback.Track(self.out), f"seed-{n}")
        next((runs[0] / playback.FOLDER / "model").glob("mesh-*")).unlink()
        folders = [run / playback.FOLDER for run in runs]
        found = [
            pages._playback(out, at / f"seed-{n}.json", pages._scenes(folders), 2)[0]
            for n, at in enumerate(folders)
        ]
        self.assertEqual(len(list((out / "model").glob("scene-*"))), 2)
        self.assertEqual(len(list((out / "model").glob("mesh-*"))), 1)
        for about in found:
            at = out / about["view"]["model"]["path"]
            files = about["view"]["model"]["files"]
            self.assertTrue(all((at.parent / file).is_file() for file in files))
            self.mj.MjModel.from_xml_path(str(at))

    def test_a_merge_takes_only_what_a_shard_writes(self):
        self.play(playback.Track(self.out), "seed-1")
        file, rows = self.out / "seed-1.json", self.out / "seed-1.npy"
        about, new = json.loads(file.read_text()), self.out.parent / "all/starts"

        def refused(text, steps=2, **other):
            file.write_text(json.dumps(about | other))
            with self.assertRaisesRegex(ValueError, text):
                pages._playback(new, file, pages._scenes([self.out]), steps)

        data = b"print()"
        away = f"../../../evil-{hashlib.sha256(data).hexdigest()[:16]}.py"
        (self.out / "model" / away).write_bytes(data)
        refused("not of a scene", files=[about["files"][0], away])
        refused("not of a scene", files=[])
        refused("not of a scene", files=about["files"][1:])
        refused("something unknown", hidden=["[x](y)"])
        refused("does not fit", steps=3)
        refused("does not fit", channels=[])
        mesh = next((self.out / "model").glob("mesh*"))
        mesh.write_bytes(b"cut")
        refused("is not complete")
        mesh.unlink()
        refused("is missing")
        rows.rename(self.out / "other")
        rows.symlink_to(self.out / "other")
        refused("is a link")
        file.unlink()
        os.mkfifo(file)  # reading it would never end
        with self.assertRaisesRegex(ValueError, "or no file"):
            pages._playback(new, file, {}, 2)

    def test_an_error_ends_only_the_playback(self):
        track = playback.Track(self.out)
        self.play(track, "seed-1")
        broken = patch.object(mujoco_scene, "where", side_effect=MemoryError("full"))
        with (
            broken,
            self.assertWarnsRegex(UserWarning, "No playback from this start on"),
        ):
            track(self.now, 0)
        track(self.now, 1)
        track.save("seed-2")
        self.assertEqual([file.name for file in self.out.glob("*.npy")], ["seed-1.npy"])
        with (
            broken,
            warnings.catch_warnings(),
            patch("sys.stderr", io.StringIO()) as said,
        ):
            warnings.simplefilter("error")
            track.off = False
            track(self.now, 0)
        self.assertIn("No playback from this start on", said.getvalue())
        other = playback.Track(self.out)  # another simulator
        other(SimpleNamespace(model=object()), 0)
        other.save("seed-3")

    def test_a_full_disk_is_for_the_ledger(self):
        track = playback.Track(self.out)
        self.play(track, "seed-1")
        with (
            patch.object(playback, "SPARE", 10**18),
            self.assertWarnsRegex(UserWarning, "not enough space"),
        ):
            track(self.now, 0)
        self.assertFalse(self.out.exists())

    def test_a_folder_that_was_there_stays(self):
        self.out.mkdir()
        (self.out / "my-video.mp4").write_text("mine")
        with self.assertWarnsRegex(UserWarning, "FileExistsError"):
            playback.Track(self.out)(self.now, 0)
        self.assertEqual([file.name for file in self.out.iterdir()], ["my-video.mp4"])

    def test_the_callbacks_of_a_task_are_not_called(self):
        calls = []
        self.mj.set_mjcb_passive(lambda model, data: calls.append(model))
        self.addCleanup(self.mj.set_mjcb_passive, None)
        about = self.play(playback.Track(self.out), "seed-1")[0]
        self.assertTrue(about["files"])
        self.assertEqual(calls, [])
        self.mj.mj_forward(self.model, self.now.data)
        self.assertEqual(len(calls), 1)

    def test_a_callback_of_a_c_library_stays(self):
        name = "libmujoco*.dylib" if sys.platform == "darwin" else "libmujoco*.so*"
        found = sorted(Path(self.mj.__file__).parent.glob(name))
        if not found:
            self.skipTest("the library of MuJoCo is somewhere else")
        kind = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)
        calls = []
        push = kind(lambda model, data: calls.append(1))
        place = ctypes.c_void_p.in_dll(ctypes.CDLL(str(found[0])), "mjcb_passive")
        place.value = ctypes.cast(push, ctypes.c_void_p).value
        self.addCleanup(setattr, place, "value", None)
        self.assertTrue(self.play(playback.Track(self.out), "seed-1")[0]["files"])
        calls.clear()
        self.mj.mj_forward(self.model, self.now.data)
        self.assertEqual(calls, [1])

    def test_a_shard_does_not_keep_any_number_of_scenes(self):
        track = playback.Track(self.out)
        self.play(track, "seed-1")
        self.model.geom("lamp").size[0] = 0.2
        with (
            patch.object(playback, "MOST", track.size + 10),
            self.assertWarnsRegex(UserWarning, "each start has another scene"),
        ):
            track(self.now, 0)
        track(self.now, 1)
        track.save("seed-2")
        self.assertEqual([file.name for file in self.out.glob("*.npy")], ["seed-1.npy"])
