"""Load an environment and a policy, then ``unroll`` and ``evaluate``."""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_open_env

from vuer_lab import Env, Policy, compute, evaluate, loading, unroll

POLICY = """
from pathlib import Path


class Policy:
    def __init__(self, height=0.3, code=None):
        self.height = float((Path(code) / "height.txt").read_text()) if code else height

    def __call__(self, now):
        return [self.height]
"""


class Bundles(unittest.TestCase):
    """The small bundle of ``test_open_env``, with a policy and two variants."""

    save, task = test_open_env.OpenEnv.save, test_open_env.OpenEnv.task

    def setUp(self):
        test_open_env.OpenEnv.setUp(self)
        (self.root / "policies/code").mkdir(parents=True)
        (self.root / "policies/lift.py").write_text(POLICY)
        (self.root / "policies/code/height.txt").write_text("0.9")
        self.entries["lift"] = {
            "kind": "policy",
            "path": "policies/lift.py",
            "inputs": {"code": "policies/code/"},
        }
        self.entries["starts"] = {
            "kind": "env-set",
            "envs": [
                {"env": "#bench", "name": "near", "reset": {"side": "near"}},
                {"env": "#bench", "name": "far", "reset": {"side": "far", "seed": 7}},
            ],
        }
        self.save()

    def write(self, name, text):
        path = self.root / name
        path.write_text(text)
        return path


class Loading(Bundles):
    def test_a_task_must_be_chosen_if_there_are_several(self):
        with self.assertRaisesRegex(ValueError, "cube-lift"):
            Env.load(self.root)
        env = Env.load(str(self.root), task="cube-lift")
        self.assertEqual((env.task, env.env, env.variant), ("cube-lift", "bench", None))

    def test_a_variant_gives_a_reset(self):
        env = Env.load(self.root, task="cube-lift", variant="far")
        self.assertEqual(env.variants, ["near", "far"])
        self.assertEqual(env.reset, {"side": "far", "seed": 7})
        with self.assertRaisesRegex(ValueError, "no variant 'up'. It has: near, far"):
            Env.load(self.root, task="cube-lift", variant="up")

    def test_a_reference_that_is_none(self):
        for wrong in ("coffee", "Team/coffee", "team/coffee@0", "team/coffee@latest"):
            with (
                self.subTest(wrong),
                self.assertRaisesRegex(ValueError, "is no bundle"),
            ):
                Env.load(wrong)

    def test_a_published_bundle_is_pulled_once(self):
        asked = []

        def dl(*words):
            asked.append(words[:2])
            if words[0] == "entries":
                return {"version": 3}
            self.copy(Path(words[-1]))
            return {}

        cache = self.root / "cache"
        with (
            patch.object(loading, "_dl", dl),
            patch.object(loading, "_cache", lambda: cache),
        ):
            env = Env.load("team/cubes", task="cube-lift")
            Env.load("team/cubes@3", task="cube-lift")
        self.assertEqual(env.source, "team/cubes@3")
        self.assertEqual(
            asked,
            [
                ("entries", "team/cubes"),
                ("pull", "team/cubes@3"),
                ("pull", "team/cubes@3#cube-lift"),
                ("pull", "team/cubes@3#bench"),
                ("pull", "team/cubes@3#cube-lift"),
            ],
        )
        self.assertEqual([p.name for p in cache.glob("team/cubes@3/.*")], [])

    def copy(self, to):
        for name in ("envs", "tasks", "policies", "bundles.json"):
            at = self.root / name
            if at.is_dir():
                shutil.copytree(at, to / name, dirs_exist_ok=True)
            else:
                shutil.copyfile(at, to / name)

    def test_a_missing_package_is_named(self):
        self.write(
            "requirements.txt", "vuer-lab==0.0.1\nno-such-package==2.0  # a renderer\n"
        )
        env = Env.load(self.root, task="cube-lift")
        said = r"needs no-such-package==2.0 \(here: not installed\)\. Install"
        with self.assertRaisesRegex(ValueError, said):
            env.open()

    def test_lines_of_a_requirements_file(self):
        place = "git+https://example.com/a@abc#subdirectory=packages/a"
        self.write(
            "requirements.txt",
            "# what it needs\n"
            "vuer_lab>=0.4,<0.5\nvuer-env @ git+https://example.com/e\n"
            f"--prefer-binary\na @ {place}  # a comment\n"
            "numpy!=0.1  # any\nno-such==1; python_version < '3'\n",
        )
        needs = loading.requirements(self.root)
        self.assertEqual(
            list(needs),
            [
                "--prefer-binary",
                f"a @ {place}",
                "numpy!=0.1",
                "no-such==1; python_version < '3'",
            ],
        )
        self.assertEqual(loading.missing(needs), [f"a @ {place} (here: not installed)"])

    def test_a_bundle_behind_a_link_has_its_tools(self):
        self.write("envs/bench/tools.py", "")
        link = Path(self.enterContext(tempfile.TemporaryDirectory())) / "link"
        link.symlink_to(self.root)
        env = Env.load(self.root, task="cube-lift")
        env.folder = link
        self.assertTrue(
            loading.tools_file(env).samefile(self.root / "envs/bench/tools.py")
        )

    def test_an_input_stays_in_the_bundle(self):
        self.entries["lift"]["inputs"] = {"code": "../"}
        self.save()
        with self.assertRaisesRegex(ValueError, "outside the bundle"):
            Policy.load(self.root)

    def test_what_a_policy_can_be(self):
        policy = Policy.load(self.root)
        self.assertEqual(
            policy.inputs, {"code": (self.root / "policies/code").resolve()}
        )
        self.assertIs(Policy.load(policy), policy)
        self.assertIsNone(Policy.load("nop").file)
        self.assertEqual(
            Policy.load("ws://127.0.0.1:8000").source, "ws://127.0.0.1:8000"
        )
        with self.assertRaisesRegex(ValueError, "no inputs"):
            Policy.load("ws://127.0.0.1:8000", inputs={"a": 1})


class Play(Bundles):
    def test_queue_excludes_provider_and_on_before_loading(self):
        for route in ({"provider": "team/cpu"}, {"on": "missing.yaml"}, {"provider": {}}):
            with self.subTest(route=route), patch.object(compute, "run_config") as resolve:
                with self.assertRaisesRegex(ValueError, "provider=.*queue="):
                    unroll(None, None, queue="batch", **route)
                with self.assertRaisesRegex(ValueError, "provider=.*queue="):
                    evaluate(None, None, [{}], queue="batch", **route)
                resolve.assert_not_called()


    @unittest.skipUnless(find_spec("dreamlake") and find_spec("dreamlake.lakeshore"), "hosted")
    def test_provider_selects_compute_and_on_still_works(self):
        env = Env.load(self.root, task="cube-lift")
        policy = Policy.load(self.root)
        trial = {"verdict": "passed"}
        yaml = self.root / "cpu.yaml"
        yaml.write_text("compute: team/cpu")
        for options in ({"provider": str(yaml)}, {"on": yaml}):
            with patch.object(compute, "run_there", return_value=[(trial, None, None)]) as run:
                self.assertIs(unroll(env, policy, **options), trial)
                self.assertEqual(run.call_args.args[0].compute, "team/cpu")
                self.assertEqual(evaluate(env, policy, [{}], **options), [trial])
                self.assertEqual(run.call_args.args[0].compute, "team/cpu")
                self.assertEqual(run.call_count, 2)
        with self.assertRaisesRegex(ValueError, "provider=.*on="):
            unroll(env, policy, provider={}, on="cpu.yaml")
        with self.assertRaisesRegex(ValueError, "provider=.*on="):
            evaluate(env, policy, [{}], provider={}, on="cpu.yaml")


    def test_one_trial(self):
        env = Env.load(self.root, task="cube-lift")
        trial = unroll(env, Policy.load(self.root), {"seed": 3})
        self.assertEqual(trial["verdict"], "passed")
        self.assertEqual((trial["length"], trial["time_s"]), (5, 0.05))
        self.assertEqual(trial["start"], {"seed": 3})

    def test_many_trials_in_order(self):
        env = Env.load(self.root, task="cube-lift")
        policy = Policy.load(self.root / "policies/lift.py", inputs={"height": 0.2})
        trials = evaluate(env, policy, [{"seed": 2}, {"seed": 1}])
        self.assertEqual([t["start"]["seed"] for t in trials], [2, 1])
        self.assertEqual({t["verdict"] for t in trials}, {"failed"})
        self.assertEqual(evaluate(env, "nop", [{}])[0]["verdict"], "failed")

    def test_the_variant_and_the_start_reach_the_reset(self):
        from vuer_lab.play import split

        env = Env.load(self.root, task="cube-lift", variant="far")
        self.assertEqual(split(env, {"mug": 1}), (7, {"side": "far", "mug": 1}))
        self.assertEqual(split(env, {"seed": 1, "side": "near"}), (1, {"side": "near"}))

    def test_a_policy_that_breaks_is_a_failed_trial(self):
        env = Env.load(self.root, task="cube-lift")
        file = self.write("bad.py", POLICY.replace("return [self.height]", "1 / 0"))
        trial = unroll(env, file)
        self.assertEqual(trial["verdict"], "failed")
        self.assertIn("ZeroDivisionError", trial["error"])

    def test_nothing_to_do_and_a_folder_that_exists(self):
        env = Env.load(self.root, task="cube-lift")
        with self.assertRaisesRegex(ValueError, "at least one start"):
            evaluate(env, "nop", [])
        with self.assertRaisesRegex(ValueError, "exists"):
            unroll(env, "nop", record=self.root)


MUJOCO = """
        import mujoco as mj

        self.model = mj.MjModel.from_xml_string(
            "<mujoco><worldbody><body><joint name='lift' type='slide'/>"
            "<geom type='sphere' size='.02'/></body></worldbody></mujoco>"
        )
        self.data = mj.MjData(self.model)
"""


@unittest.skipUnless(
    find_spec("mujoco") and find_spec("pyarrow"), "install mujoco and vuer-lab[record]"
)
class Recorded(Bundles):
    """One episode of a MuJoCo scene, kept as files."""

    def setUp(self):
        super().setUp()
        env = self.root / "envs/bench/env.py"
        text = env.read_text().replace(
            "        self.robot = self\n", "        self.robot = self\n" + MUJOCO
        )
        text = text.replace("        pass\n", "        self.data.time += 0.01\n")
        env.write_text(text)
        self.to = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_record_is_an_option_of_unroll(self):
        from vuer_lab.record import Recording

        env = Env.load(self.root, task="cube-lift")
        policy = Policy.load(self.root)
        trial = unroll(env, policy, {"seed": 3}, record=self.to / "new", robot="bot")
        self.assertEqual(trial["verdict"], "passed")
        saved = Recording.open(trial["recording"])
        self.assertEqual(len(saved), 6)
        self.assertEqual(saved.columns["/robots/bot/ctrl"][0].tolist(), [0.9])
        about = saved.metadata
        self.assertEqual((about["task"], about["seed"]), ("cube-lift", 3))

    def test_the_command_records_too(self):
        from vuer_lab.cli import main

        said = io.StringIO()
        words = ["--bundle", str(self.root), "--task", "cube-lift", "unroll"]
        policy = str(self.root / "policies/lift.py")
        with contextlib.redirect_stdout(said):
            main([*words, policy, "--seed", "4", "--output", str(self.to / "new")])
        trial = json.loads(said.getvalue())
        self.assertEqual((trial["verdict"], trial["start"]), ("failed", {"seed": 4}))
        self.assertTrue((self.to / "new").is_dir())
        self.assertEqual(
            (trial["success"], trial["directory"]), (False, str(self.to / "new"))
        )
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            main([*words, "nop"])
        said = io.StringIO()
        broken = self.write("broken", "raise RuntimeError('no weights')\n")
        words[3] = "cube_lift"  # its ID, and a file without .py
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(said):
            main([*words, str(broken), "--output", str(self.to / "none")])
        self.assertIn("no weights", said.getvalue())


@unittest.skipUnless(
    find_spec("dreamlake") and find_spec("dreamlake.lakeshore"),
    "install vuer-lab[hosted]",
)
class Compute(Bundles):
    def test_placement_is_explicit_and_does_not_mutate_the_config(self):
        from dreamlake.lakeshore import RunConfig

        cfg = RunConfig(resources={"cpu": 4})
        target = compute.placement("team/cpu", config=cfg)
        self.assertIsNone(cfg.compute)
        self.assertEqual((target.compute, target.resources), ("team/cpu", {"cpu": 4}))
        self.assertIsNone(compute.placement())
        self.assertIsNone(compute.placement(queue="default").compute)
        self.assertIs(compute.placement(queue="batch", config=target), target)
        self.assertIs(compute.placement(config=cfg), cfg)
        self.assertEqual(compute.placement(on="team/cpu").compute, "team/cpu")
        with self.assertRaisesRegex(ValueError, "different connections"):
            compute.placement("team/gpu", config=target)
        with self.assertRaisesRegex(ValueError, "only once"):
            compute.placement(cfg, config={})
        with self.assertRaisesRegex(ValueError, "namespace/connection"):
            compute.placement("gpu")
        for queue in ("", "  ", "team/cpu", 1):
            with self.assertRaisesRegex(ValueError, "queue="):
                compute.placement(queue=queue)


    def test_a_trial_goes_to_the_machine_and_back(self):
        """Everything but the machine: the function runs here, on the archives."""
        import dreamlake.lakeshore as dls

        kept, seen = {}, {}
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))

        class Lake:
            owner = "me"

            def keep(self, digest, name, write):
                place = root / digest[7:23] / name
                place.parent.mkdir(parents=True, exist_ok=True)
                write(place)
                kept[f"me/evaluation-files/{digest[7:23]}/{name}"] = place

        def udf(*, config, **options):
            seen.setdefault("options", []).append(options)
            seen["config"] = config

            def remote(function, start, *, bundle, files):
                seen["runs"] = seen.get("runs", 0) + 1
                return function(start, kept.get(bundle), kept.get(files))

            return lambda function: SimpleNamespace(
                remote=partial(remote, function),
                map=lambda starts, kwargs: (
                    remote(function, start, **kwargs) for start in starts
                ),
            )

        self.write("requirements.txt", "vuer-lab==0.1.0\nnumpy==2.0.0\n")
        env = Env.load(self.root, task="cube-lift", variant="near")
        machine = {"compute": "team/gpus", "run_setup": ["echo ready"]}
        with (
            patch.object(compute, "_lake", Lake),
            patch.object(dls, "udf", udf),
            patch.object(dls, "Source", str),
            patch.object(loading, "missing", lambda lines: []),
        ):
            trial = unroll(env, Policy.load(self.root), {"seed": 1}, provider=machine)
            starts = [{"seed": 1}, {"seed": 2}]
            many = evaluate(
                env, Policy.load(self.root), starts, queue="batch", config=machine,
            )
        self.assertEqual(seen["options"], [{}, {"queue": "batch"}])
        self.assertEqual(trial["verdict"], "passed")
        self.assertEqual(trial, many[0])
        self.assertEqual([one["start"] for one in many], starts)
        self.assertEqual(seen["runs"], 3)
        self.assertEqual(len(kept), 2)  # the bundle and the policy, each of them once
        config = seen["config"]
        self.assertEqual((config.compute, config.root), ("team/gpus", True))
        self.assertIn(" numpy==2.0.0 ", config.run_setup[0])
        self.assertNotIn("0.1.0", config.run_setup[0])
        self.assertIn("uv pip install", config.run_setup[1])
        self.assertEqual(config.run_setup[2], "echo ready")


class Logged(unittest.TestCase):
    """What ``log=`` writes, on a run that only remembers."""

    def test_curves_verdict_and_calls(self):
        from vuer_lab.agentic import Image
        from vuer_lab.dash import log_trial, log_trials

        run, view = Run(), Image(np.zeros((2, 2, 3), np.uint8))
        view.name = "image-1.png"
        trial = {
            "start": {"mug": 0.1},
            "verdict": "failed",
            "reason": "mug_tipped",
            "length": 2,
            "results": {"spilled": 1.5},
            "realtime": False,
            "calls": [
                {
                    "tool": "Look",
                    "arguments": {},
                    "answer": {"a": view},
                    "time_s": [0, 0],
                },
                {"tool": "Go", "arguments": {"to": 1}, "error": "no", "time_s": [0, 1]},
            ],
        }
        curves = SimpleNamespace(
            columns={"height": [0.1, 0.2]}, results={"spilled": 1.5}, step_s=0.01
        )
        log_trial(run, trial, curves)
        text = json.dumps(run.said, default=str)
        self.assertIn(
            ("run.files.save_blob", (view.png,), {"to": "image-1.png"}), run.said
        )
        for word in ("height", "mug_tipped", "spilled", "Look", "Go", "image-1.png"):
            self.assertIn(word, text)
        rows = Run()
        log_trials(rows, [trial, trial])
        self.assertIn("mug_tipped", json.dumps(rows.said, default=str))
        for log in (run, rows):
            (given,) = [said[2] for said in log.said if said[0] == "run.params.set"]
            self.assertIs(given["realtime"], False)


class Run:
    """Any attribute and any call, written down. Nothing is stored before."""

    def list(self, pattern):
        return []

    def __init__(self, said=None, name="run"):
        self.said, self._name = [] if said is None else said, name

    def __getattr__(self, name):
        return Run(self.said, f"{self._name}.{name}")

    def __call__(self, *args, **kwargs):
        self.said.append((self._name, args, kwargs))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


if __name__ == "__main__":
    unittest.main()
