"""``dl bundle run``: an evaluation on DreamLake's compute, here with folders in its place."""

import contextlib
import io
import json
import shutil
import tarfile
import threading
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from test_ledger import LIFT, STORED, Tasks

from vuer_lab import hosted, hosted_shard
from vuer_lab.runs import PLAN, verify_run
from vuer_lab.tested import installed

HOSTED = unittest.skipUnless(find_spec("dreamlake"), "install vuer-lab[hosted]")
REST = "class Policy:\n    def __call__(self, now):\n        return [0.3]\n"


class Folders(hosted.DreamLake):
    """Both Sources are folders, and a run happens when somebody waits for it."""

    def __init__(self, at):
        super().__init__("me")
        self.at, self.runs, self.ends, self.shown = at, {}, {}, []
        self.lock = threading.Lock()

    def find(self, name):
        found = [*(self.at / hosted.PAGES).glob(f"*/{name}/{PLAN}")]
        return f"{found[0].parents[2].name}/{name}" if found else None

    def read(self, folder, file):
        at = self.at / hosted.PAGES / folder / file
        return json.loads(at.read_text()) if at.exists() else None

    def show(self, folder, out):
        self.shown.append(folder)
        to = self.at / hosted.PAGES / folder
        shutil.copytree(out, to, dirs_exist_ok=True)

    def keep(self, digest, name, write):
        at = self._kept(digest, name)
        if not at.exists():
            at.parent.mkdir(parents=True, exist_ok=True)
            write(at)

    def fetch(self, digest, name, to):
        to.mkdir()
        return Path(shutil.copy(self._kept(digest, name), to / name))

    def _kept(self, digest, name):
        return self.at / hosted.FILES / digest[7:23] / name

    def compute(self):
        return "team/machines"

    def submit(self, plan, settings, shard, attempt):
        key = self._key(plan, shard, attempt)
        with self.lock:
            self.runs.setdefault(key, (plan, settings, shard, attempt))
        return key

    def started(self, plan, settings, shard, attempt):
        key = self._key(plan, shard, attempt)
        return key if key in self.runs else None

    def cancel(self, run, settings):
        import dreamlake.lakeshore as dls

        fresh = run not in self.ends
        self.ends.setdefault(run, dls.RunCancelled("the run was cancelled"))
        return fresh

    def wait(self, run, settings, to):
        plan, settings, shard, attempt = self.runs[run]
        ended = self.ends.get(run)
        if isinstance(ended, Exception):
            raise ended
        policy = plan["policy"]
        if ended is None:
            out = self.ends[run] = self.at / run.replace("/", "-")
            out.mkdir()
            inputs = settings["inputs"].items()
            with self.lock:  # one process, so one simulation at a time
                hosted_shard.score(
                    plan,
                    shard,
                    attempt,
                    self._kept(plan["bundle"]["files"], "bundle.tar.gz"),
                    policy.get("agent") or self._kept(policy["digest"], policy["file"]),
                    {k: self._kept(plan["inputs"][k], name) for k, name in inputs},
                    out,
                )
        with tarfile.open(self.ends[run] / hosted.RESULT) as archive:
            archive.extractall(to, filter="data")
        return to


@STORED
@HOSTED
class Hosted(Tasks):
    def setUp(self):
        super().setUp()
        self.work = self.root.parent / f"{self.root.name}-work"
        self.work.mkdir()
        self.addCleanup(shutil.rmtree, self.work, True)
        self.policy = self.work / "lift.py"
        self.policy.write_text(LIFT)
        self.lake = Folders(self.work / "lake")
        for name, value in {"SIMULATOR": {}, "SIZE": 2}.items():
            changed = patch.object(hosted, name, value)
            changed.start()
            self.addCleanup(changed.stop)

    def start(self, **options):
        options = {"episodes": 5, **options}
        task = options.pop("task", "cube-raise")
        policy = options.pop("policy", self.policy)
        return hosted.start(self.lake, self.root, task, policy, **options)

    def finish(self, started, scored=lambda answer: None):
        return hosted.finish(self.lake, *started, lambda *done: None, scored)

    def test_one_command_scores_a_policy_on_new_starts(self):
        plan, settings, folder = started = self.start()
        self.assertEqual(plan["starts"], "drawn")
        self.assertEqual([len(shard) for shard in plan["shards"]], [2, 2, 1])
        self.assertEqual(settings["config"]["compute"], "team/machines")
        self.assertEqual(settings["config"]["resources"], hosted.RESOURCES)
        self.assertEqual(folder, f"cube-raise/{plan['name']}")
        pages = self.lake.at / hosted.PAGES / folder
        self.assertIn("Not finished: 0 of 5", (pages / "README.md").read_text())
        seen = []
        answer = self.finish(started, seen.append)
        self.assertTrue(answer["complete"])
        self.assertEqual((seen, answer["ended"]), ([answer], {}))
        seeds = [seed for shard in plan["shards"] for seed in shard]
        self.assertEqual([r["seed"] for r in answer["results"]], seeds)
        for result in answer["results"]:
            unfair = result["seed"] % 3 == 2
            verdict = "not_evaluated" if unfair else "passed"
            self.assertEqual(result["verdict"], verdict)
        self.assertNotIn("Not finished", (pages / "README.md").read_text())
        self.assertEqual((pages / "policy/lift.py").read_text(), LIFT)
        with patch("vuer_lab.runs.shutil"):
            self.assertEqual(len(verify_run(pages, self.open().scoring.verify)), 5)
        # Asking again runs nothing and stores nothing.
        before = len(self.lake.runs), len(self.lake.shown)
        self.assertEqual(self.finish(started), answer)
        self.assertEqual((len(self.lake.runs), len(self.lake.shown)), before)

    def test_the_same_name_is_the_same_evaluation(self):
        started = self.start(name="mine")
        self.assertEqual(self.start(name="mine"), started)
        config = {"compute": "team/machines", "resources": {"cpu": 4}}
        self.assertEqual(self.start(name="mine", config=config), started)
        other = self.work / "other" / "lift.py"
        other.parent.mkdir()
        other.write_text(REST)
        for options, text in (
            ({"policy": other}, "policy"),
            ({"episodes": 6}, "starts"),
            ({"seeds": [1, 2, 3, 4, 5]}, "starts"),
            ({"inputs": {"rest": other}}, "inputs"),
            ({"config": {"timeout_s": 5}}, "run config"),
        ):
            with self.assertRaisesRegex(ValueError, f"already, with other {text}"):
                self.start(name="mine", **options)
        given = self.start(name="given", seeds=[4, 1, 3])
        self.assertEqual(given[0]["starts"], "given")
        self.assertEqual(self.start(name="given", seeds=[4, 1, 3]), given)
        with self.assertRaisesRegex(ValueError, "with other starts"):
            self.start(name="given", seeds=[4, 1, 2])

    def test_only_what_a_policy_cannot_cause_is_tried_again(self):
        import dreamlake.lakeshore as dls

        started = self.start(seeds=[0, 1, 3, 4, 6, 7], name="tries")
        lost, full = dls.WorkerLost("gone"), dls.OutOfMemory("too much")
        self.lake.ends |= {
            "me/tries/shard-0/attempt-1": lost,
            "me/tries/shard-1/attempt-1": full,
            "me/tries/shard-2/attempt-1": dls.SetupFailed("no network"),
            "me/tries/shard-2/attempt-2": lost,
            "me/tries/shard-2/attempt-3": lost,
        }
        answer = self.finish(started)
        self.assertEqual((answer["complete"], answer["rate"]), (False, None))
        self.assertEqual([r["seed"] for r in answer["results"]], [0, 1])
        self.assertEqual({r["attempt"] for r in answer["results"]}, {2})
        self.assertEqual(answer["ended"], {"1": "too much", "2": "gone"})
        runs = sorted(self.lake.runs)
        self.assertEqual(
            [run.removeprefix("me/tries/shard-").split("/attempt-") for run in runs],
            [["0", "1"], ["0", "2"], ["1", "1"], ["2", "1"], ["2", "2"], ["2", "3"]],
        )
        text = hosted.report(started[0], answer)
        self.assertIn("not finished, 2 of 6 starts have a result", text)
        self.assertIn("1 runs: too much", text)
        # Asking again finds the same runs.
        self.assertEqual(self.finish(started), answer)
        self.assertEqual(sorted(self.lake.runs), runs)

    def test_a_cancelled_evaluation_starts_nothing_any_more(self):
        plan, settings, folder = started = self.start(name="stop")
        for shard in (0, 1):
            self.lake.submit(plan, settings, shard, 1)
        self.lake.wait("me/stop/shard-0/attempt-1", settings, self.work / "one")
        self.assertEqual(hosted.cancel(self.lake, *started), 1)
        answer = self.finish(started)
        self.assertEqual(len(answer["results"]), 2)
        self.assertEqual(set(answer["ended"]), {"1", "2"})
        self.assertEqual(len(self.lake.runs), 2)

    def test_inputs_keep_their_names(self):
        weights = self.work / "weights.txt"
        weights.write_text("0.9")
        policy = self.work / "reads.py"
        policy.write_text(
            "class Policy:\n"
            "    def __init__(self, weights):\n"
            "        assert weights.name == 'weights.txt'\n"
            "        self.at = float(weights.read_text())\n\n"
            "    def __call__(self, now):\n"
            "        return [self.at]\n"
        )
        started = self.start(
            policy=policy, inputs={"weights": weights}, seeds=[0, 1, 3]
        )
        self.assertEqual(self.finish(started)["rate"], 1)

    def test_what_cannot_run_is_refused_before_anything_is_stored(self):
        broken, text = self.work / "broken.py", self.work / "policy.txt"
        broken.write_text("class Policy\n")
        text.write_text("")
        self.bundle.entries["code"] = {"kind": "task", "uses": ["tasks/code/"]}
        self.bundle.save()
        for options, why in (
            ({"task": "nothing"}, "It has .*cube-raise"),
            ({"task": "code"}, "no instruction.md"),
            ({"policy": self.work / "missing.py"}, "a .py file, oracle or nop"),
            ({"policy": text}, "a .py file, oracle or nop"),
            ({"policy": broken}, "is not Python"),
            ({"name": "a/b"}, "needs a name"),
            ({"seeds": [1, 1]}, "must not repeat"),
            ({"episodes": 0}, "1 to 1000 starts, not 0"),
            ({"episodes": 1001}, "1 to 1000 starts, not 1001"),
        ):
            with self.subTest(options), self.assertRaisesRegex(ValueError, why):
                self.start(**options)
        self.assertFalse(self.lake.at.exists())

    def test_a_run_config_says_where_and_nothing_else(self):
        file = self.work / "run.yaml"
        for text, why in (
            ("compute: [", "is not YAML"),
            ("fast", "needs lines such as"),
            ("run_setup: [ls]\nimage: x", "cannot set run_setup, image"),
            ("compute: here", "run.yaml: "),
            ("resources: {gpus: 1}", "run.yaml: "),
        ):
            file.write_text(text)
            with self.subTest(text), self.assertRaisesRegex(ValueError, why):
                hosted.read_config(file)
        file.write_text("compute: a/b\nresources: {gpu: 1}\ntimeout_s: 60\n")
        config = self.start(config=hosted.read_config(file))[1]["config"]
        self.assertEqual((config["compute"], config["timeout_s"]), ("a/b", 60))
        self.assertEqual(config["resources"], {**hosted.RESOURCES, "gpu": 1})

    def test_many_starts_are_still_at_most_twenty_runs(self):
        plan = self.start(episodes=1000)[0]
        self.assertEqual({len(shard) for shard in plan["shards"]}, {50})
        self.assertEqual(len(plan["shards"]), hosted.SHARDS)

    def test_the_commands(self):
        def run(*words):
            out, err = io.StringIO(), io.StringIO()
            with (
                patch.object(hosted, "DreamLake", lambda owner: self.lake),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
            ):
                code = hosted.main(["--owner", "me", *map(str, words)])
            return code, out.getvalue(), err.getvalue()

        words = ("run", self.root, "cube-raise", self.policy, "--seeds", "0,1,3")
        code, out, _ = run(*words, "--name", "cli", "--detach")
        self.assertEqual((code, len(self.lake.runs)), (0, 2))
        self.assertIn("dl bundle result cli", out)
        code, out, err = run("result", "cli")
        self.assertEqual(code, 0)
        self.assertIn("3 of 3 starts passed, 100%", out)
        self.assertIn("/me/sources/evaluations/cube-raise/cli?view=visualize", out)
        self.assertIn("3 of 3 starts done", err)
        code, out, _ = run("result", "cli", "--json")
        self.assertEqual(json.loads(out)["rate"], 1)
        self.assertEqual(run("cancel", "cli")[:2], (0, "cli: 0 runs stopped\n"))
        for name in ("other", "*", "../cli"):
            code, out, err = run("result", name)
            self.assertEqual((code, out), (1, ""))
            self.assertIn(f"error: me has no evaluation {name}", err)

    def test_a_scene_travels_once_and_the_archive_is_always_the_same(self):
        def sent(shard, *starts):
            run = self.work / f"{shard}-{len(starts)}"
            (run / "playback/model").mkdir(parents=True)
            for seed, files in enumerate(starts):
                text = json.dumps({"files": files.split()})
                (run / f"playback/seed-{seed}.json").write_text(text)
                for name in files.split():
                    (run / "playback/model" / name).write_text(name)
            hosted_shard._send(run, shard, self.work / "a.tar.gz")
            with tarfile.open(self.work / "a.tar.gz") as archive:
                names = [name for name in archive.getnames() if "/model/" in name]
            return " ".join(sorted(Path(name).name for name in names))

        self.assertEqual(sent(0, "arm cup", "arm cup"), "arm cup")
        self.assertEqual(sent(1, "arm cup", "arm cup"), "")
        self.assertEqual(sent(1, "arm cup", "arm jug", "arm cup"), "cup jug")
        self.assertEqual(sent(1, "arm cup"), "arm cup")
        self.assertEqual(sent(1), "")
        for name in ("one", "two"):
            hosted._pack(self.root, self.work / name)
        self.assertEqual(*((self.work / n).read_bytes() for n in ("one", "two")))

    def test_the_plan_names_the_packages_of_the_container(self):
        with patch.object(hosted, "SIMULATOR", {"mujoco": "1.2.3"}):
            packages = self.start()[0]["packages"]
        ours = installed(("vuer-lab", "vuer-env"))
        self.assertEqual(packages, ours | {"mujoco": "1.2.3"})
