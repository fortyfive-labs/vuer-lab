"""``dl bundle run``: an evaluation on DreamLake's compute, here with folders in its place."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import threading
import time
import unittest
from importlib.util import find_spec
from itertools import chain, repeat
from pathlib import Path
from unittest.mock import Mock, patch

from test_checkpoint import TORCH, describe, pack, save
from test_ledger import LIFT, STORED, Tasks

from vuer_lab import hosted, hosted_shard, runs
from vuer_lab.runs import verify_run
from vuer_lab.tested import installed

HOSTED = unittest.skipUnless(find_spec("dreamlake"), "install vuer-lab[hosted]")
REST = "class Policy:\n    def __call__(self, now):\n        return [0.3]\n"


class File:
    """A ``dls.Source`` whose files are in a folder."""

    def __init__(self, at):
        self.at, self.path = at, str(at)

    def __truediv__(self, more):
        return File(self.at / more)

    def glob(self, pattern):
        self._must(self.at.is_dir())
        return [File(at) for at in sorted(self.at.glob(pattern))]

    def download(self, to):
        self._must(self.at.is_file())
        Path(to).mkdir(exist_ok=True)
        return Path(shutil.copy(self.at, to))

    def _must(self, there):
        import dreamlake.lakeshore as dls

        if not there:
            raise dls.SourceNotFound(self.path)


class Folders(hosted.DreamLake):
    """Both Sources are folders, and a run happens when somebody waits for it."""

    def __init__(self, at):
        super().__init__("me")
        self.at, self.runs, self.ends, self.shown = at, {}, {}, []
        self.lock, self.scenes = threading.Lock(), []

    def _at(self, source, folder=""):
        return File(self.at / source / folder)

    def send(self, out, owner, source, folder):
        shutil.copytree(out, self.at / source / folder, dirs_exist_ok=True)

    def listed(self, *words):
        """What ``dl source browse --json`` says."""
        folder = self.at / words[words.index("--source") + 1] / words[2]
        files = [
            {"path": str(at), "modifiedAt": f"{at.stat().st_mtime:015.3f}"}
            for at in folder.iterdir()
        ]
        return subprocess.CompletedProcess(words, 0, json.dumps(files), "")

    def show(self, folder, *parts):
        self.shown.append(folder)
        super().show(folder, *parts)

    def compute(self):
        return "team/machines"

    def submit(self, record, shard, attempt):
        key = self._key(record, shard, attempt)
        with self.lock:
            self.runs.setdefault(key, (record, shard, attempt))
        return key

    def started(self, record, shard, attempt):
        key = self._key(record, shard, attempt)
        return key if key in self.runs else None

    def cancel(self, run, record):
        import dreamlake.lakeshore as dls

        fresh = run not in self.ends
        self.ends.setdefault(run, dls.RunCancelled("the run was cancelled"))
        return fresh

    def wait(self, run, record, to):
        record, shard, attempt = self.runs[run]
        plan, ended = record["plan"], self.ends.get(run)
        if isinstance(ended, Exception):
            raise ended
        policy = plan["policy"]
        if ended is None:
            out = self.ends[run] = self.at / run.replace("/", "-")
            out.mkdir()

            def kept(digest, name):
                return self.at / hosted.FILES / digest[7:23] / name

            with self.lock:  # one process, so one simulation at a time
                hosted_shard.score(
                    plan,
                    shard,
                    attempt,
                    kept(plan["bundle"]["files"], "bundle.tar.gz"),
                    policy.get("agent") or kept(policy["digest"], policy["file"]),
                    {
                        k: kept(plan["inputs"][k], n)
                        for k, n in record["inputs"].items()
                    },
                    out,
                )
        return self._unpacked(run, hosted.RESULT, to)

    def scene(self, run, record, to):
        self.scenes.append(run)
        self._unpacked(run, hosted.SCENE, to)

    def _unpacked(self, run, name, to):
        with tarfile.open(self.ends[run] / name) as archive:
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
        changes = {"UNLISTED": {}, "SIZE": 2, "SETTLE": 0, "make_source": Mock()}
        for where, name, value in (
            *((hosted, *change) for change in changes.items()),
            (hosted, "send", self.lake.send),
            (runs, "_dl", self.lake.listed),
        ):
            changed = patch.object(where, name, value)
            changed.start()
            self.addCleanup(changed.stop)

    def start(self, **options):
        options = {"episodes": 5, **options}
        task = options.pop("task", "cube-raise")
        policy = options.pop("policy", self.policy)
        return hosted.start(self.lake, self.root, task, policy, **options)

    def finish(self, started, scored=lambda answer: None):
        return hosted.finish(self.lake, started, lambda *done: None, scored)

    def key(self, record, shard, attempt=1):
        return self.lake._key(record, shard, attempt)

    def page(self, record):
        at = self.lake.at / hosted.PAGES / record["folder"]
        return (at / hosted.PAGE).read_text()

    def test_one_command_scores_a_policy_on_new_starts(self):
        started = self.start()
        plan, folder = started["plan"], started["folder"]
        self.assertEqual(plan["starts"], "drawn")
        self.assertEqual([len(shard) for shard in plan["shards"]], [2, 2, 1])
        self.assertEqual(started["config"]["compute"], "team/machines")
        self.assertEqual(started["config"]["resources"], hosted.RESOURCES)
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
        self.assertEqual(given["plan"]["starts"], "given")
        self.assertEqual(self.start(name="given", seeds=[4, 1, 3]), given)
        with self.assertRaisesRegex(ValueError, "with other starts"):
            self.start(name="given", seeds=[4, 1, 2])

    def test_only_what_a_policy_cannot_cause_is_tried_again(self):
        import dreamlake.lakeshore as dls

        started = self.start(seeds=[0, 1, 3, 4, 6, 7], name="tries")
        lost, full = dls.WorkerLost("gone"), dls.OutOfMemory("too much")
        self.lake.ends |= {
            self.key(started, 0): lost,
            self.key(started, 1): full,
            self.key(started, 2, 1): dls.SetupFailed("no network"),
            self.key(started, 2, 2): dls.InputError("it waited too long"),
            self.key(started, 2, 3): lost,
        }
        answer = self.finish(started)
        self.assertEqual((answer["complete"], answer["rate"]), (False, None))
        self.assertEqual([r["seed"] for r in answer["results"]], [0, 1])
        self.assertEqual({r["attempt"] for r in answer["results"]}, {2})
        self.assertEqual(answer["ended"], {"1": "too much", "2": "gone"})
        places = [(0, 1), (0, 2), (1, 1), (2, 1), (2, 2), (2, 3)]
        runs = {self.key(started, *place) for place in places}
        self.assertEqual(set(self.lake.runs), runs)
        text = hosted.report(started["plan"], answer)
        self.assertIn("not finished, 2 of 6 starts have a result", text)
        self.assertIn("1 runs: too much", text)
        # Asking again tries only what was lost. The last attempt counts, and no other.
        del self.lake.ends[self.key(started, 0)]
        answer = self.finish(started)
        self.assertEqual(answer["ended"], {"1": "too much"})
        attempts = {r["seed"]: r["attempt"] for r in answer["results"]}
        self.assertEqual(attempts, {0: 2, 1: 2, 6: 4, 7: 4})
        self.assertEqual(set(self.lake.runs), runs | {self.key(started, 2, 4)})

    def test_a_cancelled_evaluation_starts_nothing_any_more(self):
        import dreamlake.lakeshore as dls

        started = self.start(name="stop")
        for shard in (0, 1):
            self.lake.submit(started, shard, 1)
        self.lake.wait(self.key(started, 0), started, self.work / "one")
        self.assertEqual(hosted.cancel(self.lake, started), 1)
        answer = self.finish(started)
        self.assertEqual(len(answer["results"]), 2)
        self.assertEqual(set(answer["ended"]), {"1", "2"})
        self.assertEqual(len(self.lake.runs), 2)
        with self.assertRaisesRegex(ValueError, "stop was cancelled"):
            self.start(name="stop")
        # Another computer waits, and its run is lost at that moment.
        started = self.start(name="late", episodes=2)

        def lost(run, record, to):
            self.lake.stop("late")
            raise dls.WorkerLost("gone")

        with patch.object(self.lake, "wait", lost):
            self.assertEqual(self.finish(started)["ended"], {"0": "gone"})
        self.assertNotIn(self.key(started, 0, 2), self.lake.runs)
        # Somebody cancels between the look and the start, so nobody else sees this run.
        started = self.start(name="between", episodes=2)
        submit = self.lake.submit

        def begin(*words):
            self.lake.stop("between")
            return submit(*words)

        with patch.object(self.lake, "submit", begin):
            answer = self.finish(started)
        self.assertEqual(answer["ended"], {"0": hosted.CANCELLED})

    def test_a_name_belongs_to_whoever_was_first(self):
        def late(**options):
            """Another computer, which looked for the name before the first had stored it."""
            looks = chain([lambda name: None], repeat(self.lake.find))
            with patch.object(self.lake, "find", lambda name: next(looks)(name)):
                return self.start(name="mine", **options)

        first = self.start(name="mine", seeds=[0, 1, 3])
        records = self.lake.at / hosted.FILES / hosted.RECORDS / "mine"
        os.utime(next(records.iterdir()), (1e9, 1e9))
        self.assertTrue(self.finish(first)["complete"])
        page = self.page(first)
        self.assertEqual(late(seeds=[0, 1, 3]), first)
        self.assertEqual(len([*records.iterdir()]), 2)
        self.assertEqual(self.page(first), page)
        with self.assertRaisesRegex(ValueError, "with other run config"):
            late(seeds=[0, 1, 3], config={"compute": "team/others"})
        with self.assertRaisesRegex(ValueError, "with other starts"):
            late()
        self.assertEqual(self.lake.find("mine"), first)

    def test_two_computers_may_wait_for_the_same_evaluation(self):
        import dreamlake.lakeshore as dls

        started = self.start(name="both", seeds=[0, 1, 3, 4])
        for attempt in range(1, hosted.TRIES + 1):
            self.lake.ends[self.key(started, 1, attempt)] = dls.WorkerLost("gone")
        begin, wait = self.lake.submit, self.lake.wait

        def slow(run, record, to):
            # The other one starts another attempt while this one waits for shard 0.
            if run == self.key(started, 0):
                while self.key(started, 1, hosted.TRIES) not in self.lake.runs:
                    time.sleep(0.01)
                begin(record, 1, hosted.TRIES + 1)
            return wait(run, record, to)

        with patch.object(self.lake, "wait", slow):
            answer = self.finish(started)
        self.assertEqual((answer["complete"], answer["ended"]), (True, {}))
        self.assertEqual(len(self.lake.runs), hosted.TRIES + 2)
        # Pages that do not belong to the answer are stored again.
        page = self.page(started)
        at = self.lake.at / hosted.PAGES / started["folder"] / hosted.PAGE
        at.write_text("Not finished")
        self.assertEqual(self.finish(started)["rate"], answer["rate"])
        self.assertEqual(self.page(started), page)

    def test_an_interrupted_evaluation_can_be_finished(self):
        def cut(folder, *parts):
            show(folder, *parts[:-1])
            raise KeyboardInterrupt

        show = self.lake.show
        with patch.object(self.lake, "show", cut), self.assertRaises(KeyboardInterrupt):
            self.start(name="mine")
        started = self.lake.find("mine")
        with patch.object(self.lake, "show", cut), self.assertRaises(KeyboardInterrupt):
            self.finish(started)
        runs = len(self.lake.runs)
        shutil.rmtree(self.lake.at / hosted.PAGES)
        self.assertTrue(self.finish(started)["complete"])
        pages = self.lake.at / hosted.PAGES / started["folder"]
        self.assertTrue((pages / "starts").is_dir())
        self.assertEqual(len(self.lake.runs), runs)

    def test_a_scene_comes_from_a_shard_that_has_it(self):
        def left(shard, *starts):
            """What ``wait`` and then ``scene`` unpack."""
            run = self.work / f"shard-{shard}"
            run.mkdir()
            made = self.work / f"made-{shard}"
            (made / "playback/model").mkdir(parents=True)
            for seed, files in enumerate(starts):
                text = json.dumps({"files": files.split()})
                (made / f"playback/seed-{seed}.json").write_text(text)
                for name in files.split():
                    (made / "playback/model" / name).write_text(name)
            hosted_shard._send(made, made)
            self.lake.ends[self.key(started, shard)] = made
            self.lake.submit(started, shard, 1)
            self.lake._unpacked(self.key(started, shard), hosted.RESULT, run)
            return 1, run, None

        started = self.start(name="scenes")
        shards = {
            2: left(2, "arm jug", "arm jug"),
            1: left(1, "arm cup", "arm cup"),
            0: (1, None, "too much"),
            3: left(3, "arm cup", "arm jug"),
        }
        load, failures = self.lake.scene, iter([OSError("no network")])

        def scene(*words):
            load(*words)
            if error := next(failures, None):
                shutil.rmtree(words[2] / "playback/model")
                raise error

        with patch.object(self.lake, "scene", scene):
            hosted._scenes(self.lake, started, shards)
        self.assertEqual(self.lake.scenes, [self.key(started, n) for n in (1, 1, 2)])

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

    @TORCH
    def test_a_trained_policy_needs_no_file_of_its_own(self):
        policy = save(self.work / "policy.pt", self.open(), 0.875)
        started = self.start(policy=policy, seeds=[0, 1, 3])
        self.assertEqual(started["plan"]["policy"]["file"], "policy.pt")
        answer = self.finish(started)
        self.assertEqual(answer["rate"], 1)
        text = hosted.report(started["plan"], answer)
        self.assertIn("Policy      policy.pt  sha256:", text)

    def test_a_policy_of_another_task_gets_no_score(self):
        import dreamlake.lakeshore as dls

        policy = describe(self.work / "policy.pt", self.open(), action_space={})
        started, score = self.start(policy=policy), hosted_shard.score

        def remote(*args):
            try:
                score(*args)
            except ValueError as error:  # as it comes back from the machine
                raise dls.RemoteError(str(error)) from None

        with patch.object(hosted_shard, "score", remote):
            answer = self.finish(started)
        self.assertEqual((answer["results"], answer["rate"]), ([], None))
        self.assertEqual(len(self.lake.runs), 3)  # a second try would not help
        text = hosted.report(started["plan"], answer)
        self.assertIn("not finished, 0 of 5 starts have a result", text)
        self.assertRegex(text, "3 runs: policy.pt does not fit this task: action has")

    def test_what_cannot_run_is_refused_before_anything_is_stored(self):
        broken, text = self.work / "broken.py", self.work / "policy.txt"
        other, trained = self.work / "other.pt", self.work / "policy.pt"
        pack(other, b"", constants="")
        describe(trained, self.open())
        broken.write_text("class Policy\n")
        text.write_text("")
        self.bundle.entries["code"] = {"kind": "task", "uses": ["tasks/code/"]}
        self.bundle.save()
        for options, why in (
            ({"task": "nothing"}, "It has .*cube-raise"),
            ({"task": "code"}, "no instruction.md"),
            (
                {"policy": self.work / "missing.py"},
                "a .py file, a policy.pt, oracle or nop",
            ),
            ({"policy": text}, "a .py file, a policy.pt, oracle or nop"),
            ({"policy": broken}, "is not Python"),
            ({"policy": other}, "is a TorchScript file"),
            ({"policy": trained, "inputs": {"a": broken}}, "takes no --input"),
            ({"name": "a/b"}, "needs a name"),
            ({"seeds": [1, 1]}, "must not repeat"),
            ({"inputs": {"my-model": broken}}, "'my-model' cannot be the name"),
            ({"policy": "oracle:fast"}, "no solution"),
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
        config = self.start(config=hosted.read_config(file))["config"]
        self.assertEqual((config["compute"], config["timeout_s"]), ("a/b", 60))
        self.assertEqual(config["resources"], {**hosted.RESOURCES, "gpu": 1})

    def test_many_starts_are_still_at_most_twenty_runs(self):
        plan = self.start(episodes=1000)["plan"]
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
        code, out, _ = run(*words, "--name", "cli", "--detach", "--json")
        self.assertEqual((code, json.loads(out)["name"]), (0, "cli"))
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

    def test_a_scene_travels_by_itself_and_the_archive_is_always_the_same(self):
        def sent(*starts):
            run = self.work / f"run-{len(starts)}-{len(set(starts))}"
            (run / "playback/model").mkdir(parents=True)
            for seed, files in enumerate(starts):
                text = json.dumps({"files": files.split()})
                (run / f"playback/seed-{seed}.json").write_text(text)
                for name in files.split():
                    (run / "playback/model" / name).write_text(name)
            hosted_shard._send(run, self.work)
            found = []
            for file in (hosted.RESULT, hosted.SCENE):
                with tarfile.open(self.work / file) as archive:
                    names = [name for name in archive.getnames() if "/model/" in name]
                found.append(" ".join(sorted(Path(name).name for name in names)))
            return tuple(found)

        self.assertEqual(sent("arm cup", "arm cup"), ("", "arm cup"))
        self.assertEqual(sent("arm cup", "arm jug", "arm cup"), ("cup jug", "arm"))
        self.assertEqual(sent("arm cup"), ("", "arm cup"))
        self.assertEqual(sent(), ("", ""))
        for name in ("one", "two"):
            hosted.pack(self.root, self.work / name)
        self.assertEqual(*((self.work / n).read_bytes() for n in ("one", "two")))

    def test_the_plan_names_the_packages_of_the_container(self):
        with patch.object(hosted, "UNLISTED", {"mujoco": "1.2.3"}):
            packages = self.start()["plan"]["packages"]
        ours = installed(("vuer-lab", "vuer-env"))
        self.assertEqual(packages, ours | {"mujoco": "1.2.3"})
        file = self.root / "requirements.txt"
        file.write_text("vuer_lab==0.2.5\nnumpy==2.4.6\npillow>=12\n")
        with patch.object(hosted, "UNLISTED", {"mujoco": "1.2.3"}):
            said = io.StringIO()
            with contextlib.redirect_stderr(said):
                packages = hosted._packages(self.root)
            self.assertEqual(packages, {"mujoco": "1.2.3", "numpy": "2.4.6"})
            self.assertIn("pillow>=12 is no NAME==VERSION", said.getvalue())
            file.write_text("mujoco-core==4.2.0\n")
            self.assertEqual(hosted._packages(self.root), {"mujoco-core": "4.2.0"})
