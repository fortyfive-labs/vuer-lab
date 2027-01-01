"""One evaluation in several shards: the plan, the shards, and putting them together."""

import json
import os
import shutil
from unittest.mock import DEFAULT, patch

from test_ledger import LIFT, STORED, VERIFIER, Tasks

from vuer_lab import runs, tested
from vuer_lab.closed import _written
from vuer_lab.plans import _check, make_plan, merge_shards, score_shard
from vuer_lab.runs import run_evaluation, verify_run
from vuer_lab.tasks.folders import load_scoring

SEEDS = (7, 0, 3, 2, 9, 4, 1)  # 2 is not a fair start
REST = "class Policy:\n    def __call__(self, now):\n        return [0.3]\n"


@STORED
class Shards(Tasks):
    def setUp(self):
        super().setUp()
        self.files = self.root / "work"
        self.files.mkdir()
        self.policy = self.files / "lift.py"
        self.policy.write_text(LIFT)

    def plan(self, **options):
        options = {"name": "raise-1", "size": 3, **options}
        made = make_plan(self.root, "cube-raise", self.policy, SEEDS, **options)
        return json.loads(json.dumps(made))  # it goes to other machines as a file

    def score(self, plan, shard, attempt=1, **options):
        out = self.files / f"{plan['name']}-{shard}-{attempt}"
        options = {"bundle": self.root, "policy": self.policy, "out": out, **options}
        score_shard(plan, shard, attempt, **options)
        return out

    def merge(self, plan, folders, out="all", **options):
        return merge_shards(plan, folders, self.files / out, **options)

    def test_shards_give_the_same_as_one_run(self):
        plan = self.plan()
        self.assertEqual(plan["shards"], [[7, 0, 3], [2, 9, 4], [1]])
        folders = [self.score(plan, shard) for shard in (2, 0, 1)]
        merged = self.merge(plan, folders)
        whole = run_evaluation(
            self.open(), self.policy, SEEDS, out=self.files / "whole"
        )
        keys = ("seed", "verdict", "reason", "results")
        self.assertEqual(
            [{key: result[key] for key in keys} for result in merged["results"]],
            [{key: result[key] for key in keys} for result in whole],
        )
        self.assertEqual((merged["complete"], merged["missing"]), (True, []))
        self.assertEqual(merged["rate"], 1)
        rewards = [self.files / name / runs.REWARD_FILE for name in ("all", "whole")]
        self.assertEqual(*(file.read_text() for file in rewards))
        self.assertEqual(self.numbers("all"), self.numbers("whole"))

    def numbers(self, out):
        """Every number of every step, by seed."""
        return {
            event["trialId"]: event["samples"]
            for file in runs._journals(self.files / out)
            for event in runs._events(file)
            if event["type"] == "metric.samples"
        }

    def test_a_missing_shard_leaves_no_rate(self):
        plan = self.plan()
        merged = self.merge(plan, [self.score(plan, 0), self.score(plan, 2)])
        self.assertEqual((merged["complete"], merged["rate"]), (False, None))
        self.assertEqual((merged["missing"], merged["unfinished"]), ([2, 9, 4], [1]))
        self.assertEqual([r["seed"] for r in merged["results"]], [7, 0, 3, 1])
        self.assertFalse((self.files / "all" / runs.REWARD_FILE).exists())
        nothing = self.merge(plan, [], "nothing")
        self.assertEqual(nothing["missing"], list(SEEDS))

    def test_the_newest_attempt_counts_also_without_a_result(self):
        plan = self.plan(size=7)
        first = self.score(plan, 0)

        def stop(result):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.score(plan, 0, 2, say=stop)
        second = self.files / "raise-1-0-2"
        merged = self.merge(plan, [second, first])
        self.assertEqual((merged["complete"], merged["rate"]), (False, None))
        self.assertEqual([r["attempt"] for r in merged["results"]], [2])
        self.assertEqual(merged["missing"], list(SEEDS[1:]))
        third = self.score(plan, 0, 3)
        merged = self.merge(plan, [first, second, third], "third")
        self.assertEqual({r["attempt"] for r in merged["results"]}, {3})
        self.assertTrue(merged["complete"])
        # The third one was started somewhere, and nothing is known about it.
        merged = self.merge(plan, [first, second], "unknown", newest={0: 3})
        self.assertEqual((merged["results"], merged["complete"]), ([], False))
        for newest in ({"0": 3}, {1: 1}, {0: 4}, {0: "3"}):
            with self.subTest(newest), self.assertRaises(ValueError):
                self.merge(plan, [first], "odd", newest=newest)
        self.assertFalse((self.files / "odd").exists())
        with self.assertRaisesRegex(ValueError, "allows 3 attempts"):
            self.score(plan, 0, 4)

    def test_a_shard_runs_only_what_was_planned(self):
        plan = self.plan()
        other = self.files / "other"
        other.mkdir()
        (other / "lift.py").write_text(REST)
        with self.assertRaisesRegex(ValueError, "policy here differs from the plan"):
            self.score(plan, 0, policy=other / "lift.py")
        model = self.files / "model.bin"
        model.write_bytes(b"weights")
        with self.assertRaisesRegex(ValueError, "inputs here differs from the plan"):
            self.score(plan, 0, inputs={"model": model})
        link = self.files / "link.py"
        link.symlink_to(self.policy)
        for wrong in ({"policy": link}, {"inputs": {"model": link}}):
            with self.assertRaisesRegex(ValueError, "is a link. Pass the file"):
                given = {"policy": self.policy, **wrong}
                make_plan(self.root, "cube-raise", seeds=SEEDS, name="raise-1", **given)
        for value in ("fast", self.files / "no-such.bin"):
            with self.assertRaisesRegex(ValueError, "must be the Path of a file"):
                self.plan(inputs={"model": value})
            with self.assertRaisesRegex(ValueError, "must be the Path of a file"):
                self.score(plan, 0, inputs={"model": value})
        with (
            patch.object(tested, "version", lambda name: "9"),
            self.assertRaisesRegex(ValueError, "packages here differs from the plan"),
        ):
            self.score(plan, 0)
        (self.folder / "verifier.md").write_text("It is held.\n")
        with self.assertRaisesRegex(ValueError, "bundle here differs from the plan"):
            self.score(plan, 0)
        self.assertEqual(list(self.files.glob("raise-1-*")), [])

    def test_ledgers_of_something_else_are_refused(self):
        plan = self.plan()
        mine = self.score(plan, 0)
        for other, text in (
            (self.plan(name="raise-2"), "is not a part of raise-2"),
            (self.plan(size=4), "ran by another plan of the name raise-1"),
            (self.plan(starts="drawn"), "ran by another plan of the name raise-1"),
        ):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                self.merge(other, [mine])
        with self.assertRaisesRegex(ValueError, "are the same attempt"):
            self.merge(plan, [mine, shutil.copytree(mine, self.files / "copy")])
        odd = self.score(plan, 1)
        journal = odd / "ledger/events.jsonl"
        written = journal.read_text()
        journal.write_text(written.replace('"max_steps":5', '"max_steps":6'))
        with self.assertRaisesRegex(ValueError, "raise-1-1-1 cannot be read"):
            self.merge(plan, [mine, odd])
        # A copy that broke off, at the end of a line, within one, or before the file.
        lines = written.splitlines(keepends=True)
        for text in ("".join(lines[:-1]), written[: len(written) // 2], ""):
            journal.write_text(text)
            with self.assertRaisesRegex(ValueError, "raise-1-1-1 cannot be read"):
                self.merge(plan, [mine, odd])
        journal.write_text("[]\n")
        with self.assertRaisesRegex(ValueError, "raise-1-1-1 cannot be read"):
            self.merge(plan, [mine, odd])
        journal.unlink()
        with self.assertRaisesRegex(ValueError, "number of the attempt in newest"):
            self.merge(plan, [mine, odd])
        if os.geteuid():  # its results may be there, so nobody should leave it out
            journal.parent.chmod(0)
            with self.assertRaisesRegex(ValueError, "cannot be read: .*Permission"):
                self.merge(plan, [mine, odd])
            journal.parent.chmod(0o700)
        self.assertFalse((self.files / "all").exists())
        self.merge(plan, [mine])
        loose = self.plan(name="loose", packages={})
        folders = [self.score(loose, 0)]
        with patch.object(tested, "version", lambda name: "9"):
            folders.append(self.score(loose, 1))
        with self.assertRaisesRegex(ValueError, r"packages\.vuer-env is .* and 9"):
            self.merge(loose, folders, "loose")
        with self.assertRaisesRegex(FileExistsError, "Choose a new folder"):
            self.merge(plan, [mine])

    def test_a_merged_evaluation_is_judged_again(self):
        plan = self.plan()
        self.merge(plan, [self.score(plan, shard) for shard in range(3)])
        out = self.files / "all"
        text = self.cli("verify", out)
        self.assertIn("6 of 6 fair starts passed", text)
        self.assertIn("1 starts were not fair", text)
        self.assertIn("0 verdicts differ", text)
        again = verify_run(out, load_scoring(self.folder).verify)
        self.assertEqual([result["seed"] for result in again], list(SEEDS))
        code = self.folder / "verifier.py"
        then = code.stat().st_mtime_ns
        code.write_text(VERIFIER.replace("0.5", "5.0"))
        os.utime(code, ns=(then, then))  # as for a change within the same second
        text = self.cli("verify", out)
        self.assertIn("0 of 6 fair starts passed", text)
        self.assertIn("6 verdicts differ", text)
        self.assertIn("verifier.py has changed since the run", text)

    def test_a_merged_evaluation_is_a_run_for_everything_else(self):
        plan = self.plan()
        self.merge(plan, [self.score(plan, 0)])
        out = self.files / "all"
        self.assertEqual(out.stat().st_mode & 0o777, 0o700)
        names = {file.name for file in _written(out)}
        known = {"plan.json", "events.jsonl", "aggregate.json", "cicd.json"}
        self.assertLessEqual(known | {"steps.csv", "episode.json"}, names)
        self.assertTrue(tested._skipped(out))
        self.assertEqual(tested.describe_checkout(self.root), plan["bundle"])
        # Other programs write beside a run, as with its videos or while it is saved.
        (out / "episodes").mkdir()
        (out / ".aggregate.json.x1").write_text("")
        self.assertEqual(tested.describe_checkout(self.root), plan["bundle"])
        sent = []

        def dl(*words):
            sent.append(words)
            return DEFAULT

        with (
            patch("vuer_lab.runs.shutil.which", lambda name: name),
            patch("vuer_lab.runs._dl", side_effect=dl) as ran,
        ):
            ran.return_value.returncode, ran.return_value.stdout = 0, "sent"
            runs.upload(out, "team/scores")
            runs.upload(self.files / "raise-1-0-1", "team/scores")
        places = [words[words.index("--to") + 1] for words in sent if "--to" in words]
        self.assertRegex(places[0], r"^cube-raise/raise-1-[0-9a-f]{6}$")
        self.assertEqual(places[1], f"{places[0]}/shard-000/attempt-1")
        # Only a new Source gets the page with all evaluations. It may have its own.
        pages = [words for words in sent if words[2].endswith("/.dreamrc")]
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0][3:], ("--source", "scores", "--namespace", "team"))
        sent.clear()
        with (
            patch("vuer_lab.runs.shutil.which", lambda name: name),
            patch("vuer_lab.runs._dl", side_effect=dl) as ran,
        ):
            ran.return_value.stderr, ran.return_value.stdout = "already exists", ""
            ran.return_value.returncode = 1
            with self.assertRaisesRegex(ValueError, "could not upload"):
                runs.upload(out, "team/scores")
        self.assertEqual([words[1] for words in sent], ["create", "upload"])

    def test_a_plan_that_makes_no_sense(self):
        for options, text in (
            ({"size": 0}, "size must be"),
            ({"attempts": True}, "attempts must be"),
            ({"starts": "mine"}, "starts is one of"),
            ({"max_steps": "5"}, "max_steps must be"),
            ({"env": "bnech"}, "has no env 'bnech'"),
            ({"name": " "}, "needs a name"),
            ({"name": "../other"}, "needs a name"),
        ):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                self.plan(**options)
        with self.assertRaisesRegex(ValueError, "must not repeat"):
            _check({**self.plan(), "shards": [[1, 2], [2]]})
        with self.assertRaisesRegex(ValueError, "not a plan that this version"):
            _check({**self.plan(), "format": "vuer-lab.plan/2"})
        with self.assertRaisesRegex(ValueError, "no empty shard"):
            _check({**self.plan(), "shards": [1, 2]})
        with self.assertRaisesRegex(ValueError, "no shard 3"):
            self.score(self.plan(), 3)
        with self.assertRaisesRegex(ValueError, "A plan needs a .py policy file"):
            make_plan(self.root, "cube-raise", "wss://host:1", [1], name="x")
