"""Tasks with a score.py and a verifier.py: the ledger, the runs and the handout."""

import contextlib
import io
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
import unittest
import warnings
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_open_env import ENV, OpenEnv
from test_open_env import VERIFIER as VERIFIER_THAT_WATCHES
from vuer_env.vector import SyncVecEnv

from vuer_lab.agents import instruction
from vuer_lab.bundles import _remember, open_env, open_task, task_env
from vuer_lab.cli import main
from vuer_lab.config import check_seeds, draw_seeds
from vuer_lab.dash import origin
from vuer_lab.episodes import check_task, evaluate_episodes
from vuer_lab.policy_process import PolicyError, PolicyProcess
from vuer_lab.runs import run_evaluation, send, verify_run
from vuer_lab.tasks import Ledger
from vuer_lab.tasks.folders import load_scoring, load_task

ROOT = sys.platform == "linux" and os.geteuid() == 0
STORED = unittest.skipUnless(find_spec("dreamlake_eval"), "install vuer-lab[eval]")

SCORE = """
class Score:
    needs = {"cube"}

    def __init__(self, scene):
        self.start = scene.entities["cube"].height

    def step(self, scene, ledger):
        height = scene.entities["cube"].height
        ledger.metric("height_m", height)
        ledger.metric("rise_m", height - self.start)
        ledger.metric("reward", height * 2)
"""
VERIFIER = """
LIMIT_M = 0.5


def verify(ledger):
    if ledger["height_m"][0] > 0.35:
        return "not_evaluated", "starts_high"
    held_s = ledger.longest_s(ledger["height_m"] > LIMIT_M)
    ledger.result("held_s", held_s)
    return ("passed", None) if held_s >= 0.03 else ("failed", "not_held")
"""
LIFT = "class Policy:\n    def __call__(self, now):\n        return [0.9]\n"


class Tasks(unittest.TestCase):
    def setUp(self):
        # The tests may themselves run in a GitHub job or on a DreamLake machine.
        ours = ("GITHUB_", "DREAMLAKE_")
        kept = {k: v for k, v in os.environ.items() if not k.startswith(ours)}
        clean = patch.dict(os.environ, kept, clear=True)
        clean.start()
        self.addCleanup(clean.stop)
        catch = warnings.catch_warnings()
        catch.__enter__()
        self.addCleanup(catch.__exit__, None, None, None)
        warnings.simplefilter("ignore")
        bundle = OpenEnv("test_one_env_runs_both_tasks")
        bundle.setUp()
        self.addCleanup(bundle.doCleanups)
        self.bundle, self.root = bundle, bundle.root
        # Starts at 0.3, and with every third seed at 0.4, which is not a fair start.
        start = "options):\n        self.q = np.full(1, 0.4 if (seed or 0) % 3 == 2 else 0.3)"
        text = ENV.replace("options):\n        self.q = np.zeros(1)", start)
        (self.root / "envs/bench/env.py").write_text(text)
        self.folder = self.root / "tasks/cube-raise"
        (self.root / "tasks").chmod(0o700)  # some tests open the root to the policy
        (self.folder / "oracles").mkdir(parents=True)
        (self.folder / "figures").mkdir()
        for name in ("start", "fail"):
            (self.folder / f"figures/{name}.png").write_bytes(b"png")
        for name, text in {
            "instruction.md": "Raise the cube.\n\n![Start](figures/start.png)\n",
            "verifier.md": "It is held high.\n",
            "score.py": SCORE,
            "verifier.py": VERIFIER,
            "oracles/lift.py": LIFT,
        }.items():
            (self.folder / name).write_text(text)
        entry = {"kind": "task", "uses": ["tasks/cube-raise/"], "deps": {"#bench": {}}}
        bundle.entries["cube-raise"] = entry
        bundle.save()

    def open(self, **options):
        env = open_task(self.root, "cube-raise", **options)
        self.addCleanup(env.close)
        return env

    def cli(self, *args, code=None):
        out = io.StringIO()
        ends = self.assertRaises(SystemExit) if code else contextlib.nullcontext()
        both = contextlib.redirect_stdout(out), contextlib.redirect_stderr(out)
        with both[0], both[1], ends as caught:
            main(["--bundle", str(self.root), "--task", "cube-raise", *map(str, args)])
        if code:
            self.assertEqual(caught.exception.code, code)
        return out.getvalue()


class Scoring(Tasks):
    def test_the_ledger_starts_before_the_policy_and_the_rule_runs_once_at_the_end(
        self,
    ):
        env = self.open()
        rule, calls = env.scoring.verify, []
        env.scoring.verify = lambda ledger: calls.append(ledger.steps) or rule(ledger)
        observation, _ = env.reset(seed=0)
        self.assertEqual(env.scoring.ledger["height_m"].tolist(), [0.3])
        for step in range(5):
            self.assertEqual((env.verified, calls), (False, []))
            observation, reward, _, over, info = env.step([0.9])
            self.assertAlmostEqual(reward, 1.8)
            self.assertAlmostEqual(info["reward_terms"]["reward"], 1.8)
            self.assertEqual(set(observation["actor"]), {"qpos"})
        self.assertTrue(over and env.verified and env.last_verified)
        self.assertEqual((calls, env.failed), ([6], []))
        self.assertEqual(env.scoring.ledger.results, {"held_s": 0.05})

    def test_a_start_that_is_not_fair_has_no_verdict(self):
        report = evaluate_episodes(self.open(), "oracle", [0, 1, 2])
        self.assertEqual([r["success"] for r in report["results"]], [True, True, None])
        self.assertEqual(report["results"][2]["reason"], "starts_high")
        self.assertEqual(report["summary"]["success_rate"], 1.0)

    def test_check(self):
        report = check_task(self.open(), [0, 1, 2])
        self.assertEqual(report["problems"], [])
        rates = [a["summary"]["success_rate"] for a in report["agents"].values()]
        self.assertEqual(
            (list(report["agents"]), rates), (["nop", "oracle:lift"], [0, 1])
        )
        self.assertIn(
            "No start is a fair one", check_task(self.open(), [2])["problems"][0]
        )

    def test_one_world_per_ledger(self):
        def host():
            return open_env(self.root, task="cube_raise")

        batch = SyncVecEnv([host, host])
        hosts = batch.envs
        batch.reset(seed=0)
        for _ in range(5):
            batch.step(np.array([[0.9], [0.1]]))
        self.assertEqual([h.last_verified for h in hosts], [True, False])
        self.assertIsNot(hosts[0].scoring.ledger, hosts[1].scoring.ledger)
        with self.assertRaisesRegex(TypeError, "one environment for each world"):
            Ledger(0.1).metric("height_m", np.zeros(4))

    def test_mistakes_of_the_author(self):
        ledger = Ledger(0.1)
        with self.assertRaisesRegex(ValueError, "not a finite"):
            ledger.metric("a", float("nan"))
        ledger.metric("a", 1)
        ledger.next_step()
        with self.assertRaisesRegex(ValueError, "same metrics"):
            ledger.next_step()
        with self.assertRaisesRegex(KeyError, "score.py wrote no 'b'"):
            ledger["b"]
        (self.folder / "verifier.py").write_text(
            "def verify(ledger):\n    return True\n"
        )
        with self.assertRaisesRegex(ValueError, "must return a verdict"):
            evaluate_episodes(self.open(), "nop", [0])
        (self.folder / "verifier.py").unlink()
        with self.assertRaisesRegex(ValueError, "has no verifier.py"):
            self.open()

    def test_the_rule_can_read_a_file_beside_it(self):
        (self.folder / "answers.json").write_text('{"limit_m": 0.95}')
        rule = self.folder / "verifier.py"
        read = "json.loads((Path(__file__).parent / 'answers.json').read_text())"
        rule.write_text(
            "import json\nfrom pathlib import Path\n"
            + rule.read_text().replace("LIMIT_M = 0.5", f"LIMIT_M = {read}['limit_m']")
        )
        report = evaluate_episodes(self.open(), "oracle", [0])  # it lifts to 0.9
        self.assertEqual(report["results"][0]["reason"], "not_held")

    def test_the_task_names_its_env(self):
        self.bundle.entries["other"] = {"kind": "env", "uses": ["envs/other/"]}
        self.bundle.save()
        self.assertEqual(task_env(self.root, "cube_raise"), "bench")
        self.open()
        with self.assertRaisesRegex(ValueError, "Select a env"):
            open_env(self.root, task="cube_lift")

    def test_the_env_gives_what_a_policy_is_built_from(self):
        path = self.root / "envs/bench/env.py"
        old = "return scene, joint_positions(scene.joint_space)"
        new = (
            "from dataclasses import replace\n    robot = joint_positions(scene.joint_space)\n"
            "    return scene, replace(robot, policy_inputs=lambda env: {'goal': 0.9})"
        )
        path.write_text(path.read_text().replace(old, new))
        policy = self.root / "mine.py"
        policy.write_text(
            "class Policy:\n    def __init__(self, goal):\n        self.goal = [goal]\n"
            "    def __call__(self, now):\n        return self.goal\n"
        )
        for agent, rate in ((policy, 1.0), ("nop", 0.0)):
            report = evaluate_episodes(self.open(), agent, [0])
            self.assertEqual(report["summary"]["success_rate"], rate)


@STORED
class Runs(Tasks):
    def test_from_the_command_line(self):
        out = self.root / "runs/1"
        text = self.cli("evaluate", "oracle", "--episodes", 3, "--out", out)
        self.assertIn("seed 0: passed  held_s=0.05\n", text)
        self.assertIn("seed 2: not_evaluated  starts_high\n2 of 2 fair", text)
        self.assertEqual((out / "reward.txt").read_text(), "1.0\n")
        trials = json.loads((out / "ledger/eval.json").read_text())["trials"]
        self.assertEqual(
            [(trial["nodeId"], trial["caseId"]) for trial in trials],
            [(f"cube-raise[seed-{seed}]", "cube-raise") for seed in range(3)],
        )
        for path in (out, *out.rglob("*")):  # only for the owner
            mode = 0o700 if path in (out, out / "ledger") else 0o600
            if path.is_file() or mode == 0o700:
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), mode, path)
        self.assertIn(
            "already holds a run", self.cli("evaluate", "nop", "--out", out, code=2)
        )
        # Judging again needs neither the simulation nor the env.
        (self.root / "envs/bench/env.py").write_text("raise RuntimeError")
        before = (out / "ledger/events.jsonl").read_bytes()
        text = self.cli("verify", out)
        self.assertIn("seed 0: passed  held_s=0.05\n", text)
        self.assertIn("0 verdicts differ from the run", text)
        rule = self.folder / "verifier.py"
        rule.write_text(rule.read_text().replace("LIMIT_M = 0.5", "LIMIT_M = 0.95"))
        text = self.cli("verify", out)
        self.assertIn("seed 0: failed  (was passed)  not_held", text)
        self.assertIn("2 verdicts differ from the run\nverifier.py has changed", text)
        self.assertEqual((out / "ledger/events.jsonl").read_bytes(), before)
        score = self.folder / "score.py"
        score.write_text(score.read_text() + "# new\n")
        self.assertIn(
            "so the numbers are from the earlier one", self.cli("verify", out)
        )

    @unittest.skipIf(ROOT, "root can open every folder")
    def test_without_root_what_is_beside_the_run_does_not_matter(self):
        place, policy = self.root / "place", self.root / "mine.py"
        policy.write_text(LIFT)
        (place / "closed").mkdir(parents=True)
        (place / "closed").chmod(0o000)
        self.addCleanup((place / "closed").chmod, 0o700)
        with (self.folder / "instruction.md").open("a") as file:
            file.write("![Shared](../../../shared.png) and [this](verifier.py)\n")
        place.chmod(0o300)  # it may add a folder, and not look
        run_evaluation(self.open(), policy, [0], out=place / "1")
        place.chmod(0o700)
        self.assertEqual((place / "1/reward.txt").read_text(), "1.0\n")

    def test_the_folder_is_ready_for_dreamlake_and_one_command_uploads_it(self):
        out = self.root / "run"
        mine = self.root / "versions.json"
        mine.write_text(
            '{"plan": "nightly"}'
        )  # not the plan of an evaluation in shards
        self.cli(
            "evaluate", "oracle", "--episodes", 3, "--out", out, "--versions", mine
        )
        report = json.loads((out / "aggregate.json").read_text())
        self.assertTrue(report["complete"])
        self.assertEqual(len(report["rows"]), 3)
        self.assertEqual([view["metric"] for view in report["views"]], ["held_s"])

        tools, said = self.root / "bin", self.root / "said"
        tools.mkdir()
        (tools / "dl").write_text(
            f'#!/bin/sh\necho "$@" >> {said}\n'
            '[ "$2" = create ] && echo "(409) already exists" >&2 && exit 1\n'
            "echo Source: here\n"
        )
        (tools / "dl").chmod(0o755)
        with patch.dict(os.environ, {"PATH": f"{tools}:{os.environ['PATH']}"}):
            self.assertEqual(self.cli("upload", out, "team/runs"), "Source: here\n")
        create, upload = said.read_text().splitlines()
        self.assertIn("create runs --visibility private --namespace team", create)
        self.assertIn(f"--to cube-raise/{report['evaluationId'][:8]} -r", upload)
        self.assertIn("NAMESPACE/SOURCE", self.cli("upload", out, "runs", code=2))

    def test_a_folder_with_many_files_is_sent_in_parts(self):
        out, tools, said = self.root / "many", self.root / "tools", self.root / "parts"
        for name in ("README.md", "a/1", "a/2", "a/b/3", "a/b/4"):
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            (out / name).write_text(name)
        tools.mkdir()
        (tools / "dl").write_text(
            f'#!/bin/sh\n(echo "$5 $7"; cd "$3" && cat $(find . -type f | sort); echo) >> {said}\n'
            "echo Source: here\n"
        )
        (tools / "dl").chmod(0o755)
        with (
            patch.dict(os.environ, {"PATH": f"{tools}:{os.environ['PATH']}"}),
            patch("vuer_lab.runs.BATCH", 2),
        ):
            self.assertEqual(send(out, "team", "runs", "x/y"), "Source: here")
        parts = ["a/b/3a/b/4", "a/1a/2", "README.md"]
        expected = "".join(f"runs x/y\n{part}\n" for part in parts)
        self.assertEqual(said.read_text(), expected)

    def test_every_episode_is_one_dash_run_and_a_failure_there_keeps_the_score(self):
        saved, broken = [], []

        def dash(project, task, planned):
            self.assertEqual(planned, 2)

            def save(evaluation, result, ledger):
                if broken:
                    raise ConnectionError("no network")
                saved.append((project, task, result["seed"], len(ledger["height_m"])))
                return f"https://dreamlake.ai/{project.replace('/', '/dash/')}/{result['seed']}"

            return save

        with patch("vuer_lab.runs.dash_episodes", dash):
            words = ("evaluate", "oracle", "--episodes", 2, "--dash", "team/arm")
            self.assertIn("--dash needs --out", self.cli(*words, code=2))
            self.cli(*words, "--out", self.root / "a")
            broken.append(True)
            text = self.cli(*words, "--out", self.root / "b")
        self.assertEqual(
            [row[:3] for row in saved], [("team/arm", "cube-raise", i) for i in (0, 1)]
        )
        rows = json.loads((self.root / "a/aggregate.json").read_text())["rows"]
        self.assertEqual(
            [[a["uri"] for a in row["attempt"]["artifacts"]] for row in rows],
            [[f"https://dreamlake.ai/team/dash/arm/{i}"] for i in (0, 1)],
        )
        self.assertIn("2 of 2 fair starts passed\n2 episodes are not in Dash", text)
        self.assertEqual((self.root / "b/reward.txt").read_text(), "1.0\n")

    def test_on_a_dreamlake_machine_nothing_has_to_be_named(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        asked = []

        def dash(project, task, planned=None):
            if project.count("/") != 1:
                raise ValueError("not a project")
            asked.append(project)

            def save(evaluation, result, ledger):
                raise ConnectionError("no network")

            return save

        words = ("evaluate", "oracle", "--episodes", 1)
        os.environ["DREAMLAKE_DASH"] = "team/arm"
        with (
            patch("vuer_lab.dash.dash_episodes", dash),
            patch("vuer_lab.runs.dash_episodes", dash),
        ):
            text = self.cli(*words)  # not on a machine: nothing is stored
            self.assertIn("DREAMLAKE_DASH is not used: add --out", text)
            self.assertIn("1 of 1 fair starts passed", text)
            self.assertEqual((asked, (self.root / "outputs").exists()), ([], False))

            os.environ["DREAMLAKE_RUN_DIR"] = str(self.root / "machine")
            text = self.cli(*words)
            self.assertIn("1 episodes are not in Dash, the first: Connection", text)
            self.assertIn("Results: outputs/cube-raise\n", text)
            self.assertEqual(set(asked), {"team/arm"})
            self.assertIn("Results: outputs/cube-raise-2\n", self.cli(*words))
            for folder in ("cube-raise", "cube-raise-2"):
                self.assertTrue((self.root / "outputs" / folder / "cicd.json").exists())

            asked.clear()
            text = self.cli(*words, "--out", "mine", "--dash", "team/other")
            self.assertEqual((set(asked), "Results:" in text), ({"team/other"}, False))
            os.environ["DREAMLAKE_DASH"] = "wrong"
            text = self.cli(*words)
            self.assertIn("DREAMLAKE_DASH is not used: not a project", text)
            self.assertIn("1 of 1 fair starts passed", text)
        with patch("vuer_lab.cli.find_spec", return_value=None):
            self.assertIn("install vuer-lab[eval]", self.cli(*words))

    def test_a_dash_run_says_which_evaluation_it_belongs_to(self):
        made = []

        class Experiment:
            """The calls of the Dash client that an episode makes."""

            def __init__(self, prefix, **options):
                self.prefix, self.options, self.set = prefix, options, {}
                self.id = str(len(made))
                self.run = self
                made.append(self)

            def __enter__(self):
                return SimpleNamespace(
                    params=SimpleNamespace(
                        set=lambda **values: self.set.update(values)
                    ),
                    files=lambda: SimpleNamespace(save_text=lambda *_, **__: None),
                    metrics=lambda _: SimpleNamespace(log=lambda **__: None),
                )

            def __exit__(self, *_):
                return False

        words = ("evaluate", "oracle", "--episodes", 2, "--dash", "team/arm")
        with patch.dict(
            sys.modules, {"dreamlake": SimpleNamespace(Experiment=Experiment)}
        ):
            text = self.cli(*words, "--out", self.root / "a")
        self.assertNotIn("not in Dash", text)
        report = json.loads((self.root / "a/aggregate.json").read_text())
        self.assertEqual(
            [run.set for run in made],
            [
                {
                    "task": "cube-raise",
                    "seed": seed,
                    "verdict": "passed",
                    "reason": "",
                    "evaluation.id": report["evaluationId"],
                    "evaluation.planned": 2,
                }
                for seed in range(2)
            ],
        )

    def test_a_dash_run_knows_its_origin_and_nothing_else(self):
        self.assertEqual(origin(), {})
        os.environ.update(
            DREAMLAKE_RUN_URL="https://dreamlake.ai/run",
            GITHUB_REPOSITORY="team/tasks",
            GITHUB_SHA="abc",
            GITHUB_RUN_ID="7",
            GITHUB_TOKEN="secret",
            DREAMLAKE_API_KEY="secret",
        )
        known = {
            "origin.dreamlake_run": "https://dreamlake.ai/run",
            "origin.repository": "team/tasks",
            "origin.commit": "abc",
            "origin.github_run": "https://github.com/team/tasks/actions/runs/7",
        }
        self.assertEqual(origin(), known)

    def test_a_run_that_is_stopped_can_still_be_shown(self):
        path = self.root / "envs/bench/env.py"
        path.write_text(path.read_text().replace("episode_steps=5", "episode_steps=9"))
        policy, waits = self.root / "slow.py", self.root / "waits"
        policy.write_text(
            "import time\nfrom pathlib import Path\n\n\nclass Policy:\n"
            "    def __call__(self, now):\n"
            f"        if Path({str(waits)!r}).exists():\n            time.sleep(15)\n"
            "        return [0.9]\n"
        )
        start = "from vuer_lab.cli import main; main()"
        self.root.chmod(0o755)  # as root, the policy runs as another user
        for sent, code in ((signal.SIGTERM, 143), (signal.SIGKILL, -9)):
            with self.subTest(sent=sent.name):
                waits.unlink(missing_ok=True)
                out = self.root / sent.name
                words = ["--bundle", self.root, "--task", "cube-raise", "evaluate"]
                words += [policy, "--episodes", 3, "--out", out]
                run = subprocess.Popen(
                    [sys.executable, "-c", start, *map(str, words)],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                )  # fmt: skip
                self.addCleanup(run.stdout.close)
                self.assertIn("seed 0: passed", run.stdout.readline())
                waits.touch()  # the second or third episode now hangs
                time.sleep(1)
                run.send_signal(sent)
                self.assertEqual(run.wait(10), code)

                shown = json.loads((out / "cicd.json").read_text())
                self.assertEqual(shown["schemaVersion"], "dreamlake.cicd/v1")
                self.assertEqual(len(shown["records"]), 3)
                self.assertEqual(shown["records"][0]["status"], "passed")
                for name in (".dreamrc", "aggregate.json", "ledger/eval.json"):
                    self.assertTrue((out / name).is_file(), name)
                judged = verify_run(out, load_scoring(self.folder).verify)
                self.assertEqual(judged[0]["verdict"], "passed")
                ended = json.loads((out / "ledger/eval.json").read_text())["execution"]
                if sent == signal.SIGTERM:
                    self.assertEqual(ended, "interrupted")
                    self.assertFalse((out / "reward.txt").exists())
                else:
                    self.assertEqual(ended, "running")
                    self.assertEqual((out / "reward.txt").read_text(), "0\n")

                # The policy ended too, so it does not stand in the way of the next one.
                waits.unlink()
                words[-1] = self.root / f"after-{sent.name}"
                after = subprocess.run(
                    [sys.executable, "-c", start, *map(str, words)],
                    capture_output=True, text=True, timeout=60,
                )  # fmt: skip
                self.assertIn("2 of 2 fair starts passed", after.stdout, after.stderr)

    def test_a_run_stored_before_the_file_was_renamed(self):
        out = self.root / "run"
        self.cli("evaluate", "oracle", "--episodes", 1, "--out", out)
        for file in list(out.rglob("cicd.json")):
            old = file.read_text().replace("dreamlake.cicd/v1", "dreamlake.cict/v1")
            file.with_name("cict.json").write_text(old)
            file.unlink()
        self.assertIn("0 verdicts differ from the run", self.cli("verify", out))

    def test_many_steps_are_stored_in_groups_and_read_back_exactly(self):
        path = self.root / "envs/bench/env.py"
        path.write_text(
            path.read_text().replace("episode_steps=5", "episode_steps=250")
        )
        env, out = self.open(), self.root / "run"
        run_evaluation(env, "oracle", [0], out=out)
        events = [json.loads(x) for x in (out / "ledger/events.jsonl").open()]
        groups = [e for e in events if e["type"] == "metric.samples"]
        self.assertEqual([e["step"] for e in groups], [0, 100, 200])
        self.assertEqual(len(groups[2]["samples"]["height_m"]), 51)
        seen = []
        verify_run(out, lambda ledger: seen.append(ledger) or ("passed", None))
        for name, values in env.scoring.ledger.columns.items():
            self.assertEqual(seen[0].columns[name], values)

    def test_a_name_with_a_line_separator_is_read_back(self):
        (self.folder / "score.py").write_text(
            SCORE + '        ledger.metric("high\\u2028low", 1)\n'
        )
        out = self.root / "run"
        run_evaluation(self.open(), "oracle", [0], out=out)
        again = verify_run(out, load_scoring(self.folder).verify)
        self.assertEqual([r["verdict"] for r in again], ["passed"])

    def test_a_policy_that_breaks(self):
        policy = self.root / "broken.py"
        policy.write_text(
            "class Policy:\n    def __call__(self, now):\n"
            "        raise ValueError('a\\x00b\\x1b[2J\\nsecond line')\n"
        )
        out = self.root / "run"
        results = run_evaluation(self.open(), policy, [0, 2], out=out)
        # A start that is not fair does not count, whatever the policy does.
        self.assertEqual([r["verdict"] for r in results], ["failed", "not_evaluated"])
        self.assertRegex(results[0]["reason"], "^policy_error: .*second line$")
        again = verify_run(out, load_scoring(self.folder).verify)
        self.assertEqual([r["reason"] for r in again], [r["reason"] for r in results])
        self.assertEqual((out / "reward.txt").read_text(), "0.0\n")

    def test_a_policy_that_breaks_after_the_last_step(self):
        policy, out = self.root / "lift.py", self.root / "run"
        policy.write_text(LIFT)
        close, left = (
            PolicyProcess.close,
            "The policy left programs that cannot be ended",
        )

        def fails(process):
            ran = process._folder is not None
            close(process)
            if ran:
                raise PolicyError(left)

        with patch.object(PolicyProcess, "close", fails):
            results = run_evaluation(self.open(), policy, [0, 2], out=out)
        found = [(r["verdict"], r["success"], r["reason"]) for r in results]
        reason = f"policy_error: {left}"
        self.assertEqual(found[0], ("failed", False, reason))
        self.assertEqual(found[1], ("not_evaluated", None, "starts_high"))
        again = verify_run(out, load_scoring(self.folder).verify)
        self.assertEqual([r["reason"] for r in again], [reason, "starts_high"])
        self.assertEqual((out / "reward.txt").read_text(), "0.0\n")

    def test_a_simulation_that_breaks_is_not_a_score(self):
        env, out = self.open(), self.root / "run"
        env.scene.step = None
        with self.assertRaises(TypeError):
            run_evaluation(env, "oracle", [0], out=out)
        self.assertFalse((out / "reward.txt").exists())
        self.assertEqual(verify_run(out, None), [])
        with (out / "ledger/events.jsonl").open("a") as file:
            file.write('{"cut off')
        self.assertEqual(verify_run(out, None), [])
        with self.assertRaisesRegex(FileNotFoundError, "Expected a policy file"):
            run_evaluation(self.open(), "missing.py", [0], out=self.root / "none")
        self.assertFalse((self.root / "none").exists())

    def test_a_task_that_judges_during_the_simulation(self):
        out, file = self.root / "run", self.root / "lift.py"
        file.write_text(LIFT)
        with open_env(self.root, task="cube_lift") as env:
            results = run_evaluation(env, file, [0], out=out)
        self.assertEqual(results[0]["verdict"], "passed")
        with self.assertRaisesRegex(ValueError, "had no score.py"):
            verify_run(out, None)

    def test_a_policy_cannot_read_the_ledger_while_it_runs(self):
        out = self.root / "run"
        spy = self.root / "spy.py"
        spy.write_text(
            "import os, stat\n\n\nclass Policy:\n    def __call__(self, now):\n"
            f"        if os.getuid() == 10001:\n            try:\n"
            f"                os.listdir({str(out)!r})\n"
            "            except PermissionError:\n                return [0.9]\n"
            "            raise AssertionError('opened the run')\n"
            f"        mode = stat.S_IMODE(os.stat({str(out / 'ledger')!r}).st_mode)\n"
            "        assert mode == 0o700, oct(mode)\n"
            f"        mode = stat.S_IMODE(os.stat({str(out / 'cicd.json')!r}).st_mode)\n"
            "        assert mode == 0o600, oct(mode)\n        return [0.9]\n"
        )
        self.root.chmod(0o755)
        results = run_evaluation(self.open(), spy, [0, 1], out=out)
        self.assertEqual([r["reason"] for r in results], [None, None])


@STORED
class Tested(Tasks):
    """What the ledger tells about the files that a score depends on."""

    def setUp(self):
        super().setUp()
        self.entries, self.bench = self.bundle.entries, self.bundle.entries["bench"]
        self.env = self.root / "envs/bench/env.py"

    def tested(self, env=None, **options):
        self.number = getattr(self, "number", 0) + 1
        out = self.root / f"runs/{self.number}"
        run_evaluation(env or self.open(), "oracle", [0, 1], out=out, **options)
        trials = json.loads((out / "ledger/eval.json").read_text())["trials"]
        self.assertEqual(trials[0]["context"], trials[1]["context"])
        return trials[0]["context"]["tested"]

    def differ(self, one, two, *keys):
        self.assertEqual(
            {key for key in one | two if one.get(key) != two.get(key)}, set(keys)
        )

    def ref(self, name="lab/room@1"):
        ref = self.root / ".dreamlake/refs" / name
        ref.mkdir(parents=True)
        (ref / "room.xml").write_text("<mujoco/>")
        return ref

    def publish(self, *also, **index):
        """Write the index that ``dl bundle pull`` leaves beside the files."""
        from blake3 import blake3

        def files(folder):
            for path in sorted(folder.rglob("*")):
                name = path.relative_to(folder).as_posix()
                hidden = (
                    name.startswith((".dreamlake/", "runs/")) or "__pycache__" in name
                )
                if path.is_file() and (name in also or not hidden):
                    known = "blake3:" + blake3(path.read_bytes()).hexdigest()
                    yield {"path": name, "hash": known}

        refs = self.root.glob(".dreamlake/refs/*/*")
        index = {
            "ref": "lab/tasks@3#cube-raise",
            "rootHash": "blake3:root",
            "effectiveHash": "blake3:all",
            "parts": [
                {"dir": "", "files": list(files(self.root))},
                *(
                    {"dir": str(ref.relative_to(self.root)), "files": list(files(ref))}
                    for ref in refs
                ),
            ],
        } | index
        path = self.root / ".dreamlake/bundle-index.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(index))

    def test_every_file_that_a_score_depends_on_counts(self):
        room = self.ref() / "room.xml"
        answers = self.folder / "answers.txt"
        answers.write_text("0.9")
        linked = self.root.parent / f"{self.root.name}-linked"
        linked.mkdir()
        self.addCleanup(shutil.rmtree, linked)
        (linked / "arm.xml").write_text("<mujoco/>")
        (self.env.parent / "assets").symlink_to(linked)
        (linked / "back").symlink_to(self.env.parent)
        (self.env.parent / "same").symlink_to(linked)
        first = self.tested()
        self.differ(first, self.tested())
        self.assertNotIn("bundle", first)
        self.assertIn("vuer-lab", first["packages"])
        self.assertEqual(first["task_from"], "tasks/cube-raise")
        self.assertEqual(first["scoring_from"], "tasks/cube-raise")
        # Another task, notes, caches and a virtual environment say nothing about this one.
        (self.root / "tasks/cube-lift/instruction.md").write_text("Something else.")
        (self.root / "notes.md").write_text("Not used by any entry.")
        for name in (
            "__pycache__/env.cpython-312.pyc",
            "own/pyvenv.cfg",
            "own/lib/a.py",
        ):
            path = self.env.parent / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")
        self.differ(first, self.tested())
        (self.env.parent / "same").unlink()
        self.differ(first, self.tested(), "files")
        (self.env.parent / "same").symlink_to(linked)
        for file, keys in (
            (self.env, ["files"]),
            (room, ["files"]),
            (linked / "arm.xml", ["files"]),
            (answers, ["files", "task_files", "scoring_files"]),
        ):
            with self.subTest(file=file.name):
                before = file.read_text()
                file.write_text(before + "\n")
                self.differ(first, self.tested(), *keys)
                file.write_text(before)
                self.differ(first, self.tested())

    def test_an_entry_that_uses_the_whole_bundle(self):
        (self.root / "lib").mkdir()
        for uses in (["/"], ["*"], ["li**"], None):
            with self.subTest(uses=uses):
                self.bench["uses"] = [*(uses or []), "envs/bench/"]
                if uses is None:  # as DreamLake reads it, no list means everything
                    del self.bench["uses"]
                    backend = {
                        "kind": "backend",
                        "path": "envs/bench/env.py",
                        "uses": [],
                    }
                    self.entries["sim"] = backend
                    self.bench |= {"backends": {"sim": "#sim"}, "defaultBackend": "sim"}
                self.bundle.save()
                (self.root / "lib/world.py").write_text("SIZE = 1")
                first = self.tested()
                self.differ(first, self.tested())  # the runs in the bundle do not count
                (self.root / "lib/world.py").write_text("SIZE = 2")
                self.differ(first, self.tested(), "files")

    def test_all_parts_of_a_simulator(self):
        physics = self.root / "physics/simulation.json"
        physics.parent.mkdir()
        physics.write_text("{}")
        (self.env.parent / "slow.py").write_text(self.env.read_text())
        for name, file in {"fast": "env.py", "slow": "slow.py"}.items():
            self.entries[name] = {
                "kind": "backend",
                "path": f"envs/bench/{file}",
                "uses": ["envs/bench/"],
                "components": {"physics": "#physics"},
            }
        self.entries["physics"] = {"kind": "physics", "path": "physics/simulation.json"}
        self.entries["physics"]["uses"] = ["physics/simulation.json*"]
        self.bench |= {
            "backends": {"fast": "#fast", "slow": "#slow"},
            "defaultBackend": "fast",
        }
        self.bundle.save()
        first = self.tested()
        with patch.dict(os.environ, {"VUER_ENV_BACKEND": "slow"}):
            self.differ(first, self.tested(), "files")
        physics.write_text('{"friction": 0}')
        self.differ(first, self.tested(), "files")

    def test_which_env_file_runs(self):
        other = self.root / "envs/other"
        other.mkdir()
        (other / "env.py").write_text(self.env.read_text())
        found = []
        for uses in (["envs/bench/", "envs/other/"], ["envs/other/", "envs/bench/"]):
            self.bench["uses"] = uses
            self.bundle.save()
            found.append(self.tested())
        self.differ(*found, "files")

    def test_a_task_or_scoring_from_elsewhere(self):
        self.publish()
        own = self.tested()
        self.differ(own, self.tested(open_env(self.root, task="cube_raise")))
        other = self.root.parent / f"{self.root.name}-other"
        shutil.copytree(self.folder, other)
        self.addCleanup(shutil.rmtree, other)
        given = self.tested(self.open(scoring=other))
        self.differ(own, given, "scoring_from")  # the same rule, from another place
        self.assertEqual(given["scoring_from"], "elsewhere")
        (other / "limits.json").write_text("{}")
        text = self.cli("verify", self.root / f"runs/{self.number}", "--scoring", other)
        self.assertIn("A file beside verifier.py has changed since the run", text)
        (other / "instruction.md").write_text("Raise it twice.")
        task = load_task(other, scoring=self.folder)
        env = open_env(self.root, task="cube_raise", tasks={"cube_raise": task})
        self.addCleanup(env.close)
        self.differ(own, self.tested(env), "task_from", "task_files")

    def test_what_the_caller_gives(self):
        weights = self.root / "weights.txt"
        found = []
        for text, steps in (("1", None), ("2", None), ("2", 7)):
            weights.write_text(text)
            policy = PolicyProcess("nop", inputs={"model": weights})
            out = self.root / f"given/{len(found)}"
            run_evaluation(self.open(), policy, [0], out=out, max_steps=steps)
            trial = json.loads((out / "ledger/eval.json").read_text())["trials"][0]
            found.append(trial["context"]["tested"])
        self.differ(found[0], found[1], "inputs")
        self.differ(found[1], found[2], "max_steps")

    def test_the_published_version_and_what_differs_from_it(self):
        room = self.ref() / "room.xml"
        cache = self.env.parent / "__pycache__/env.cpython-312.pyc"
        cache.parent.mkdir(exist_ok=True)
        cache.write_text("as published")
        self.publish("envs/bench/__pycache__/env.cpython-312.pyc")
        cache.write_text("written by another Python")
        self.ref("lab/sofa@2")  # left by the pull of another entry
        found = self.tested()
        self.assertEqual(found["bundle"], "lab/tasks@3#cube-raise")
        self.assertEqual(found["bundle_hash"], "blake3:all")
        self.assertEqual(found["bundle_changed"], [])
        self.assertEqual(found["bundle_unchecked"], ["lab/sofa@2"])
        self.env.write_text(self.env.read_text() + "\n")
        room.write_text("<other/>")
        (self.folder / os.fsdecode(b"caf\xe9.txt")).write_text("")
        (self.folder / "figures/fail.png").unlink()
        shutil.copy(self.root / "bundles.json", self.root / "bundle.json")
        changed = [
            ".dreamlake/refs/lab/room@1/room.xml",
            "envs/bench/env.py",
            "tasks/cube-raise/caf\\xe9.txt",
            "tasks/cube-raise/figures/fail.png",
        ]
        self.assertEqual(self.tested()["bundle_changed"], changed)
        for number in range(30):
            (self.folder / f"extra-{number:02}.txt").write_text("")
        names = self.tested()["bundle_changed"]
        self.assertEqual((len(names), names[-1]), (21, "and 14 more"))

    def test_a_whole_bundle_without_the_ones_it_needs(self):
        self.publish()  # its index lists no other bundle
        room = self.ref() / "room.xml"
        first = self.tested()
        self.assertEqual(first["bundle_unchecked"], ["lab/room@1"])
        room.write_text("<other/>")
        self.differ(first, self.tested(), "files")

    def test_folders_that_link_each_other(self):
        for name in "abcdefghij":
            (self.env.parent / name).mkdir()
            (self.env.parent / name / "file").write_text(name)
            for other in "abcdefghij".replace(name, ""):
                (self.env.parent / name / other).symlink_to(self.env.parent / other)
        first, began = self.tested(), time.monotonic()
        self.differ(first, self.tested())
        self.assertLess(time.monotonic() - began, 5)
        (self.env.parent / "j/file").write_text("changed")
        self.differ(first, self.tested(), "files")

    def test_a_run_in_a_folder_that_the_task_uses(self):
        run_evaluation(self.open(), "nop", [0], out=self.env.parent)
        first = self.tested()
        self.env.write_text(self.env.read_text() + "\n")
        self.differ(first, self.tested(), "files")

    def test_a_verifier_that_is_an_object(self):
        class Always:
            def __init__(self, answer):
                self.answer = answer

            def validate(self, scene):
                pass

            reset = validate

            def check(self, scene):
                return self.answer

        folder = self.root / "tasks/cube-lift"
        provider, verifier = load_task(folder)
        pinned = self.root / "pinned.py"
        pinned.write_text(
            "from vuer_lab.tasks.scoring import Scoring as Base\n\n\n"
            "class Verifier:\n    validate = reset = check = Base.validate\n"
        )
        for judge, place in (
            (verifier, "tasks/cube-lift/tests/verifier.py"),
            (load_task(folder, verifier=pinned)[1], "pinned.py"),
            (Always(True), "given"),
        ):
            env = open_env(
                self.root, task="cube_lift", tasks={"cube_lift": (provider, judge)}
            )
            self.addCleanup(env.close)
            out = self.root / f"pair/{place}"
            run_evaluation(env, "nop", [0], out=out, max_steps=np.int64(4))
            trial = json.loads((out / "ledger/eval.json").read_text())["trials"][0]
            found = trial["context"]["tested"]
            self.assertEqual(found["scoring_from"], place)
            self.assertEqual("scoring_files" in found, place != "given")

    def test_a_manifest_that_was_added(self):
        manifest = self.root / "bundles.json"
        manifest.rename(self.root / "bundle.json")
        self.publish()
        self.assertEqual(self.tested()["bundle_changed"], [])
        shutil.copy(self.root / "bundle.json", manifest)
        self.assertEqual(self.tested()["bundle_changed"], ["bundles.json"])

    def test_an_index_that_does_not_tell(self):
        self.publish(lazy=True)
        (self.folder / "figures/fail.png").unlink()  # it may never have been fetched
        self.assertEqual(self.tested()["bundle_changed"], [])
        self.publish(entry="cube-lift")
        self.assertNotIn("bundle", self.tested())
        self.publish(ref=None, rootHash=None, effectiveHash=None)
        self.assertEqual(self.tested()["bundle_changed"], [])

    def test_without_blake3(self):
        self.publish()
        out = self.root / "run"
        with patch.dict(sys.modules, {"blake3": None}):
            self.assertIsNone(self.tested()["bundle_changed"])
            self.cli("evaluate", "oracle", "--episodes", 1, "--out", out)
            text = self.cli("verify", out)
        self.assertNotIn("changed", text)

    @unittest.skipIf(ROOT, "root can open every file")
    def test_what_nobody_can_open(self):
        for name in ("closed.txt", "closed"):
            path = self.env.parent / name
            path.mkdir() if name == "closed" else path.write_text("")
            path.chmod(0o000)
            self.addCleanup(path.chmod, 0o700)
        first = self.tested()
        self.differ(first, self.tested())

    def test_an_env_that_takes_no_note(self):
        class Slots:
            __slots__ = ()

        for own in (
            Slots(),
            type("Own", (), {"_checkout": property(lambda self: 1)})(),
        ):
            self.assertIs(_remember(own, self.root, None, None, self.env), own)


@STORED
class Starts(Tasks):
    """Where the starts of a run are from, and why that matters."""

    def setUp(self):
        super().setUp()
        # Each start has a goal of its own, which the policy does not see.
        path = self.root / "envs/bench/env.py"
        old = "self.q = np.full(1, 0.4 if (seed or 0) % 3 == 2 else 0.3)"
        new = (
            "rng = np.random.default_rng(seed)\n"
            "        self.q = rng.uniform(0, 0.3, 1)\n"
            "        self.goal = rng.uniform(0.4, 1)"
        )
        path.write_text(path.read_text().replace(old, new))
        score = self.folder / "score.py"
        line = '        ledger.metric("error_m", abs(height - scene.goal))\n'
        score.write_text(score.read_text() + line)
        rule = VERIFIER.replace(
            'ledger["height_m"] > LIMIT_M', 'ledger["error_m"] < 0.01'
        )
        (self.folder / "verifier.py").write_text(rule)

    def by_heart(self, seeds):
        """A policy that knows the goals of these seeds, as anybody with the env can."""
        host, table = self.open(), []
        for seed in seeds:
            host.reset(seed=seed)
            table.append((float(host.scene.q[0]), host.scene.goal))
        policy = self.root / "by_heart.py"
        policy.write_text(
            f"TABLE = {table}\n\n\nclass Policy:\n    goal = None\n\n"
            "    def __call__(self, now):\n        q = float(now['qpos'][0])\n"
            "        nearest = min(TABLE, key=lambda row: abs(row[0] - q))\n"
            "        self.goal = self.goal or nearest[1]\n        return [self.goal]\n"
        )
        return policy

    def passed(self, seeds, **options):
        results = run_evaluation(self.open(), self.policy, seeds, **options)
        return sum(result["verdict"] == "passed" for result in results)

    def test_a_policy_can_know_the_starts_of_practice_but_not_drawn_ones(self):
        self.policy = self.by_heart(range(20))
        self.assertEqual(self.passed(range(20), starts="practice"), 20)
        self.assertLess(self.passed(draw_seeds(20), starts="drawn"), 10)

    def test_drawn_seeds(self):
        seeds = draw_seeds(200)
        self.assertEqual(check_seeds("seeds", seeds), seeds)
        self.assertNotEqual(draw_seeds(200), seeds)

    def test_the_ledger_says_where_they_are_from(self):
        def stored(*words):
            out = self.root / f"runs/{len(list(self.root.glob('runs/*')))}"
            self.cli("evaluate", "nop", *words, "--out", out)
            trials = json.loads((out / "ledger/eval.json").read_text())["trials"]
            return {trial["context"]["starts"] for trial in trials}

        self.assertEqual(stored("--episodes", 2), {"practice"})
        self.assertEqual(stored("--seed", 7, "--episodes", 2), {"given"})
        self.assertEqual(stored("--seeds", "3,5"), {"given"})
        with self.assertRaisesRegex(ValueError, "starts is one of"):
            run_evaluation(self.open(), "nop", [0], starts="secret")


@unittest.skipUnless(ROOT, "needs root on Linux")
class Closed(Tasks):
    """What a policy could use to know the answer is closed, or nothing starts."""

    def setUp(self):
        super().setUp()
        self.root.chmod(0o755)
        self.policy = self.root / "mine.py"
        self.policy.write_text(LIFT)

    def refuses(self, *says, out=None, **options):
        env = self.open(**options)
        with self.assertRaises(ValueError) as caught:
            run_evaluation(env, self.policy, [0], out=out)
        for text in says:
            self.assertIn(str(text), str(caught.exception))
        return str(caught.exception)

    def runs(self, **options):
        run_evaluation(self.open(), self.policy, [0], **options)

    def test_the_folder_of_the_task(self):
        (self.root / "tasks").chmod(0o755)
        for path in self.folder.rglob("*"):
            path.chmod(0o755 if path.is_dir() else 0o600)
        # The policy may see what it is told, and nothing else.
        for name in ("instruction.md", "figures/start.png"):
            (self.folder / name).chmod(0o644)
        self.runs()
        for name in ("verifier.py", "score.py", "oracles/lift.py", "figures/fail.png"):
            with self.subTest(name=name):
                (self.folder / name).chmod(0o644)
                text = self.refuses(f"could read {self.folder / name}, which tells")
                self.assertTrue(text.endswith(f"chmod -R go= {self.root}"), text)
                with self.assertRaisesRegex(ValueError, "could read"):
                    evaluate_episodes(self.open(), self.policy, [0])
                self.assertIn("could read", self.cli("evaluate", self.policy, code=2))
                evaluate_episodes(self.open(), "oracle", [0])  # one of ours
                (self.folder / name).chmod(0o600)

    @STORED
    def test_nothing_is_made_when_it_refuses(self):
        (self.root / "tasks").chmod(0o755)
        self.refuses("could read", out=self.root / "runs/1")
        self.assertFalse((self.root / "runs").exists())

    def test_a_link_to_a_file_that_is_open_where_it_is(self):
        elsewhere = self.root / "rules"
        elsewhere.mkdir()
        rule = elsewhere / "verifier.py"
        (self.folder / "verifier.py").rename(rule)
        (self.folder / "verifier.py").symlink_to(rule)
        text = self.refuses(f"could read {rule}, ")
        self.assertTrue(text.endswith(f"chmod -R go= {self.root}"), text)
        rule.chmod(0o600)
        self.runs()
        # What is not of the bundle may belong to the system, so there is no command.
        (self.folder / "manual.txt").symlink_to("/etc/passwd")
        text = self.refuses(
            "could read /etc/passwd, ", "Put a copy in place of the link"
        )
        self.assertNotIn("chmod", text)

    def test_an_instruction_with_an_odd_link(self):
        with (self.folder / "instruction.md").open("a") as file:
            file.write("![Shared](../../../shared.png)\n")
        self.runs()

    def test_what_the_policy_owns_or_can_replace(self):
        (self.root / "tasks").chmod(0o755)
        for mode in (0o755, 0o000):
            self.folder.chmod(mode)
            os.chown(self.folder, 10001, 10001)
            self.refuses(f"user 10001, who owns {self.folder}, which tells")
        os.chown(self.folder, 0, 0)
        self.runs()
        for path in self.folder.rglob("*"):
            path.chmod(0o755 if path.is_dir() else 0o600)
        self.folder.chmod(0o755)
        rule = self.folder / "verifier.py"
        rule.chmod(0o622)
        self.refuses(
            f"could replace {rule}", f"write to {rule}. ", f"chmod go-w {rule}"
        )
        self.folder.chmod(0o000)
        (self.root / "tasks").chmod(0o777)
        self.refuses("could replace", f"chmod go-w {self.root / 'tasks'}")
        (self.root / "tasks").chmod(0o1777)  # as /tmp: only the owner may move a file
        self.runs()

    @STORED
    def test_where_the_run_is_stored(self):
        place = self.root / "place"
        place.mkdir()
        place.chmod(0o777)
        self.refuses("could replace", f"chmod go-w {place}", out=place / "new/1")
        (self.root / "link").symlink_to(place)
        self.refuses("could replace", out=self.root / "link/1")
        place.chmod(0o1777)
        self.runs(out=place / "in a folder like tmp")
        self.refuses(f"could replace {place}/ledger", f"go-w {place}", out=place)
        place.chmod(0o755)
        self.runs(out=self.root / "link/1")
        os.chown(place, 10001, 10001)
        self.refuses(f"who owns {place}, where this run is stored", out=place / "2")

    def test_scoring_from_elsewhere(self):
        other = self.root / "other folder"
        other.mkdir()
        for name in ("score.py", "verifier.py"):
            (other / name).write_text((self.folder / name).read_text())
        (other / "verifier.py").chmod(0o600)
        self.refuses(f"could read {other / 'score.py'}", scoring=other)
        other.chmod(0o700)
        run_evaluation(self.open(scoring=other), self.policy, [0])

        pinned = self.root / "pinned.py"
        pinned.write_text(VERIFIER_THAT_WATCHES % ">")
        folder = self.root / "tasks/cube-lift"
        task = load_task(folder, verifier=pinned)
        for mode in (0o644, 0o600):
            pinned.chmod(mode)
            env = open_env(self.root, task="cube_lift", tasks={"cube_lift": task})
            self.addCleanup(env.close)
            opens = self.assertRaisesRegex(
                ValueError, f"could read {pinned}.* go= {pinned}$"
            )
            with opens if mode == 0o644 else contextlib.nullcontext():
                evaluate_episodes(env, self.policy, [0])

    def test_the_repository_that_the_task_is_in(self):
        git = self.root / ".git"
        (git / "objects/ab").mkdir(parents=True)
        text = self.refuses(f"could read {git}/objects")
        self.assertTrue(text.endswith(f"chmod -R go= {git}"), text)
        git.chmod(0o700)
        self.runs()
        # A worktree has a file there, which names a folder of the real repository.
        real = self.root / "real/.git"
        (real / "worktrees/one").mkdir(parents=True)
        (real / "worktrees/one/commondir").write_text("../..\n")
        (real / "objects").mkdir()
        git.rename(self.root / "old")
        git.write_text(f"gitdir: {real}/worktrees/one\n")
        self.refuses(f"could read {real}/objects", f"chmod -R go= {real}")
        git.write_text("gitdir: tasks/../real/.git\n")  # as in a submodule
        self.refuses(f"could read {real}/objects", f"chmod -R go= {real}")
        real.chmod(0o700)
        self.runs()

    def test_the_advice_leaves_python_open(self):
        (self.root / "tasks").chmod(0o755)
        with patch("vuer_lab.closed.sys.prefix", str(self.root / ".venv")):
            text = self.refuses("could read")
        self.assertTrue(text.endswith(f"chmod -R go= {self.folder}"), text)

    @STORED
    def test_earlier_runs(self):
        for name in ("1", "2", "a b"):
            self.runs(out=self.root / "runs" / name)
        for name in ("1", "a b"):
            for path in (run := self.root / "runs" / name).rglob("*"):
                path.chmod(0o755 if path.is_dir() else 0o644)
            run.chmod(0o755)
        text = self.refuses("an earlier run", out=self.root / "runs/3")
        runs = self.root / "runs"
        self.assertTrue(text.endswith(f"go= {runs}/1 '{runs}/a b'"), text)

    @STORED
    def test_only_what_a_run_wrote_is_an_earlier_run(self):
        project, runs = self.root / "project", self.root / "runs"
        (project / "src").mkdir(parents=True)
        (project / "src/readme.md").write_text("Everybody may read this.")
        self.runs(out=project)
        self.runs(out=runs / "1")
        # What a policy left there: a link in our run, and a folder like a run.
        (runs / "1/ledger/etc").symlink_to("/etc")
        (runs / "1/ledger").chmod(0o755)
        (runs / "1").chmod(0o755)
        (runs / "left/ledger").mkdir(parents=True)
        (runs / "left/ledger/eval.json").write_text("{}")
        for path in (runs / "left", *(runs / "left").rglob("*")):
            os.chown(path, 10001, 10001)
        self.runs(out=runs / "2")
        self.runs(out=self.root / "3")
        (runs / "1/ledger/eval.json").chmod(0o644)
        text = self.refuses("an earlier run", out=runs / "4")
        self.assertTrue(text.endswith(f"go= {runs}/1"), text)

    @STORED
    def test_handing_over_does_not_follow_a_link(self):
        victim, out = self.root / "victim", self.root / "yours/1"
        victim.write_text("")
        out.parent.mkdir()
        os.chown(out.parent, 1234, 1235)
        env = self.open()

        def leaves_a_link(result):
            (out / "ledger/link").symlink_to(victim)

        run_evaluation(env, self.policy, [0], out=out, say=leaves_a_link)
        self.assertEqual(victim.stat().st_uid, 0)
        self.assertEqual((out / "ledger/link").lstat().st_uid, 1234)

    @STORED
    def test_results_belong_to_whoever_owns_the_place(self):
        place = self.root / "yours"  # as a folder of yours that a container mounts
        place.mkdir()
        os.chown(place, 1234, 1235)
        for name in ("a", "b/c"):
            self.runs(out=place / name)
        for path in place.rglob("*"):
            seen = path.stat()
            self.assertEqual((seen.st_uid, seen.st_gid), (1234, 1235), path)
        self.assertEqual(stat.S_IMODE((place / "a").stat().st_mode), 0o700)

    @STORED
    def test_only_what_the_run_wrote_changes_its_owner(self):
        place = self.root / "work"
        (place / "db").mkdir(parents=True)
        for path, user in ((place, 1234), (place / "db", 999)):
            os.chown(path, user, user)
        (place / "tool").write_text("")
        (place / "tool").chmod(0o4755)
        self.runs(out=place / "new/../../work")
        owners = {path.name: path.stat().st_uid for path in place.iterdir()}
        self.assertEqual((owners.pop("db"), owners.pop("tool")), (999, 0))
        self.assertEqual(set(owners.values()), {1234})
        self.assertEqual(stat.S_IMODE((place / "tool").stat().st_mode), 0o4755)
        self.assertEqual(stat.S_IMODE(place.stat().st_mode), 0o755)
        self.assertEqual(self.root.stat().st_uid, 0)

    @STORED
    def test_a_place_that_does_not_allow_another_owner(self):
        out, chown = self.root / "run", os.chown

        def fails(path, *owner, **options):
            if path.is_relative_to(out):
                raise PermissionError("not here")
            chown(path, *owner, **options)

        with (
            patch("vuer_lab.runs.os.chown", fails),
            self.assertWarnsRegex(UserWarning, "stay with root: not here"),
        ):
            warnings.simplefilter("always")
            self.runs(out=out)
        self.assertEqual((out / "reward.txt").read_text(), "1.0\n")


class Handout(Tasks):
    def test_it_holds_the_task_and_not_the_rule(self):
        self.bundle.entries["bench"] |= {
            "uses": ["envs/bench/", "tasks/cube-raise/figures/", "shared.py*"],
            "deps": {"lab/room@1#room": {}},
        }
        self.bundle.entries["cube-raise"]["deps"]["lab/answers@1#a"] = {}
        self.bundle.save()
        (self.root / "shared.py").write_text("")
        for name, deps in (
            ("room@1", {"lab/arm@2": {}}),
            ("arm@2", {}),
            ("answers@1", {}),
        ):
            ref = self.root / ".dreamlake/refs/lab" / name
            ref.mkdir(parents=True)
            entries = {"entries": {"x": {"kind": "scene", "deps": deps}}}
            (ref / "bundle.json").write_text(json.dumps(entries))
        out = self.root / "handout"
        self.assertIn("has 8 files", self.cli("handout", out))
        files = {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()}
        self.assertEqual(
            files,
            {
                "README.md",
                "bundles.json",
                "shared.py",
                "envs/bench/env.py",
                "tasks/cube-raise/instruction.md",
                "tasks/cube-raise/figures/start.png",
                ".dreamlake/refs/lab/room@1/bundle.json",
                ".dreamlake/refs/lab/arm@2/bundle.json",
            },
        )
        text = "".join((out / f).read_text() for f in files if not f.endswith("png"))
        self.assertNotIn("LIMIT_M", text)
        self.assertNotIn("oracles", text)

    def test_the_agent_can_practise_with_its_own_scoring(self):
        out, own = self.root / "handout", self.root / "own"
        self.cli("handout", out)
        own.mkdir()
        (own / "score.py").write_text(SCORE)
        (own / "verifier.py").write_text(VERIFIER.replace("0.35", "9"))
        policy = own / "policy.py"
        policy.write_text(LIFT)
        with patch.object(self, "root", out):
            self.assertIn("as scoring", self.cli("evaluate", policy, code=2))
            text = self.cli("evaluate", policy, "--scoring", own, "--episodes", 3)
            self.assertIn("3 of 3 fair starts passed", text)
            text = self.cli("evaluate", "oracle", "--scoring", own, code=2)
            self.assertIn("This task has no solution", text)

    def test_it_gives_every_file_that_the_instruction_links(self):
        for name in (
            "notes/part one.md",
            "data.csv",
            "page.html",
            "score.csv",
            "left.txt",
        ):
            (self.folder / name).parent.mkdir(exist_ok=True)
            (self.folder / name).write_text("x")
        (self.folder / "instruction.md").write_text(
            "[a](<notes/part one.md>) [b](notes/part%20one.md#top) [c][d] [e](#here)\n"
            '[f](score.csv "title") <img alt="" src="figures/start.png"> `x[0](y)`\n'
            "```\nz[1](w)\n```\n[d]: data.csv\n[g](https://example.com/verifier.md)\n"
        )
        out = self.root / "handout"
        self.cli("handout", out)
        told = out / "tasks/cube-raise"
        files = {str(p.relative_to(told)) for p in told.rglob("*") if p.is_file()}
        linked = {"notes/part one.md", "data.csv", "score.csv", "figures/start.png"}
        self.assertEqual(files, linked | {"instruction.md"})
        (self.folder / "instruction.md").write_text("[a](missing.txt)")
        text = self.cli("handout", self.root / "other", code=2)
        self.assertIn("links missing.txt, which is not a file", text)

    def test_the_agent_and_the_policy_get_the_limits_filled_in(self):
        (self.folder / "instruction.md").write_text("Raise it by {{height}}.\n")
        code = self.folder / "verifier.py"
        code.write_text(code.read_text() + '\nVARIABLES = {"height": "5 cm"}\n')
        env = self.open()
        env.reset(seed=0)
        self.assertEqual(env.commands["instruction"], "Raise it by 5 cm.")
        self.assertEqual(instruction(env), "Raise it by 5 cm.")
        self.cli("handout", self.root / "handout")
        told = self.root / "handout/tasks/cube-raise/instruction.md"
        self.assertEqual(told.read_text(), "Raise it by 5 cm.\n")
        code.write_text(code.read_text().replace('height"', 'other"'))
        with self.assertRaisesRegex(ValueError, "No value for height"):
            self.open()

    def test_names_that_are_never_for_the_agent(self):
        names = (
            "verifier.py",
            "verifiers.py",
            "Verifier_limits.yaml",
            "ANSWERS.yaml",
            "answers/1.txt",
            "answer.txt",
            "score.py",
            "Oracles/lift.py",
        )
        out, instruction = self.root / "handout", self.folder / "instruction.md"
        text = instruction.read_text()
        for name in names:
            with self.subTest(name):
                file = self.folder / "deep" / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text("x")
                instruction.write_text(f"{text}[more](deep/{name})\n")
                message = self.cli("handout", out, code=2)
                self.assertIn(f"links deep/{name}, which the agent must not", message)
                instruction.write_text(text)
                file = self.root / "envs/bench" / name
                file.parent.mkdir(exist_ok=True)
                file.write_text("x")
                message = self.cli("handout", out, code=2)
                self.assertIn(f"must not see: ['envs/bench/{name}']", message)
                file.unlink()
                self.assertFalse(out.exists())
        # A file under another name is still the same file.
        (self.folder / "hint.md").symlink_to(self.folder / "verifier.md")
        instruction.write_text(f"{text}[more](hint.md)\n")
        self.assertIn("must not see", self.cli("handout", out, code=2))

    def test_a_task_may_be_called_answer(self):
        self.folder.rename(self.root / "tasks/answer-phone")
        self.bundle.entries["cube-raise"]["uses"] = ["tasks/answer-phone/"]
        self.bundle.save()
        self.cli("handout", self.root / "handout")
        self.assertTrue(
            (self.root / "handout/tasks/answer-phone/instruction.md").is_file()
        )

    def test_it_refuses_what_would_give_the_rule_away(self):
        out = self.root / "handout"
        instruction = self.folder / "instruction.md"
        text = instruction.read_text()
        for link in ("verifier.md", "../cube-lift/instruction.md"):
            instruction.write_text(f"{text}[more]({link})\n")
            self.assertRegex(self.cli("handout", out, code=2), "must not see|outside")
            self.assertFalse(out.exists())
        instruction.write_text(f"{text}[web](https://example.com/a)\n")
        (self.root / "envs/bench/verifier.py").write_text("")
        self.assertIn("must not see", self.cli("handout", out, code=2))
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
