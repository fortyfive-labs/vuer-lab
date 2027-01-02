"""Everything but training works without PyTorch, which only vuer-lab[train] installs."""

import json
import pickle
import pkgutil
import subprocess
import sys
import unittest
from importlib.util import find_spec

from test_ledger import LIFT, STORED, Tasks

import vuer_lab

TRAINS = {"_torch", "algorithms", "algorithms.ppo", "checkpoint_policy", "networks"}
TRAINS |= {"resume", "rl", "rollout", "training"}
NO_TORCH = """
import sys


class NoTorch:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in ("torch", "tensordict"):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)


sys.meta_path.insert(0, NoTorch())
"""
IMPORTS = """
import importlib

for name in sys.argv[1:]:
    try:
        importlib.import_module("vuer_lab." + name)
    except ModuleNotFoundError as error:
        print(name)
        assert "vuer-lab[train]" in str(error), error
"""
MAIN = "from vuer_lab.cli import main; main()"


def python(code, *args):
    return subprocess.run(
        [sys.executable, "-W", "ignore", "-c", NO_TORCH + code, *map(str, args)],
        capture_output=True,
        text=True,
    )


class WithoutTorch(Tasks):
    def lab(self, *args, code=0):
        words = ("--bundle", self.root, "--task", "cube-raise", *args)
        done = python(MAIN, *words)
        self.assertEqual(done.returncode, code, done.stderr)
        return done.stdout + done.stderr

    def test_only_these_modules_need_it(self):
        names = pkgutil.walk_packages(vuer_lab.__path__)
        names = {module.name for module in names} | {"algorithms.ppo", "tasks.folders"}
        done = python(IMPORTS, *sorted(names))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(set(done.stdout.split()), TRAINS)

    @STORED
    def test_a_policy_is_evaluated_and_judged_again(self):
        policy, out = self.root / "lift.py", self.root / "run"
        policy.write_text(LIFT)
        text = self.lab("evaluate", policy, "--episodes", 2, "--out", out)
        self.assertIn("2 of 2 fair starts passed", text)
        self.assertIn("0 verdicts differ", self.lab("verify", out))
        self.assertIn("passed", self.lab("check"))
        report = json.loads(self.lab("play", policy, "--episodes", 1).splitlines()[-1])
        self.assertEqual(report["summary"]["success_rate"], 1)
        self.lab("handout", self.root / "handout")

    def test_training_says_what_to_install(self):
        config = self.root / "run.json"
        config.write_text('{"target": "lab/none-v0", "seed": 1}')
        for words in (("train", config), ("play", self.root / "policy.pt")):
            with self.subTest(command=words[0]):
                done = python(MAIN, *words, *(("--target", "x") * (words[0] == "play")))
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertIn("pip install 'vuer-lab[train]'", done.stderr)
                self.assertNotIn("Traceback", done.stderr)

    def test_a_trained_policy_says_what_to_install(self):
        from test_checkpoint import describe

        describe(self.root / "policy.pt", self.open())
        text = self.lab("evaluate", self.root / "policy.pt", code=2)
        self.assertIn("pip install 'vuer-lab[train]'", text)
        self.assertNotIn("Traceback", text)

    @unittest.skipUnless(find_spec("torch"), "install vuer-lab[train]")
    def test_what_moved_is_still_found(self):
        from vuer_lab import episodes, networks, policy, training

        self.assertIs(policy.ActorCritic, networks.ActorCritic)
        for name in ("load_policy", "open_env", "torch"):
            self.assertIs(getattr(episodes, name), getattr(training, name))
        saved = pickle.dumps(networks.RunningMoments(2))
        self.assertIn(b"vuer_lab.policy", saved)  # as in 0.2.5
        self.assertIsInstance(pickle.loads(saved), policy.RunningMoments)
        with self.assertRaisesRegex(AttributeError, "no attribute 'Actor'"):
            policy.Actor
