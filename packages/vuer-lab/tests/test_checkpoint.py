"""The policy.pt of ``vuer-lab train`` as a policy, and every other file with that name."""

import io
import os
import pickle
import tempfile
import unittest
import zipfile
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_ledger import LIFT, ROOT, STORED, Tasks
from vuer_env.spaces import Box, Dict, Discrete

from vuer_lab import Policy, checkpoint, compute, unroll
from vuer_lab.agents import policy_for
from vuer_lab.episodes import evaluate_episodes
from vuer_lab.policy import observation_groups, policy_observation, space_signature
from vuer_lab.runs import run_evaluation

TORCH = unittest.skipUnless(find_spec("torch"), "install vuer-lab[train]")


def pack(file, data, **more):
    """A file as ``torch.save`` makes it, without PyTorch."""
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("policy/data.pkl", data)
        for name, text in more.items():
            archive.writestr(f"policy/{name}.pkl", text)
    return file


def describe(file, env, **changed):
    """A ``policy.pt`` for ``env`` that has no numbers in it."""
    about = {
        "format": 2,
        "policy": {},
        "observation_space": space_signature(env.observation_space),
        "action_space": space_signature(env.action_space),
        "hidden_dims": [4],
        "normalize_observations": False,
    }
    return pack(file, pickle.dumps(about | changed, protocol=2))


def save(file, env, action=None, *, normalize=True, seed=0):
    """A real ``policy.pt`` for ``env``. With an ``action`` it always answers that one."""
    import torch

    from vuer_lab.networks import ActorCritic
    from vuer_lab.training import save_policy

    cfg = SimpleNamespace(
        hidden_dims=[8, 4], normalize_observations=normalize, init_noise_std=1.0
    )
    torch.manual_seed(seed)
    network = ActorCritic(env.observation_space, env.action_space, cfg)
    actor, critic = (
        torch.rand(6, layers[0].in_features)
        for layers in (network.actor, network.critic)
    )
    network.observations(actor, critic, update=True)
    if action is not None:
        with torch.no_grad():
            network.actor[-1].weight.zero_()
            network.actor[-1].bias.fill_(action)
    save_policy(file, network, cfg, env.action_space, env.observation_space, 1)
    return file


def _all(folder):
    return {at.name: at.read_bytes() for at in folder.iterdir()}


class Spaces:
    """Just enough of an environment to choose actions in."""

    def __init__(self, observation_space, action_space):
        self.observation_space, self.action_space = observation_space, action_space


@TORCH
class Trained(Tasks):
    def setUp(self):
        super().setUp()
        self.env = self.open()
        self.policy = save(self.root / "policy.pt", self.env, 0.875)

    @STORED
    def test_it_is_scored_like_a_policy_file(self):
        written, results = self.root / "lift.py", []
        written.write_text(LIFT.replace("0.9", "0.875"))
        for file in (written, self.policy):
            out = self.root / f"run-{file.suffix[1:]}"
            results.append(run_evaluation(self.env, file, [0, 1, 2], out=out))
        self.assertEqual(*results)
        self.assertEqual([r["verdict"] for r in results[1]][:2], ["passed"] * 2)
        text = self.cli("evaluate", self.policy, "--episodes", 2)
        self.assertIn("2 of 2 fair starts passed", text)
        text = self.cli("evaluate", save(self.policy, self.env, 0.3), "--episodes", 2)
        self.assertIn("0 of 2 fair starts passed", text)

    def test_python_takes_it_too(self):
        report = evaluate_episodes(self.env, self.policy, [0, 1])
        self.assertEqual([r["success"] for r in report["results"]], [True, True])
        policy = Policy.load(str(self.policy))
        self.assertEqual(policy.file, self.policy.resolve())
        env = SimpleNamespace(open=lambda: self.env, reset={})
        self.assertEqual(unroll(env, policy, {"seed": 0})["verdict"], "passed")

    @unittest.skipUnless(find_spec("dreamlake"), "install vuer-lab[hosted]")
    def test_it_goes_to_another_machine(self):
        kept = []
        with patch.object(compute, "_keep", lambda lake, at: kept.append(_all(at))):
            _, about = compute._send_policy(None, Policy.load(self.policy))
        self.assertEqual(kept, [{"policy.pt": self.policy.read_bytes()}])
        with compute._unpacked(None, {}, None, about) as (_, policy):
            self.assertEqual(policy.file.name, "policy.pt")

    @STORED
    def test_a_policy_of_another_task_has_no_score(self):
        seen = space_signature(self.env.observation_space)
        dict(dict(seen["items"])["actor"]["items"])["qpos"]["shape"][0] = 2
        describe(self.policy, self.env, observation_space=seen)
        why = r"policy.pt does not fit this task: observation.actor.qpos has the shape \[2\] in the model and \[1\] in the task"
        with self.assertRaisesRegex(ValueError, why):
            run_evaluation(self.env, self.policy, [0], out=self.root / "run")
        self.assertFalse((self.root / "run").exists())
        with self.assertRaisesRegex(ValueError, why):
            evaluate_episodes(self.env, self.policy, [0])
        self.assertIn("does not fit", self.cli("evaluate", self.policy, code=2))

    def test_it_takes_no_inputs(self):
        text = self.cli("evaluate", self.policy, "--input", f"a={self.policy}", code=2)
        self.assertIn("policy.pt takes no inputs", text)

    def test_it_runs_in_a_process_of_its_own(self):
        if not ROOT:
            self.skipTest("only root can give the policy another user")
        before, self.env.seen = os.environ.copy(), None
        self.env.reset(seed=0)
        with policy_for(self.env, self.policy) as policy:
            status = Path(f"/proc/{policy._process.pid}/status").read_text()
        self.assertIn(f"Uid:\t{policy.user}\t", status)
        self.assertEqual(before, os.environ)


@TORCH
class Actions(unittest.TestCase):
    """What the network answers is what it answered in training, for every kind of space."""

    def compare(self, env, seen, *, normalize=True):
        import torch

        from vuer_lab.policy import action_to_env
        from vuer_lab.training import load_policy

        with tempfile.TemporaryDirectory() as folder:
            file = save(Path(folder, "policy.pt"), env, normalize=normalize)
            network = load_policy(env, file, "a/target")
            with policy_for(env, file) as policy:
                for value in seen:
                    actor, critic = map(
                        torch.from_numpy,
                        observation_groups(env.observation_space, value),
                    )
                    with torch.inference_mode():
                        actor, _ = network.observations(actor, critic)
                        action = network.distribution(actor).mode.numpy()
                    action = action_to_env(env.action_space, action)
                    told = policy(policy_observation(env.observation_space, value))
                    np.testing.assert_equal(told, action)

    def test_groups_names_and_limits(self):
        joints = Box([-0.1, -0.2], [0.1, 0.2], (2,), np.float64)
        seen = Dict(
            {
                "actor": Dict({"q": Box(-9, 9, (2, 2)), "t": Box(-np.inf, np.inf, ())}),
                "critic": Box(-9, 9, (3,)),
            }
        )
        env = Spaces(seen, Dict({"left": joints, "right": Box(-1, 1, (1,))}))
        rng = np.random.default_rng(0)
        values = [
            {
                "actor": {"q": rng.normal(size=(2, 2)), "t": rng.normal(size=())},
                "critic": rng.normal(size=3),
            }
            for _ in range(5)
        ]
        for normalize in (True, False):
            with self.subTest(normalize=normalize):
                self.compare(env, values, normalize=normalize)

    def test_choices_and_parts_that_may_be_missing(self):
        parts = {"state": Discrete(4, start=1), "force": Box(-9, 9, (2,))}
        env = Spaces(Dict(parts, required=False), Discrete(3, start=5))
        values = [{"state": 1}, {"state": 4, "force": np.ones(2)}]
        self.compare(env, values)

    def test_a_space_of_a_robot_package(self):
        class Gripper(Box):
            kind = "gripper-of-this-test"

        env = Spaces(Gripper(-1, 1, (2,)), Gripper(-1, 1, (1,)))
        self.compare(env, [np.zeros(2), np.ones(2)])


class OtherFiles(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name, "policy.pt")
        self.env = Spaces(Box(-1, 1, (2,)), Box(-1, 1, (1,)))

    def refused(self, why):
        with self.assertRaisesRegex(ValueError, why) as caught:
            checkpoint.refuse_other_spaces(self.env, self.file)
        return str(caught.exception)

    def test_each_is_named(self):
        write = "Write a policy.py .* --input checkpoint=policy.pt"
        pack(self.file, pickle.dumps(None), constants="")
        self.refused(f"is a TorchScript file, such as Isaac Lab exports.*{write}")
        pack(self.file, pickle.dumps({"model_state_dict": {}, "iter": 5}, protocol=2))
        self.refused(f"not a policy.pt of vuer-lab train.*{write}")
        describe(self.file, self.env, format=3)
        self.refused("has a format that this vuer-lab does not know")
        with zipfile.ZipFile(self.file, "w") as archive:
            archive.writestr("readme.txt", "hello")
        self.refused("is not a PyTorch file")
        self.file.write_text("weights")
        self.refused("is damaged, or not a PyTorch file")
        describe(self.file, self.env)
        data = self.file.read_bytes()
        self.file.write_bytes(data[: len(data) // 2])
        self.refused("is damaged")
        at = data.index(b"hidden_dims")
        self.file.write_bytes(data[:at] + b"HIDDEN" + data[at + 6 :])
        self.refused("is damaged, at policy/data.pkl")
        self.file.unlink()
        with self.assertRaises(FileNotFoundError):
            checkpoint.read(self.file)

    def test_nothing_in_a_file_is_run(self):
        mark = self.file.with_name("mark")

        class Code:
            def __reduce__(self):
                return os.system, (f"touch {mark}",)

        for data in ({"format": 2, "policy": Code()}, Code()):
            pack(self.file, pickle.dumps(data, protocol=2))
            self.assertIn("it holds", self.refused("not a policy.pt"))
        self.assertFalse(mark.exists())

    def test_a_description_has_an_end(self):
        pack(self.file, pickle.dumps(b"0" * (checkpoint.MOST + 1)))
        self.refused("its description is too large")
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("policy/data.pkl", b"(" * (checkpoint.MOST + 9))
        self.assertLess(len(out.getvalue()), 100_000)
        self.file.write_bytes(out.getvalue())
        self.refused("its description is too large")

    def test_every_difference_is_named(self):
        part = Box(-1, 1, (2,))
        self.env.observation_space = Dict({"q": part, "v": part})
        for space, why in (
            (Dict({"q": part}), "only the task has observation.v"),
            (
                Dict({"q": part, "v": part, "x": part}),
                "only the model has observation.x",
            ),
            (
                Dict({"v": part, "q": part}),
                "observation has its parts in another order",
            ),
            (part, "observation has the kind box in the model and dict in the task"),
            (Dict({n: part for n in "abcde"}), "only the model has .*, and 4 more$"),
        ):
            with self.subTest(why):
                describe(self.file, self.env, observation_space=space_signature(space))
                self.refused(why)
        describe(self.file, self.env, action_space=space_signature(Box(-1, 2, (1,))))
        self.refused("action has the high .* in the model and .* in the task")

    def test_other_policies_are_not_its_business(self):
        for policy in ("nop", "oracle:lift", Path("policy.py")):
            self.assertIsNone(checkpoint.refuse_other_spaces(None, policy))

    @TORCH
    def test_files_of_pytorch_itself(self):
        import torch

        layer = torch.nn.Linear(2, 1)
        torch.save({"model_state_dict": layer.state_dict(), "iter": 5}, self.file)
        self.refused("does not say what the policy sees and does")
        torch.save(layer, self.file)
        self.refused("it holds torch.nn.modules.linear.Linear")
        save(self.file, self.env)
        about = checkpoint.read(self.file)
        self.assertEqual(about["hidden_dims"], [8, 4])
        self.assertIsNone(checkpoint.refuse_other_spaces(self.env, self.file))


if __name__ == "__main__":
    unittest.main()
