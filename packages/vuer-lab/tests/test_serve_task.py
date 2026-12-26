"""Serve a task written as text: a client can act in it, and learns nothing of its scorer."""

import os
import socket
import struct
import subprocess
import sys
import time
import unittest

from test_ledger import Tasks
from vuer_env import make
from vuer_env.protocol import ARRAYS, VERSION, decode, encode
from websockets.sync.client import connect

from vuer_lab.bundles import register_bundle
from vuer_lab.training import open_env

TOKEN = "made-up-token"
CRITIC = """
    robot = joint_positions(scene.joint_space)
    robot.observations["critic"] = {
        "private_height": ObservationTermCfg(
            lambda env: scene.q * 2, JointSpace(["lift"], [0.0], [2.0])
        )
    }
    return scene, robot
"""


class Serve(Tasks):
    def setUp(self):
        super().setUp()
        os.environ["VUER_ENV_TOKEN"] = TOKEN
        for name in ("VUER_ENV_URI", "DL_ENV_URI", "DL_ENV_TOKEN"):
            os.environ.pop(name, None)
        # The host also has observations that are not for a policy.
        path = self.root / "envs/bench/env.py"
        text = path.read_text().replace(
            "    return scene, joint_positions(scene.joint_space)\n", CRITIC
        )
        path.write_text("from vuer_lab.envs import ObservationTermCfg\n" + text)

    def serve(self, *words, ready):
        command = "from vuer_lab.cli import main; main()"
        words = ["--bundle", self.root, "--task", "cube-raise", "serve", *words]
        server = subprocess.Popen(
            [sys.executable, "-c", command, *map(str, words)],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        )  # fmt: skip
        self.addCleanup(server.stderr.close)
        self.addCleanup(server.wait)
        self.addCleanup(server.kill)
        deadline = time.monotonic() + 60
        while not ready():
            self.assertIsNone(server.poll(), "the server ended")
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.05)

    def serve_websocket(self, *words):
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = free.getsockname()[1]

        def ready():
            with socket.socket() as probe:
                return probe.connect_ex(("127.0.0.1", port)) == 0

        self.serve("--port", port, *words, ready=ready)
        return f"ws://127.0.0.1:{port}"

    def act(self, env):
        """Hold the cube up until the episode is over, which passes the task."""
        with env:
            self.assertEqual(set(env.observation_space.spaces), {"actor"})
            observation, info = env.reset(seed=0)
            self.assertEqual((set(observation), info), ({"actor"}, {}))
            for step in range(1, 6):
                observation, reward, terminated, truncated, info = env.step([0.9])
                self.assertEqual(float(observation["actor"]["qpos"][0]), 0.9)
                self.assertEqual((float(reward), terminated), (0.0, False))
                self.assertEqual(truncated, step == 5)
                self.assertEqual(info, {"ticks": 1, "physics_ticks": 1})

    def test_a_client_acts_over_websocket(self):
        self.act(make(self.serve_websocket(), token=TOKEN))

    @unittest.skipUnless(sys.platform == "linux", "shared memory needs Linux")
    def test_a_client_acts_over_shared_memory(self):
        path = self.root / "sim.sock"
        self.serve("--socket", path, ready=path.exists)
        self.act(make(f"shm://{path}", token=TOKEN))

    def test_no_message_holds_anything_of_the_scorer(self):
        address, said = self.serve_websocket(), []
        with connect(address) as link:

            def ask(number, op, **args):
                frame = {"v": VERSION, "id": number, "op": op, "args": args}
                link.send(encode(frame))
                said.append(link.recv(timeout=60))
                answer = decode(said[-1], arrays=True)
                self.assertTrue(answer["ok"], answer)
                return answer["result"]

            ask(0, "auth", token=TOKEN)
            about = ask(1, "describe", arrays=ARRAYS)
            self.assertEqual(set(about), {"spec", "action_space", "observation_space"})
            self.assertEqual(set(ask(2, "reset", seed=0)), {"observation", "info"})
            for step in range(5):
                result = ask(3 + step, "step", action=[0.9])
            self.assertTrue(result["truncated"])
            # A step after the end gets a sentence without any detail.
            link.send(
                encode({"v": VERSION, "id": 9, "op": "step", "args": {"action": [7]}})
            )
            answer = decode(link.recv(timeout=60))
            self.assertEqual(answer["error"], "Simulation operation failed")
        everything = b"".join(said).lower()
        self.assertIn(b"qpos", everything)
        words = "height rise reward_terms success passed failed verdict not_held held_s"
        words += f" limit_m verif score ledger critic cube bench {self.root}"
        for word in words.split():
            self.assertNotIn(word.lower().encode(), everything)
        self.assertNotIn(struct.pack(">d", 0.5), b"".join(said))  # LIMIT_M

    def test_env_names_another_environment(self):
        (self.root / "envs/other").mkdir()
        text = (self.root / "envs/bench/env.py").read_text()
        (self.root / "envs/other/env.py").write_text(
            text.replace("episode_steps=5", "episode_steps=1")
        )
        self.bundle.entries["other"] = {"kind": "env", "uses": ["envs/other/"]}
        self.bundle.save()
        with make(self.serve_websocket("--env", "other"), token=TOKEN) as env:
            env.reset(seed=0)
            self.assertTrue(env.step([0.9])[3])

    def test_the_command_says_what_is_wrong(self):
        self.assertIn(
            "Select a env entry from: bench",
            self.cli("serve", "--env", "nowhere", code=2),
        )
        (self.folder / "verifier.py").unlink()
        self.assertIn("has no verifier.py", self.cli("serve", code=2))

    def test_the_host_keeps_the_verdict_and_the_reward(self):
        # The same task, opened in this process: training and evaluation need both.
        target, _ = register_bundle(self.root, "cube_raise")
        self.assertEqual(target, "cube-raise")
        with open_env(target) as env:
            env.reset(seed=0)
            for _ in range(5):
                _, reward, *_, info = env.step([0.9])
            self.assertAlmostEqual(reward, 1.8)
            self.assertIn("reward", info["reward_terms"])
            self.assertTrue(env.last_verified)

    def test_a_task_with_a_backend_is_registered_as_before(self):
        (self.root / "old.py").write_text("def register(): return 'old/task-v0'\n")
        self.bundle.entries["old"] = {"kind": "backend", "path": "old.py"}
        self.bundle.entries["cube-raise"] |= {
            "backends": {"old": "#old"}, "defaultBackend": "old",
        }  # fmt: skip
        self.bundle.save()
        for name in ("VUER_ENV_BACKEND", "DL_ENV_BACKEND"):
            os.environ.pop(name, None)
        found = register_bundle(self.root, "cube-raise", for_clients=True)
        self.assertEqual(found, ("old/task-v0", ""))
        with self.assertRaisesRegex(ValueError, "--env needs a task written as text"):
            register_bundle(self.root, "cube-raise", env="bench")


if __name__ == "__main__":
    unittest.main()
