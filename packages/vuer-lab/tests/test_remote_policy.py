"""Score a policy that another process serves: same score, and every way to fail."""

import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from test_ledger import STORED, Tasks
from vuer_env.protocol import VERSION, decode, encode
from websockets.asyncio.server import serve
from websockets.sync.client import connect

from vuer_lab.agents import policy_for
from vuer_lab.episodes import evaluate_episodes, run_seed
from vuer_lab.policy_process import PolicyError
from vuer_lab.remote_policy import RemotePolicy, serve_policy
from vuer_lab.runs import run_evaluation

TOKEN = "made-up-token"
SCORER = "height rise reward success passed failed verdict not_held held_s verif score"
SCORER += " ledger limit seed oracle critic bench"


def policy_of(body, build="pass", names=""):
    return (
        "import os, time\nfrom pathlib import Path\n\nclass Policy:\n"
        f"    def __init__(self{names}):\n        self.steps = 0\n        {build}\n"
        f"    def __call__(self, now):\n        self.steps += 1\n        {body}\n"
        "        return [0.9]\n"
    )


def free_port():
    with socket.create_server(("127.0.0.1", 0)) as free:
        return free.getsockname()[1]


class Remote(Tasks):
    def setUp(self):
        super().setUp()
        os.environ["VUER_ENV_TOKEN"] = TOKEN
        for name in ("VUER_ENV_URI", "DL_ENV_URI", "DL_ENV_TOKEN"):
            os.environ.pop(name, None)

    def write(self, text):
        path = self.root / "mine.py"
        path.write_text(text)
        return path

    def act(self, text, *words, port=None, scheme="ws"):
        """Start ``vuer-lab act`` as a user does, and return its address."""
        port = port or free_port()
        command = "from vuer_lab.cli import main; main()"
        words = ["act", self.write(text), "--port", port, *words]
        self.server = subprocess.Popen(
            [sys.executable, "-W", "ignore", "-c", command, *map(str, words)],
            stdout=subprocess.PIPE, text=True,
        )  # fmt: skip
        self.addCleanup(self.server.stdout.close)
        self.addCleanup(self.server.wait)
        self.addCleanup(self.server.kill)
        self.assertIn(f"{scheme}://127.0.0.1:{port}", self.server.stdout.readline())
        return f"{scheme}://127.0.0.1:{port}"

    def policy(self, url, **limits):
        policy = RemotePolicy(url, **limits)
        self.addCleanup(policy.close)
        return policy

    def score(self, policy, seeds):
        return evaluate_episodes(self.open(), policy, seeds)["results"]


class Acting(Remote):
    def test_the_same_result_as_on_one_machine(self):
        text = (self.folder / "oracles/lift.py").read_text()
        here = self.score("oracle", [0, 1, 2])
        self.assertEqual(self.score(self.policy(self.act(text)), [0, 1, 2]), here)

    def test_each_episode_has_a_new_policy(self):
        text = policy_of("if self.steps > 5: raise ValueError('the old one')")
        results = self.score(self.policy(self.act(text)), [0, 1, 3])
        self.assertEqual([r["verdict"] for r in results], ["passed"] * 3)

    def test_the_instruction_reaches_a_policy_that_asks_for_it(self):
        text = policy_of(
            "assert self.text.startswith('Raise the cube.'), self.text",
            "self.text = instruction",
            ", instruction",
        )
        for policy in (self.write(text), self.policy(self.act(text))):
            self.assertEqual(self.score(policy, [0])[0]["verdict"], "passed")

    def test_inputs_stay_with_the_policy(self):
        weights = self.root / "weights.txt"
        weights.write_text("0.9")
        text = policy_of("return self.w", "self.w = [float(w.read_text())]", ", w")
        url = self.act(text, "--input", f"w={weights}")
        self.assertEqual(self.score(self.policy(url), [0])[0]["verdict"], "passed")
        self.assertIn(
            "Give --input to vuer-lab act",
            self.cli("evaluate", url, "--input", f"w={weights}", code=2),
        )

    def test_a_missing_input_is_named(self):
        url = self.act(policy_of("pass", names=", model, instruction, gain=1"))
        error = self.score(self.policy(url), [0, 1])[1]["error"]
        self.assertIn("missing 1 required input: model. Add --input model=FILE", error)

    def test_the_policy_does_not_get_the_token(self):
        text = policy_of("raise ValueError(sorted(os.environ))")
        error = self.score(self.policy(self.act(text)), [0])[0]["error"]
        self.assertIn("PATH", error)
        self.assertNotIn("TOKEN", error)

    @unittest.skipUnless(shutil.which("openssl"), "needs openssl")
    def test_tls(self):
        cert, key = self.root / "cert.pem", self.root / "key.pem"
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2"]
            + ["-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1"]
            + ["-keyout", key, "-out", cert],
            check=True, capture_output=True,
        )  # fmt: skip
        url = self.act(policy_of("pass"), "--cert", cert, "--key", key, scheme="wss")
        with self.assertRaisesRegex(ConnectionError, "CERTIFICATE_VERIFY_FAILED"):
            self.policy(url).connect()
        with patch.dict(os.environ, SSL_CERT_FILE=str(cert)):
            self.assertEqual(self.score(self.policy(url), [0])[0]["verdict"], "passed")


class Failing(Remote):
    def test_the_policy_fails_and_the_next_episode_runs(self):
        first = self.root / "first"
        once = f"if not Path({str(first)!r}).exists(): Path({str(first)!r}).touch(); "
        for body, said in (
            ("raise ValueError('broken arm')", "ValueError: broken arm"),
            ("os._exit(3)", "process ended with exit code 3"),
            ("return [0.9, 0.9]", "outside the action space"),
            ("return 'up'", "outside the action space"),
            ("return b'0' * 2_000_000", "The policy sent too much"),
        ):
            with self.subTest(body):
                first.unlink(missing_ok=True)
                policy = self.policy(self.act(policy_of(once + body)))
                broken, fine = self.score(policy, [0, 1])
                self.assertEqual(
                    (broken["verdict"], fine["verdict"]), ("failed", "passed")
                )
                self.assertTrue(broken["reason"].startswith("policy_error: "))
                self.assertIn(said, broken["error"])

    def test_a_late_answer_is_not_taken_for_the_next_one(self):
        first = self.root / "first"
        wait = f"if not Path({str(first)!r}).exists(): Path({str(first)!r}).touch(); time.sleep(60)"
        policy = self.policy(self.act(policy_of(wait)), answer_s=1.0)
        began = time.monotonic()
        late, fine = self.score(policy, [0, 1])
        self.assertEqual(late["error"], "The policy took longer than 1 s")
        self.assertEqual((late["verdict"], fine["verdict"]), ("failed", "passed"))
        self.assertLess(time.monotonic() - began, 20)  # the sleeping one was ended

    def test_the_server_is_lost_and_comes_back(self):
        text = policy_of("pass")
        port = free_port()
        policy, env = self.policy(self.act(text, port=port)), self.open()
        step, server = env.step, self.server

        def lose(action, **options):
            if env.step_count == 2 and server.poll() is None:
                server.kill()
                server.wait()
            return step(action, **options)

        with patch.object(env, "step", lose):
            result = run_seed(env, policy, 0, 5)
        self.assertEqual(
            result["reason"], "policy_error: The connection to the policy was lost"
        )
        self.assertEqual((result["verdict"], result["length"]), ("failed", 3))
        self.act(text, port=port)
        self.assertEqual(run_seed(env, policy, 1, 5)["verdict"], "passed")

    def test_nobody_there_is_no_score(self):
        policy = self.policy(f"ws://127.0.0.1:{free_port()}", load_s=1)
        with self.assertRaisesRegex(ConnectionError, r"Cannot use the policy at 127\."):
            run_evaluation(self.open(), policy, [0], out=self.root / "runs/1")
        self.assertFalse((self.root / "runs").exists())

    def test_one_evaluation_at_a_time(self):
        url = self.act(policy_of("pass"))
        one, two = self.policy(url), self.policy(url, load_s=1)
        one.connect()
        with self.assertRaisesRegex(ConnectionError, "Busy with another evaluation"):
            two.connect()
        one.close()
        two.connect()

    def test_a_wrong_token(self):
        url = self.act(policy_of("pass"))
        os.environ["VUER_ENV_TOKEN"] = "another-made-up-one"
        began = time.monotonic()
        with self.assertRaisesRegex(ConnectionError, "rejected") as caught:
            self.policy(url).connect()
        self.assertNotIn("made-up", str(caught.exception))
        self.assertLess(time.monotonic() - began, 5)

    def test_stopping_the_server_ends_the_policy(self):
        pid = self.root / "pid"
        body = f"Path({str(pid)!r}).write_text(str(os.getpid())); time.sleep(60)"
        policy = self.policy(self.act(policy_of(body)))
        env = self.open()
        run = threading.Thread(target=run_seed, args=(env, policy, 0, 5))
        run.start()
        while not (pid.exists() and pid.read_text()):
            time.sleep(0.05)
        self.server.send_signal(signal.SIGTERM)
        self.assertEqual(self.server.wait(10), 128 + signal.SIGTERM)
        run.join(10)
        self.assertFalse(run.is_alive())
        with self.assertRaises(ProcessLookupError):
            os.kill(int(pid.read_text()), 0)

    def test_addresses(self):
        for url, said in (
            ("ws://gpu.example.com:8768", "Use wss:// to reach gpu.example.com"),
            ("ws://0.0.0.0:8768", "Use wss://"),
            ("wss://", "Expected an address"),
            ("wss://user:hunter2:x@[bad", "Expected an address"),
        ):
            with self.assertRaisesRegex(ValueError, said) as caught:
                RemotePolicy(url)
            self.assertNotIn("hunter2", str(caught.exception))
        name = RemotePolicy("wss://me:hunter2@gpu.example.com:8768/a?key=hunter2").name
        self.assertEqual(name, "gpu.example.com:8768")
        self.assertEqual(RemotePolicy("ws://[::1]:8768").name, "[::1]:8768")
        os.environ["VUER_ENV_URI"] = "wss://simulation.example.com"
        with self.assertRaisesRegex(ValueError, "Set VUER_ENV_TOKEN"):
            RemotePolicy("wss://gpu.example.com")
        for options in ({"token": ""}, {"token": TOKEN, "host": "0.0.0.0"}):
            with self.assertRaises(ValueError):
                serve_policy(self.write(policy_of("pass")), **options)
        for words, said in (
            (("act", self.root / "none.py"), "Expected a file"),
            (("act", "oracle"), "takes a .py policy file"),
            (("evaluate", "wss://"), "Expected an address"),
        ):
            self.assertIn(said, self.cli(*words, code=2))


class Spy(Remote):
    """A policy's server written by hand. It keeps what it hears, and may misbehave."""

    def spy(self, answer):
        heard, started, port = [], threading.Event(), free_port()

        async def talk(link):
            async for data in link:
                heard.append(data)
                frame = decode(data, arrays=True)
                reply = {"v": VERSION, "id": frame["id"], "ok": True, "result": {}}
                changed = answer(frame) or {}
                await link.send(
                    changed if type(changed) is bytes else encode(reply | changed)
                )

        async def run():
            loop.update(it=asyncio.get_running_loop(), stop=asyncio.Event())
            async with serve(talk, "127.0.0.1", port):
                started.set()
                await loop["stop"].wait()

        loop = {}
        thread = threading.Thread(target=lambda: asyncio.run(run()))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(lambda: loop["it"].call_soon_threadsafe(loop["stop"].set))
        started.wait()
        return f"ws://127.0.0.1:{port}", heard

    def test_nothing_of_the_scorer_is_sent(self):
        lift = {"result": {"action": [0.9]}}
        url, heard = self.spy(lambda frame: lift if frame["op"] == "act" else None)
        self.assertEqual(self.score(self.policy(url), [0])[0]["verdict"], "passed")
        frames = [decode(data, arrays=True) for data in heard]
        self.assertEqual(
            [frame["op"] for frame in frames], ["auth", "start", *["act"] * 5, "end"]
        )
        start = frames[1]["args"]
        self.assertEqual(
            set(start),
            {"instruction", "action_space", "observation_space", "step_s", "answer_s"},
        )
        text = (self.folder / "instruction.md").read_text().strip()
        self.assertEqual((start["instruction"], start["answer_s"]), (text, 20.0))
        self.assertEqual(set(start["observation_space"]["spaces"]), {"qpos"})
        self.assertEqual(set(frames[2]["args"]), {"observation"})
        self.assertEqual(set(frames[2]["args"]["observation"]), {"qpos"})
        self.assertEqual(frames[-1]["args"], {})
        everything = b"".join(heard).lower()
        for word in (*SCORER.split(), str(self.root).lower()):
            self.assertNotIn(word.encode(), everything)

    def test_an_instruction_that_leads_to_the_scorer_is_not_sent(self):
        url, heard = self.spy(lambda frame: None)
        text = self.folder / "instruction.md"
        text.write_text("Raise it. See [the rule](verifier.md).\n")
        with self.assertRaisesRegex(ValueError, "must not see"):
            run_evaluation(self.open(), self.policy(url), [0])
        text.unlink()
        text.symlink_to("verifier.md")
        with self.assertRaisesRegex(ValueError, "is a link"):
            run_evaluation(self.open(), self.policy(url), [0])
        self.assertEqual(heard, [])

    def test_answers_that_are_no_answers(self):
        for answer, said in (
            ({"id": 99}, "not an answer to the question"),
            ({"ok": 1}, "not an answer"),
            ({"result": [0.9]}, "without a result"),
            ({"v": 7}, "Unsupported protocol version"),
            (b"\xc1", "Invalid MessagePack"),
            (b"0" * 2_000_000, "sent too much"),
            ({"ok": False, "error": f"it was {TOKEN}"}, r"it was \*\*\*"),
        ):
            with self.subTest(said):
                url, _ = self.spy(lambda f, a=answer: a if f["op"] == "act" else None)
                policy, env = self.policy(url), self.open()
                observation, _ = env.reset(seed=0)
                with (
                    self.assertRaisesRegex(PolicyError, said),
                    policy_for(env, policy) as running,
                ):
                    running(observation["actor"])
                policy.close()

    def test_a_server_that_can_run_no_policy_stops_the_evaluation(self):
        stop = {"ok": False, "error": "no Python", "stop": True}
        url, _ = self.spy(lambda frame: stop if frame["op"] == "start" else None)
        with self.assertRaisesRegex(ConnectionError, "no Python"):
            self.score(self.policy(url), [0])


@STORED
class Stored(Remote):
    def test_from_the_command_line(self):
        url = self.act((self.folder / "oracles/lift.py").read_text())
        out = {name: self.root / "runs" / name for name in ("here", "there")}
        address = url.replace("//", "//me:hunter2@") + "/?key=hunter3"
        seeds = ("--seeds", "0,1,2", "--out")
        here = self.cli("evaluate", "oracle", *seeds, out["here"])
        there = self.cli("evaluate", address, *seeds, out["there"])
        self.assertEqual(here, there)
        self.assertIn("2 of 2 fair starts passed", there)
        kept = {name: self.samples(path) for name, path in out.items()}
        self.assertEqual(kept["here"], kept["there"])
        self.assertEqual((out["there"] / "reward.txt").read_text(), "1.0\n")
        report = json.loads((out["there"] / "ledger/eval.json").read_text())
        context = report["trials"][0]["context"]
        self.assertEqual(context["policy"], url.removeprefix("ws://"))
        self.assertNotIn("policy_file", context)
        for path in filter(Path.is_file, out["there"].rglob("*")):
            for secret in (TOKEN, "hunter2", "hunter3"):
                self.assertNotIn(secret.encode(), path.read_bytes())

    def samples(self, out):
        lines = (out / "ledger/events.jsonl").read_text().splitlines()
        events = map(json.loads, lines)
        return [e["samples"] for e in events if e["type"] == "metric.samples"]


if __name__ == "__main__":
    unittest.main()
