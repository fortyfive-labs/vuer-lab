"""An agent in an environment: tools, motions, events, time and the verdict."""

import asyncio
import base64
import json
import pickle
import signal
import time
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_play import Bundles

from vuer_lab import Env, agentic

TOOLS = '''
from vuer_lab.agentic import ToolError


def setup(ctx):
    def rise(to, steps):
        begin = ctx.action[0] if ctx.action is not None else 0.0
        for i in range(1, steps + 1):
            yield [begin + (to - begin) * i / steps]
        return {"at": to}

    def stuck():
        yield [0.1]
        raise ToolError("stuck")

    def broken():
        yield [0.1]
        raise RuntimeError("a bug in the tool")

    told = []

    def watch():
        if ctx.action[0] > 0.5 and not told:
            told.append(True)
            ctx.emit("StateChanged", source="cube", high=True)

    ctx.every_step(watch)

    async def Rise(*, to: float, steps: int = 20, wait: bool = True) -> dict:
        """Move the cube to a height."""
        if not 0 <= to <= 1:
            raise ToolError("Give a height from 0 to 1")
        return await ctx.start(rise(to, steps), name="Rise", wait=wait)

    async def Stuck(*, wait: bool = True) -> dict:
        """Fails after one step."""
        return await ctx.start(stuck(), name="Stuck", wait=wait)

    async def Broken() -> dict:
        """Has a bug."""
        return await ctx.start(broken(), name="Broken")

    return {"Rise": Rise, "Stuck": Stuck, "Broken": Broken}
'''


def grey(height, width):
    return np.full((height, width, 3), 128, np.uint8)


class Agentic(Bundles):
    def setUp(self):
        super().setUp()
        env = self.root / "envs/bench/env.py"
        env.write_text(env.read_text().replace("episode_steps=5", "episode_steps=100"))
        self.write("envs/bench/tools.py", TOOLS)
        self.env = Env.load(self.root, task="cube-lift")

    def run_agent(self, agent, **options):
        options = {"realtime": False} | options
        return asyncio.run(agentic.unroll(self.env, agent=agent, **options))

    @unittest.skipUnless(find_spec("dreamlake") and find_spec("dreamlake.lakeshore"), "hosted")
    def test_provider_selects_compute_and_on_still_works(self):
        async def agent(tools, instruction):
            pass

        async def remote(provider, function, env, who, starts, *rest, queue):
            self.assertEqual(provider.compute, "team/cpu")
            self.assertEqual(queue, options.get("queue"))
            return [({"verdict": "passed"}, None) for start in starts]

        for options in (
            {"provider": "team/cpu", "config": {"resources": {"cpu": 1}}},
            {"on": {"compute": "team/cpu"}},
            {"queue": "batch", "config": {"compute": "team/cpu"}},
        ):
            with patch("vuer_lab.compute.run_there", remote):
                self.assertEqual(self.run_agent(agent, **options)["verdict"], "passed")
                trials = asyncio.run(agentic.evaluate(
                    self.env, starts=[{}, {}], agent=agent, **options
                ))
                self.assertEqual([trial["verdict"] for trial in trials], ["passed"] * 2)
        with self.assertRaisesRegex(ValueError, "provider=.*on="):
            self.run_agent(agent, provider={}, on="cpu.yaml")
        with self.assertRaisesRegex(ValueError, "provider=.*on="):
            asyncio.run(agentic.evaluate(
                self.env, starts=[{}], agent=agent, provider={}, on="cpu.yaml"
            ))

    def test_queue_excludes_provider_and_on_before_agent_setup(self):
        for route in ({"provider": "team/cpu"}, {"on": "missing.yaml"}, {"on": {}}):
            with self.subTest(route=route):
                with self.assertRaisesRegex(ValueError, "provider=.*queue="):
                    asyncio.run(agentic.unroll(self.env, queue="batch", **route))
                with self.assertRaisesRegex(ValueError, "provider=.*queue="):
                    asyncio.run(agentic.evaluate(self.env, starts=[{}], queue="batch", **route))

    def test_the_sync_pattern(self):
        async def agent(tools, instruction):
            self.assertEqual(instruction, "Lift the cube.")
            done = await tools.Rise(to=0.9)
            self.assertEqual(
                (done["status"], done["output"]), ("succeeded", {"at": 0.9})
            )
            self.assertEqual(done["time_s"], [0.0, 0.2])
            return "lifted"

        trial = self.run_agent(agent)
        self.assertEqual((trial["verdict"], trial["length"]), ("passed", 100))
        self.assertEqual(trial["agent"], "lifted")
        (call,) = trial["calls"]
        self.assertEqual((call["tool"], call["time_s"]), ("Rise", [0.0, 0.2]))

    def test_the_async_pattern(self):
        async def agent(tools, instruction):
            motion = await tools.Rise(to=0.9, steps=50, wait=False)
            self.assertEqual(
                (motion["status"], motion["time_s"]), ("running", [0.0, None])
            )
            news = await tools.WaitForEvents()
            (event,) = news["events"]
            self.assertEqual(
                (event["event_type"], event["source_id"]), ("StateChanged", "cube")
            )
            state = await tools.GetExecution(execution_id=motion["execution_id"])
            self.assertEqual(state["status"], "running")
            ended = await tools.CancelExecution(execution_id=motion["execution_id"])
            self.assertEqual(ended["status"], "cancelled")
            self.assertAlmostEqual(ended["time_s"][1], event["time_s"])

        trial = self.run_agent(agent)
        self.assertEqual(trial["verdict"], "passed")  # the cube stays where it was
        self.assertEqual(
            [event["event_type"] for event in trial["events"]],
            ["StateChanged", "SkillCancelled", "EpisodeEnded"],
        )

    def test_a_newer_motion_takes_the_place_of_a_running_one(self):
        async def agent(tools, instruction):
            first = await tools.Rise(to=0.9, steps=50, wait=False)
            await tools.WaitForEvents(timeout_s=0.1)
            await tools.Rise(to=0.2)
            first = await tools.GetExecution(execution_id=first["execution_id"])
            self.assertEqual(
                (first["status"], first["reason"]), ("cancelled", "Rise took its place")
            )

        self.assertEqual(self.run_agent(agent)["verdict"], "failed")

    def test_events_can_be_chosen_and_read_again(self):
        async def agent(tools, instruction):
            name = await tools.Subscribe(event_types=["SkillFailed"])
            await tools.Rise(to=0.9)
            await tools.Stuck()
            news = await tools.WaitForEvents(subscription_id=name)
            (event,) = news["events"]
            self.assertEqual((event["source_id"], event["reason"]), ("Stuck", "stuck"))
            await tools.Unsubscribe(subscription_id=name)
            with self.assertRaisesRegex(agentic.ToolError, "no subscription"):
                await tools.WaitForEvents(subscription_id=name)
            every = await tools.WaitForEvents(max_events=2)
            self.assertEqual([e["event_id"] for e in every["events"]], ["1", "2"])
            later = await tools.WaitForEvents()
            self.assertEqual([e["event_id"] for e in later["events"]], ["3"])
            again = await tools.WaitForEvents(after_event_id="1")
            self.assertEqual([e["event_id"] for e in again["events"]], ["2", "3"])
            before = again["time_s"]
            nothing = await tools.WaitForEvents(timeout_s=0.1)
            self.assertEqual(nothing["events"], [])
            self.assertAlmostEqual(nothing["time_s"] - before, 0.1)

        self.assertNotIn("error", self.run_agent(agent))

    def test_a_wrong_call_is_an_answer_and_no_end(self):
        async def agent(tools, instruction):
            for wrong in ({"to": 2.0}, {"height": 1.0}, {}):
                with self.assertRaises(agentic.ToolError):
                    await tools.Rise(**wrong, wait=False)
            with self.assertRaisesRegex(agentic.ToolError, "no execution"):
                await tools.GetExecution(execution_id="execution-9")
            await tools.Rise(to=0.9)

        trial = self.run_agent(agent)
        self.assertEqual(trial["verdict"], "passed")
        self.assertEqual(sum("error" in call for call in trial["calls"]), 4)

    def test_the_episode_ends_while_the_agent_waits(self):
        async def agent(tools, instruction):
            cut = await tools.Rise(to=0.9, steps=500)
            self.assertEqual(
                (cut["status"], cut["reason"]), ("failed", "The episode is over")
            )
            with self.assertRaisesRegex(agentic.ToolError, "is over"):
                await tools.Rise(to=0.9, wait=False)

        self.assertEqual(self.run_agent(agent)["length"], 100)

    def test_an_agent_that_breaks_fails_the_trial(self):
        async def agent(tools, instruction):
            await tools.Rise(to=0.9)
            raise KeyError("mug")

        trial = self.run_agent(agent)
        self.assertEqual((trial["verdict"], trial["length"]), ("failed", 20))
        self.assertEqual(trial["error"], "KeyError: 'mug'")

    def test_a_tool_that_breaks_is_no_result(self):
        async def agent(tools, instruction):
            try:
                await tools.Broken()
            except RuntimeError:
                pass  # an agent cannot hide it

        said = r"no result: RuntimeError: a bug in the tool \(tools.py, line \d+\)"
        with self.assertRaisesRegex(RuntimeError, said):
            self.run_agent(agent)

    def test_the_other_trials_go_on_if_one_has_no_result(self):
        seen = []

        async def agent(tools, instruction):
            seen.append(tools)
            await (tools.Broken() if len(seen) == 1 else tools.Rise(to=0.9))

        async def harness(model, instruction, tools):
            seen.append(tools)
            if len(seen) == 3:
                raise RuntimeError("no login")
            await tools.Rise(to=0.9)

        starts = [{"seed": 1}, {"seed": 2}]
        for who in ({"agent": agent}, {"model": "m", "harness": harness}):
            bad, good = asyncio.run(
                agentic.evaluate(self.env, starts=starts, realtime=False, **who)
            )
            self.assertEqual((bad["verdict"], good["verdict"]), ("unknown", "passed"))
            self.assertRegex(bad["error"], "a bug in the tool|no login")

    def test_a_call_that_is_left_behind_ends_with_its_trial(self):
        """It went on moving the robot in the next trial."""
        seen = []

        async def agent(tools, instruction):
            seen.append(tools)
            if len(seen) == 1:
                await asyncio.gather(
                    tools.Rise(to=0.9, steps=90), tools.Rise(to=5.0, wait=False)
                )

        first, second = asyncio.run(
            agentic.evaluate(self.env, agent=agent, starts=[{}, {}], realtime=False)
        )
        self.assertIn("Give a height", first["error"])
        self.assertEqual((second["verdict"], second["length"]), ("failed", 100))

    def test_what_happens_after_the_end_changes_no_verdict(self):
        async def late(tools, instruction):
            await tools.Rise(to=0.9, steps=10)
            await tools.WaitForEvents()
            await tools.WaitForEvents(timeout_s=5)
            await tools.Rise(to=0.1, wait=False)

        async def clumsy(tools, instruction):
            try:
                await late(tools, instruction)
            finally:
                raise KeyError("mug")

        trial = self.run_agent(late)
        self.assertEqual((trial["verdict"], trial["length"]), ("passed", 100))
        self.assertNotIn("error", trial)
        trial = self.run_agent(clumsy)
        self.assertEqual(
            (trial["verdict"], trial["error"]), ("passed", "KeyError: 'mug'")
        )

    def test_a_motion_cannot_begin_after_the_end(self):
        async def agent(tools, instruction):
            end = await tools.Subscribe(event_types=["EpisodeEnded"])
            waits = asyncio.create_task(
                tools.WaitForEvents(subscription_id=end, timeout_s=5)
            )
            begun = []
            for _ in range(300):
                try:
                    begun.append(await tools.Rise(to=0.9, steps=90, wait=False))
                except agentic.ToolError:
                    break
                await asyncio.sleep(0)
            await waits
            name = begun[-1]["execution_id"]
            return (await tools.GetExecution(execution_id=name))["status"]

        for _ in range(10):
            trial = self.run_agent(agent, max_calls=1000)
            self.assertNotEqual(trial["agent"], "running")

    def test_calls_that_are_not_awaited_to_the_end(self):
        async def agent(tools, instruction):
            with self.assertRaises(TimeoutError):
                await asyncio.wait_for(tools.Rise(to=0.9), 0)
            slow = asyncio.create_task(tools.WaitForEvents(timeout_s=0.5))
            await asyncio.sleep(0)
            slow.cancel()
            await slow

        trial = self.run_agent(agent)
        self.assertEqual(trial["verdict"], "failed")
        self.assertIn("CancelledError", trial["error"])
        for call in trial["calls"]:
            self.assertIn("cancelled", call["error"])

    def test_plain_calls_come_one_after_another(self):
        async def agent(tools, instruction):
            ends = [(await tools.Rise(to=to))["time_s"] for to in (0.5, 0.2, 0.9)]
            self.assertEqual(ends, [[0.0, 0.2], [0.2, 0.4], [0.4, 0.6]])

        trial = self.run_agent(agent)
        self.assertEqual((trial["verdict"], trial.get("error")), ("passed", None))

    def test_cancelling_a_call_stops_the_robot(self):
        async def agent(tools, instruction):
            going = asyncio.create_task(tools.Rise(to=0.9, steps=50))
            await tools.WaitForEvents(timeout_s=0.1)
            going.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await going
            done = await tools.GetExecution(execution_id="execution-1")
            self.assertEqual(done["status"], "cancelled")
            self.assertLess(done["time_s"][1], 0.5)
            (event,) = (await tools.WaitForEvents())["events"]
            self.assertEqual(event["event_type"], "SkillCancelled")

        for realtime in (True, False):
            self.assertNotIn("error", self.run_agent(agent, realtime=realtime))

    def test_cancelling_a_call_that_just_begins(self):
        async def agent(tools, instruction):
            for _ in range(20):
                going = asyncio.create_task(tools.Rise(to=0.9, steps=50))
                await asyncio.sleep(0)
                going.cancel()
                newer = await tools.Rise(to=0.2, steps=1)
                self.assertEqual(newer["status"], "succeeded")
                with self.assertRaises(asyncio.CancelledError):
                    await going

        trial = self.run_agent(agent)
        self.assertNotIn("error", trial)
        ends = [event["event_type"] for event in trial["events"]]
        self.assertNotIn("SkillFailed", ends)
        self.assertEqual(ends.count("SkillCompleted"), 20)

    def test_two_waits_at_once(self):
        async def agent(tools, instruction):
            await tools.Rise(to=0.4, steps=10, wait=False)
            both = (tools.WaitForEvents(timeout_s=0.5) for _ in range(2))
            heard = await asyncio.gather(*both)
            self.assertEqual(sorted(len(one["events"]) for one in heard), [0, 1])
            late = next(one for one in heard if not one["events"])
            self.assertAlmostEqual(late["time_s"], 0.5)
            for wrong in ("-1", "99", "x"):
                with self.assertRaises(agentic.ToolError):
                    await tools.WaitForEvents(after_event_id=wrong)

        self.assertNotIn("error", self.run_agent(agent))

    def test_a_simulator_that_stops_iterating(self):
        """asyncio loses this error, so the trial stood still."""

        def setup(ctx):
            ctx.every_step(lambda: next(iter(())))
            return {}

        async def agent(tools, instruction):
            await tools.Rise(to=0.9)

        with self.assertRaisesRegex(RuntimeError, "no result: RuntimeError: .*early"):
            self.run_agent(agent, tools=setup)

    def test_every_simulator_is_closed(self):
        made, closed = [], []

        def open_slowly(env):
            number = len(made)
            made.append(number)
            time.sleep(0.05 * number)
            if number == 0:
                raise ValueError("no graphics card")
            return SimpleNamespace(close=lambda: closed.append(number))

        async def agent(tools, instruction):
            pass

        with (
            patch.object(Env, "open", open_slowly),
            self.assertRaisesRegex(ValueError, "no graphics card"),
        ):
            asyncio.run(
                agentic.evaluate(self.env, agent=agent, starts=[{}, {}, {}], at_once=3)
            )
        self.assertEqual(sorted(closed), made[1:])

    def test_too_many_calls(self):
        async def agent(tools, instruction):
            while True:
                await tools.GetExecution(execution_id="execution-1")

        async def patient(tools, instruction):
            for _ in range(9):
                try:
                    await tools.WaitForEvents(timeout_s=0)
                except agentic.ToolError as error:
                    self.assertIn("allows 5 calls", str(error))

        self.assertIn("ToolError", self.run_agent(agent, max_calls=5)["error"])
        self.assertEqual(len(self.run_agent(patient, max_calls=5)["calls"]), 5)

    def test_time_goes_on_while_the_agent_thinks(self):
        async def agent(tools, instruction):
            motion = await tools.Rise(to=0.9, steps=10, wait=False)
            await asyncio.sleep(0.3)
            state = await tools.GetExecution(execution_id=motion["execution_id"])
            return state["status"]

        running = self.run_agent(agent, realtime=True)
        self.assertEqual(running["agent"], "succeeded")
        self.assertGreaterEqual(running["calls"][1]["time_s"][0], 0.3)
        self.assertLess(running["calls"][1]["time_s"][0], 0.6)
        standing = self.run_agent(agent)
        self.assertEqual(standing["agent"], "running")
        self.assertEqual(standing["calls"][1]["time_s"][0], 0.0)
        self.assertEqual((running["realtime"], standing["realtime"]), (True, False))

    def test_a_slow_simulator_is_not_thinking_time(self):
        def slow(ctx):
            ctx.every_step(lambda: time.sleep(0.03))  # a third of real time
            return {}

        async def agent(tools, instruction):
            waits = asyncio.create_task(tools.WaitForEvents(timeout_s=0.5))
            await tools.Rise(to=0.9, steps=10)
            second = await tools.Rise(to=0.2, steps=10)
            await waits
            return second["time_s"][0]

        began = self.run_agent(agent, realtime=True, tools=slow)["agent"]
        self.assertLess(began, 0.15)

    def test_an_image_in_an_answer(self):
        def camera(ctx):
            async def Look(*, wide: int = 4) -> dict:
                return {"at": ctx.time_s, "view": agentic.Image(grey(3, wide))}

            return {"Look": Look}

        async def agent(tools, instruction):
            first = await tools.Look()
            await tools.Look(wide=5)
            return first["view"].size

        trial = self.run_agent(agent, tools=camera)
        self.assertEqual(trial["agent"], (4, 3))
        answers = [call["answer"] for call in trial["calls"]]
        plain, (image,) = agentic.without_images(answers[1])
        self.assertEqual(plain, {"at": 0.0, "view": "image-2.png"})
        self.assertEqual(json.loads(json.dumps(answers[1], default=str)), plain)
        again = pickle.loads(pickle.dumps(image))
        self.assertEqual((again.png, again.size), (image.png, (5, 3)))
        self.assertTrue(again.png.startswith(b"\x89PNG"))
        for wrong in (grey(3, 4)[..., 0], grey(3, 4) / 255):
            with self.assertRaisesRegex(ValueError, "3 bytes"):
                agentic.Image(wrong)

    def test_a_picture_of_the_scene_is_not_thinking_time(self):
        def render(size):
            time.sleep(0.3)
            return grey(*size)

        def camera(ctx):
            async def Look() -> dict:
                if ctx.time_s > 0:
                    scene(ctx).render = render
                return {"view": agentic.Image(await ctx.render(size=(3, 4)))}

            return {"Look": Look}

        def scene(ctx):
            return ctx._opened.unwrapped.scene

        async def agent(tools, instruction):
            with self.assertRaisesRegex(agentic.ToolError, "no pictures"):
                await tools.Look()
            await tools.Rise(to=0.9, steps=5, wait=True)
            await tools.Look()
            return (await tools.Rise(to=0.2, steps=5))["time_s"][0]

        self.assertLess(
            self.run_agent(agent, realtime=True, tools=camera)["agent"], 0.2
        )

    def test_a_wait_takes_as_long_as_for_the_robot(self):
        async def agent(tools, instruction):
            began = time.monotonic()
            await tools.Rise(to=0.9, steps=40)
            return time.monotonic() - began

        self.assertGreater(self.run_agent(agent, realtime=True)["agent"], 0.35)
        self.assertLess(self.run_agent(agent)["agent"], 0.3)

    def test_many_trials_at_once(self):
        at_work, most = 0, 0

        async def agent(tools, instruction):
            nonlocal at_work, most
            at_work += 1
            most = max(most, at_work)
            await asyncio.sleep(0.05)
            await tools.Rise(to=0.9)
            at_work -= 1

        starts = [{"seed": seed} for seed in range(5)]
        trials = asyncio.run(
            agentic.evaluate(
                self.env, agent=agent, starts=starts, realtime=False, at_once=2
            )
        )
        self.assertEqual([trial["start"] for trial in trials], starts)
        self.assertEqual({trial["verdict"] for trial in trials}, {"passed"})
        self.assertEqual(most, 2)

    def test_tools_of_a_harness(self):
        class Notes:
            """Tools with a state, as an object."""

            def __init__(self, ctx):
                self._ctx, self._notes = ctx, []

            async def TakeNote(self, *, text: str) -> int:
                """Write something down."""
                self._notes.append((self._ctx.time_s, text))
                return len(self._notes)

        async def harness(model, instruction, tools):
            await tools.Rise(to=0.9)
            return {"model": model, "notes": await tools.TakeNote(text="up")}

        trial = asyncio.run(
            agentic.unroll(
                self.env, model="m", harness=harness, tools=Notes, realtime=False
            )
        )
        self.assertEqual(trial["agent"], {"model": "m", "notes": 1})

        async def nothing(tools, instruction):
            pass

        with self.assertRaisesRegex(
            ValueError, "Two setup functions bring a tool TakeNote"
        ):
            self.run_agent(nothing, tools=[Notes, Notes])

        def loose(ctx):
            async def Say(text):
                pass

            return {"Say": Say}

        with self.assertRaisesRegex(TypeError, "keywords only"):
            self.run_agent(nothing, tools=loose)

    def test_a_harness_that_cannot_run_is_no_result(self):
        async def harness(model, instruction, tools):
            raise RuntimeError("no login")

        with self.assertRaisesRegex(RuntimeError, "no login"):
            asyncio.run(agentic.unroll(self.env, model="m", harness=harness))

    def test_who_acts(self):
        async def agent(tools, instruction):
            pass

        for wrong in (
            {},
            {"model": "m"},
            {"harness": agent},
            {"agent": agent, "model": "m"},
            {"agent": agent, "harness": agent},
        ):
            with (
                self.subTest(wrong),
                self.assertRaisesRegex(TypeError, "either agent, or model"),
            ):
                asyncio.run(agentic.unroll(self.env, **wrong))
        with self.assertRaisesRegex(ValueError, "Choose from: claude-code"):
            asyncio.run(agentic.unroll(self.env, model="m", harness="codex"))

    def test_an_environment_without_tools(self):
        (self.root / "envs/bench/tools.py").unlink()

        async def agent(tools, instruction):
            pass

        with self.assertRaisesRegex(ValueError, "no tools.py"):
            self.run_agent(agent)

    def test_nothing_of_the_simulator_reaches_the_tools(self):
        seen = {}

        def setup(ctx):
            seen.update({n: getattr(ctx, n) for n in dir(ctx) if not n.startswith("_")})
            return {}

        async def agent(tools, instruction):
            pass

        self.run_agent(agent, tools=setup)
        self.assertIsNone(seen["fault"])
        for name in ("env", "scene", "verdict", "opened"):
            self.assertNotIn(name, seen)


@unittest.skipUnless(find_spec("mcp"), "install vuer-lab[agentic]")
class Served(unittest.TestCase):
    def test_a_harness_gets_the_tools_over_mcp(self):
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        from vuer_lab.harnesses import served

        async def Reach(*, target: list[float], wait: bool = False) -> dict:
            """Move the hand."""
            if len(target) != 3:
                raise agentic.ToolError("Give three numbers")
            return {"status": "running"}

        async def Look() -> dict:
            return {"at": 1, "view": agentic.Image(grey(3, 4))}

        async def ask():
            async with (
                served(SimpleNamespace(Reach=Reach, Look=Look)) as url,
                streamablehttp_client(url) as (reads, writes, _),
                ClientSession(reads, writes) as session,
            ):
                await session.initialize()
                tool, _ = (await session.list_tools()).tools
                good = await session.call_tool("Reach", {"target": [1, 2, 3]})
                bad = await session.call_tool("Reach", {"target": []})
                return tool, good, bad, await session.call_tool("Look", {})

        tool, good, bad, seen = asyncio.run(ask())
        self.assertEqual((tool.name, tool.description), ("Reach", "Move the hand."))
        self.assertEqual(tool.inputSchema["required"], ["target"])
        self.assertIn("running", good.content[0].text)
        self.assertTrue(bad.isError)
        self.assertIn("Give three numbers", bad.content[0].text)
        text, image = seen.content
        self.assertEqual(json.loads(text.text), {"at": 1, "view": "image"})
        self.assertEqual((image.type, image.mimeType), ("image", "image/png"))
        self.assertEqual(base64.b64decode(image.data), agentic.Image(grey(3, 4)).png)

    def test_one_server_ends_and_another_goes_on(self):
        """Trials that run at the same time have a server each, and end one by one."""
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        from vuer_lab.harnesses import served

        async def Wait(*, seconds: float) -> str:
            await asyncio.sleep(seconds)
            return "done"

        async def ask(seconds):
            async with (
                served(SimpleNamespace(Wait=Wait)) as url,
                streamablehttp_client(url) as (reads, writes, _),
                ClientSession(reads, writes) as session,
            ):
                await session.initialize()
                answer = await session.call_tool("Wait", {"seconds": seconds})
                return answer.content[0].text

        async def both():
            return await asyncio.wait_for(asyncio.gather(ask(0.1), ask(2.0)), 8)

        before = signal.getsignal(signal.SIGINT)
        self.assertEqual(asyncio.run(both()), ["done", "done"])
        self.assertIs(signal.getsignal(signal.SIGINT), before)

    def test_claude_code_must_be_there(self):
        from vuer_lab import harnesses

        with (
            patch.object(harnesses.shutil, "which", lambda name: None),
            self.assertRaisesRegex(RuntimeError, "needs the command `claude`"),
        ):
            asyncio.run(harnesses.claude_code("m", "Lift.", SimpleNamespace()))


if __name__ == "__main__":
    unittest.main()
