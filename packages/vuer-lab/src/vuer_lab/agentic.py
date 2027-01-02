"""Let an agent do a task: ``unroll`` for one trial, ``evaluate`` for many.

    from vuer_lab import Env, agentic

    env = Env.load("fortyfive/coffee-pick@21")
    trial = await agentic.unroll(env, agent=serve, start={"mug_offset": 0.0})
    print(trial["verdict"], len(trial["calls"]))

The agent is an async function ``serve(tools, instruction)``, or a ``model`` in a
``harness``. It never steps the environment. It calls tools, and ``AgenticEnv`` moves the
robot.

Tools come from ``setup`` functions: one in ``tools.py`` of the environment, and the ones in
``tools=`` for what a harness brings along. Both have the same form::

    def setup(ctx):
        def reach(target):                      # a motion gives one action for each step
            while distance(ctx.observation, target) > 0.01:
                yield toward(ctx.observation, target)

        async def Reach(*, target: list[float], wait: bool = True) -> dict:
            \"\"\"Move the hand to a point, in metres.\"\"\"
            return await ctx.start(reach(target), name="reach", wait=wait)

        return {"Reach": Reach}

A call that starts a motion answers when the motion is over. To act in the meantime, an agent
puts the call in a task of asyncio. If it cancels the task, the robot stops. A newer motion
takes the place of one that still runs.

With ``wait=False`` the same call answers at once with a receipt, and the motion goes on.
The agent reads ``WaitForEvents`` or ``GetExecution`` to learn how it ends, and may cancel it
with ``CancelExecution``. A model acts during a motion this way, because it has no asyncio.

Simulated time goes on while the agent thinks (``realtime=True``), or it stands still.

A tool may put pictures in its answer, as ``Image(pixels)``. A model sees them, and the
logs keep them.
"""

import asyncio
import contextlib
import functools
import inspect
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from vuer_env.spaces import Dict, JointSpace, TwistSpace

from .agents import instruction, stay_action
from .compute import placement
from .episodes import judge
from .loading import Env, tools_file
from .mujoco_scene import _png
from .play import curves_of, describe, episode_steps, keep, split, step_seconds
from .policy import policy_observation
from .tasks.folders import load_module

MAX_CALLS = 200  # of one trial, for an agent that never ends
SLICE = 10  # steps between two looks at what the agent wants
RUNNING = "running"


class ToolError(Exception):
    """A tool cannot do what it was asked, or a motion cannot go on. The agent reads why."""


class EpisodeOver(ToolError):
    """The robot does not move any more. The verdict is known, so this fails nobody."""

    def __init__(self):
        super().__init__("The episode is over")


class Image:
    """A picture in the answer of a tool, from height x width x 3 bytes.

    ``png`` has the file, and ``size`` the width and the height. ``name`` stands for it
    wherever there is only text. The trial gives one, such as ``image-3.png``.
    """

    def __init__(self, pixels):
        pixels = np.asarray(pixels)
        if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError("An image needs height x width x 3 bytes")
        self.png, self.size, self.name = _png(pixels), pixels.shape[1::-1], None

    def __repr__(self):
        return self.name or "image"


def without_images(answer) -> tuple[Any, list[Image]]:
    """An answer with the name in the place of each image, and the images."""
    images = []

    def plain(value):
        if isinstance(value, Image):
            images.append(value)
            return repr(value)
        if isinstance(value, Mapping):
            return {key: plain(one) for key, one in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(one) for one in value]
        return value

    return plain(answer), images


@dataclass(eq=False)
class Execution:
    """A motion that a tool started."""

    id: str
    name: str
    motion: Any  # a generator of actions
    began: float
    ended: float | None = None
    status: str = RUNNING  # or succeeded, failed, cancelled
    reason: str | None = None
    output: Any = None
    action: Any = None  # the next one

    def receipt(self) -> dict:
        return {
            "execution_id": self.id,
            "name": self.name,
            "status": self.status,
            "reason": self.reason,
            "output": self.output,
            "time_s": [self.began, self.ended],
        }


@dataclass(eq=False)
class Subscription:
    """Which events somebody wants, and how many of all he has gone past."""

    event_types: tuple = ()
    source_ids: tuple = ()
    at: int = 0

    def unread(self, events) -> bool:
        """Go on to the next event that is wanted, and say whether there is one."""
        at = self.at
        while at < len(events) and not self._wants(events[at]):
            at += 1
        self.at = at  # at once: the thread of the simulator asks too
        return at < len(events)

    def _wants(self, event):
        return (not self.event_types or event["event_type"] in self.event_types) and (
            not self.source_ids or event["source_id"] in self.source_ids
        )


class AgenticEnv:
    """One episode of an environment, for an agent that calls tools.

    A ``setup`` function gets this object as its ``ctx``. What it may use:

    - ``observation``: what a policy may see, and ``action``, the last command
    - ``time_s``, ``step_s`` and ``action_space``
    - ``folder``: the files of the bundle, and ``instruction``, the text of the task
    - ``await start(motion, name=..., wait=...)``: let a generator of actions move the robot,
      and wait until it is done
    - ``await render(...)``: a picture of the scene now, if the scene can make one
    - ``emit(event_type, ...)``: tell the agent something
    - ``every_step(function)``: call it after each step, for example to emit an event
    """

    def __init__(
        self, opened, folder=None, *, realtime=True, max_calls=MAX_CALLS, thread=None
    ):
        self._opened, self.folder = opened, folder and Path(folder)
        self._realtime, self._max_calls = realtime, max_calls
        self._thread = thread or ThreadPoolExecutor(1, thread_name_prefix="simulation")
        self._limit, self.steps = episode_steps(opened), 0
        if (step_s := step_seconds(opened)) is None:
            raise ValueError("An agent needs an environment that says its rate_hz")
        self.step_s = step_s
        self.action_space = opened.action_space
        self.observation = self.instruction = None
        self.calls, self.events, self.over = [], [], False
        self._info = self._moving = self._level = self._pump = None
        self.action = None  # the last command
        self._executions, self._watchers, self._waiting = {}, [], []
        self._subscriptions, self._names = {"all": Subscription()}, count(1)
        self._pictures = count(1)
        self.fault = None  # what went wrong in the simulator or in a tool
        self.tools = SimpleNamespace()

    # For a setup function.

    @property
    def time_s(self) -> float:
        """Simulated time since the reset."""
        return round(self.steps * self.step_s, 6)

    async def start(self, motion, *, name: str, wait: bool = True) -> dict:
        """Let a motion have the robot, and return its receipt when it is over, or at once.

        ``motion`` is a generator. It gives one action for each step and reads
        ``observation`` in between. What it returns is the ``output``. It raises
        ``ToolError`` if it cannot go on. A motion that is still running is replaced.
        Whoever cancels this call stops the motion.
        """
        begun = asyncio.ensure_future(self._in_thread(self._begin, motion, name))
        try:
            execution = await asyncio.shield(begun)
            if wait:
                await self._until(lambda: execution.status != RUNNING)
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):  # it may never have begun
                await self._cancel(await begun)
            raise
        return execution.receipt()

    async def _cancel(self, execution):
        why = "The agent cancelled it"
        await self._in_thread(self._end, execution, "cancelled", why)

    async def render(self, **options):
        """What ``render(**options)`` of the scene returns: height x width x 3 bytes.

        The robot does not wait for it. What the computer needs for a picture is not time
        that the agent took.
        """
        scene = getattr(getattr(self._opened, "unwrapped", self._opened), "scene", None)
        if (render := getattr(scene, "render", None)) is None:
            raise ToolError("This environment makes no pictures")

        def timed():
            began = time.monotonic()
            return render(**options), time.monotonic() - began

        picture, took = await self._in_thread(timed)
        if self._level is not None:
            self._level += took
        return picture

    def emit(self, event_type: str, *, source: str = "environment", **payload) -> None:
        """Tell the agent about something that happened."""
        event = {
            "event_id": str(len(self.events) + 1),
            "event_type": event_type,
            "source_id": source,
            "time_s": self.time_s,
            **payload,
        }
        self.events.append(event)

    def every_step(self, function: Callable[[], None]) -> None:
        """Call this after each step from now on."""
        self._watchers.append(function)

    # The tools that every environment has.

    async def WaitForEvents(
        self,
        *,
        subscription_id: str = "all",
        after_event_id: str | None = None,
        max_events: int = 16,
        timeout_s: float = 10.0,
    ) -> dict:
        """Let the robot go on until something happens, and return the events that you have
        not read yet, or the ones after `after_event_id`. `timeout_s` is time of the robot:
        after it, the list is empty. A motion ends with `SkillCompleted`, `SkillFailed` or
        `SkillCancelled`."""
        if (wanted := self._subscriptions.get(subscription_id)) is None:
            raise ToolError(f"There is no subscription {subscription_id!r}")
        if after_event_id is not None:
            if not 0 <= int(after_event_id) <= len(self.events):
                raise ToolError(f"There is no event {after_event_id!r}")
            wanted.at = int(after_event_id)
        end, found = self.time_s + timeout_s, []
        while not found:  # another wait for the same subscription may be faster
            await self._until(lambda: wanted.unread(self.events) or self.time_s >= end)
            while len(found) < max(1, max_events) and wanted.unread(self.events):
                found.append(self.events[wanted.at])
                wanted.at += 1
            if self.over or self.time_s >= end:
                break
        return {"events": found, "last_event_id": str(wanted.at), "time_s": self.time_s}

    async def Subscribe(
        self,
        *,
        event_types: list[str] | None = None,
        source_ids: list[str] | None = None,
    ) -> str:
        """Choose events by type or by source, from now on. The answer is a
        `subscription_id` for `WaitForEvents`. Without one you get all events."""
        name = f"subscription-{next(self._names)}"
        self._subscriptions[name] = Subscription(
            tuple(event_types or ()), tuple(source_ids or ()), len(self.events)
        )
        return name

    async def Unsubscribe(self, *, subscription_id: str) -> None:
        """End a subscription."""
        if subscription_id == "all" or subscription_id not in self._subscriptions:
            raise ToolError(f"There is no subscription {subscription_id!r} to end")
        del self._subscriptions[subscription_id]

    async def GetExecution(self, *, execution_id: str) -> dict:
        """How a motion is going: `running`, `succeeded`, `failed` or `cancelled`, and why."""
        return self._execution(execution_id).receipt()

    async def CancelExecution(self, *, execution_id: str) -> dict:
        """Stop a motion. The robot holds its last command."""
        execution = self._execution(execution_id)
        await self._cancel(execution)
        return execution.receipt()

    def _execution(self, name):
        if name not in self._executions:
            raise ToolError(f"There is no execution {name!r}")
        return self._executions[name]

    # One episode.

    async def reset(self, seed: int = 0, options: Mapping | None = None, setups=()):
        """Start the episode and set the tools up. ``tools`` has them by name."""
        await self._in_thread(self._reset, seed, options)
        own = (
            self.WaitForEvents, self.Subscribe, self.Unsubscribe,
            self.GetExecution, self.CancelExecution,
        )  # fmt: skip
        tools = {tool.__name__: tool for tool in own}
        for setup in setups:
            for name, tool in listed(await self._in_thread(setup, self)).items():
                if name in tools:
                    raise ValueError(f"Two setup functions bring a tool {name}")
                tools[name] = tool
        self.tools = SimpleNamespace(
            **{name: self._recorded(name, tool) for name, tool in tools.items()}
        )

    async def finish(self, error: str | None = None) -> dict:
        """Let the episode come to its end, and return its verdict. ``error`` is why the
        agent could not go on. It fails an episode that is not over yet."""
        settled = self.over
        if error is None:
            self._realtime = False  # nobody is thinking any more
            await self._until(lambda: False)
        await self.leave()
        why = None if settled else error
        result = await self._in_thread(judge, self._opened, self._info, why)
        if error is not None:
            result["error"] = error
        return result | {"length": self.steps}

    async def leave(self):
        """Nobody moves the robot from now on. A call that still waits gets its answer."""
        self.over = True
        for _, future in self._waiting:
            if not future.done():
                future.set_result(None)
        self._waiting.clear()
        if self._pump is not None:
            await asyncio.wait([self._pump])

    async def _in_thread(self, function, *args):
        # A simulator belongs to the thread that made it, and the agent must not wait for it.
        def work():
            try:
                return function(*args)
            except StopIteration as error:  # asyncio would lose it
                raise RuntimeError(f"{function.__name__} ended early") from error

        return await asyncio.get_running_loop().run_in_executor(self._thread, work)

    def _reset(self, seed, options):
        options = {} if options is None else {"options": options}
        observation, _ = self._opened.reset(seed=seed, **options)
        self._see(observation)
        self.instruction = instruction(self._opened)

    def _see(self, observation):
        self.observation = policy_observation(
            self._opened.observation_space, observation
        )

    # The robot. All of this runs in the thread of the simulator.

    def _begin(self, motion, name):
        if self.over:
            raise EpisodeOver
        if self._moving is not None:
            self._end(self._moving, "cancelled", f"{name} took its place")
        number = f"execution-{len(self._executions) + 1}"
        execution = Execution(number, name, motion, self.time_s)
        self._executions[number] = self._moving = execution
        try:
            self._ask(execution)
        except BaseException:  # the motion did not like what it was asked
            del self._executions[number]
            self._moving = None
            raise
        return execution

    def _ask(self, execution):
        """Get the next action of a motion, which has seen the newest observation."""
        try:
            execution.action = next(execution.motion)
        except StopIteration as done:
            self._end(execution, "succeeded", None, done.value)
        except ToolError as error:
            self._end(execution, "failed", str(error))

    def _end(self, execution, status, reason, output=None):
        if execution.status != RUNNING:
            return
        execution.status, execution.reason, execution.output = status, reason, output
        execution.ended = self.time_s
        execution.motion.close()
        if self._moving is execution:
            self._moving = None
        kinds = {"succeeded": "SkillCompleted", "failed": "SkillFailed"}
        self.emit(
            kinds.get(status, "SkillCancelled"),
            source=execution.name,
            execution_id=execution.id,
            reason=reason,
            output=output,
        )

    def _step(self):
        if self._moving is not None:
            self.action = self._moving.action
        elif self.action is None:
            self.action = stay_action(self._opened)
        else:
            self.action = hold(self.action_space, self.action)
        observation, _, ended, cut, info = self._opened.step(self.action)
        self.steps += 1
        self._see(observation)
        if ended or cut:
            self._info = info
        self.over = bool(ended or cut) or self.steps >= self._limit
        for function in self._watchers:
            function()
        if self._moving is not None:
            self._ask(self._moving)
        if self.over:
            if self._moving is not None:
                self._end(self._moving, "failed", "The episode is over")
            self.emit("EpisodeEnded")

    def _steps_now(self, most):
        for _ in range(most):
            if self.over or any(met() for met, _ in list(self._waiting)):
                return
            self._step()

    # Time.

    async def _until(self, met):
        """Let time pass until ``met()`` is true or the episode is over."""
        if self.over or met():
            return
        waiter = met, asyncio.get_running_loop().create_future()
        self._waiting.append(waiter)
        if self._pump is None:
            self._pump = asyncio.create_task(self._run())
        try:
            await waiter[1]
        finally:
            if waiter in self._waiting:
                self._waiting.remove(waiter)
        if self.fault is not None:
            raise self.fault

    async def _run(self):
        """Step the simulation while somebody waits for it."""
        try:
            while self._waiting:
                most = SLICE
                if self._realtime:
                    most = min(SLICE, self._due() - self.steps)
                if most < 1:
                    await asyncio.sleep(self.step_s)
                else:
                    await self._in_thread(self._steps_now, most)
                for met, future in list(self._waiting):
                    if (self.over or met()) and not future.done():
                        future.set_result(None)
                        self._waiting.remove((met, future))
        except Exception as error:
            self.fault, self.over = error, True
            for _, future in self._waiting:
                if not future.done():
                    future.set_result(None)
            self._waiting.clear()
        finally:
            self._pump = None
            self._level = time.monotonic() - self.steps * self.step_s

    def _due(self) -> int:
        """How many steps the robot's clock has gone, which runs while the agent thinks."""
        return int((time.monotonic() - self._level) / self.step_s)

    async def _catch_up(self):
        """Simulate the time that the agent took to think."""
        if not self._realtime or self._pump is not None:  # the clock is running
            return
        if self._level is None:  # the clock starts with the first call
            self._level = time.monotonic()
        due = self._due()
        await self._until(lambda: self.steps >= due)

    def _recorded(self, name, tool):
        """The same tool. Each call is written down, with what it answered and when."""
        given = inspect.signature(tool, eval_str=True)

        @functools.wraps(tool)
        async def call(**arguments):
            if len(self.calls) >= self._max_calls:
                raise ToolError(f"This trial allows {self._max_calls} calls")
            record = {"tool": name, "arguments": arguments, "time_s": [None, None]}
            self.calls.append(record)
            try:
                await self._catch_up()
                record["time_s"][0] = self.time_s
                given.bind(**arguments)
                record["answer"] = await tool(**arguments)
                for image in without_images(record["answer"])[1]:
                    image.name = image.name or f"image-{next(self._pictures)}.png"
            except (ToolError, ValueError, TypeError) as error:
                record["error"] = str(error)
                if self.fault is not None or isinstance(error, ToolError):
                    raise
                raise ToolError(str(error)) from error  # wrong arguments
            except asyncio.CancelledError:
                record["error"] = "The agent cancelled the call"
                raise
            except Exception as error:
                record["error"], self.fault = str(error), error
                raise
            finally:
                began, _ = record["time_s"]
                record["time_s"] = [
                    self.time_s if began is None else began,
                    self.time_s,
                ]
            return record["answer"]

        call.__name__, call.__signature__ = name, given
        call.__annotations__ = {
            key: p.annotation for key, p in given.parameters.items()
        }
        return call


def hold(space, action):
    """The same command again, without going on with a velocity."""
    if isinstance(space, Dict):
        return {name: hold(space[name], value) for name, value in action.items()}
    if isinstance(space, TwistSpace) or (
        isinstance(space, JointSpace) and space.quantity == "velocity"
    ):
        return action * 0
    return action


def listed(made) -> dict[str, Callable]:
    """The tools that a ``setup`` returned: a dictionary, or an object whose async methods
    have names that begin with a capital letter."""
    if not isinstance(made, Mapping):
        methods = inspect.getmembers(made, inspect.iscoroutinefunction)
        made = {name: method for name, method in methods if name[0].isupper()}
    for name, tool in made.items():
        if not inspect.iscoroutinefunction(tool) or not (
            name.isidentifier() and name[0].isupper()
        ):
            raise TypeError(
                f"{name} must be an async function with a name like RunSkill"
            )
        kinds = {p.kind for p in inspect.signature(tool).parameters.values()}
        if kinds - {inspect.Parameter.KEYWORD_ONLY}:
            raise TypeError(f"{name} must take keywords only: async def {name}(*, ...)")
    return dict(made)


@dataclass(frozen=True)
class _Who:
    """An agent, or a model in a harness."""

    agent: Callable | None = None
    model: str | None = None
    harness: Callable | str | None = None
    tools: tuple = field(default=())

    def __post_init__(self):
        alone = self.agent is not None
        if alone == (self.model is not None or self.harness is not None) or (
            not alone and (self.model is None or self.harness is None)
        ):
            raise TypeError("Give either agent, or model and harness together")
        if isinstance(self.harness, str):
            from .harnesses import HARNESSES

            if self.harness not in HARNESSES:
                raise ValueError(
                    f"Unknown harness {self.harness!r}. Choose from: {', '.join(HARNESSES)}, "
                    "or give an async function (model, instruction, tools)"
                )

    async def act(self, tools, text) -> tuple[Any, str | None]:
        """What it said, and why it failed. Raises if a harness cannot run."""
        if self.agent is None:
            from .harnesses import HARNESSES

            harness = HARNESSES.get(self.harness, self.harness)
            return await harness(self.model, text, tools), None
        try:
            return await self.agent(tools, text), None
        except EpisodeOver:
            return None, None
        except asyncio.CancelledError as error:
            if asyncio.current_task().cancelling():  # it is meant for all of us
                raise
            return None, _said(error)
        except Exception as error:
            return None, _said(error)


def _said(error) -> str:
    return f"{type(error).__name__}: {error}"


async def unroll(
    env: Env,
    *,
    agent: Callable | None = None,
    model: str | None = None,
    harness: Callable | str | None = None,
    tools: Callable | Iterable[Callable] = (),
    start: Mapping | None = None,
    realtime: bool = True,
    max_calls: int = MAX_CALLS,
    provider=None,
    queue=None,
    config=None,
    on=None,
    log=None,
) -> dict:
    """Run one trial of an agent, and return its verdict, its calls and its motions.

    Give ``agent``, an async function ``(tools, instruction)``, or ``model`` and ``harness``
    together. A harness is an async function ``(model, instruction, tools)``, or the name of
    one in ``vuer_lab.harnesses``. ``tools`` are ``setup`` functions that add to what the
    environment offers. ``realtime`` says whether simulated time goes on while the agent
    thinks. ``start``, ``provider``, ``queue``, ``config`` and ``log`` are as in ``vuer_lab.unroll``.
    """
    provider = placement(provider, queue=queue, config=config, on=on)
    who = _Who(agent, model, harness, _several(tools))
    ((trial, curves),) = await _trials(
        env, who, [start], provider, realtime, max_calls, 1, queue=queue
    )
    if trial["verdict"] == "unknown" and "error" in trial:
        raise RuntimeError(f"The trial broke and has no result: {trial['error']}")
    if log is not None:
        from .dash import log_trial

        log_trial(log, trial, curves)
    return trial


async def evaluate(
    env: Env,
    *,
    starts: Iterable[Mapping],
    agent: Callable | None = None,
    model: str | None = None,
    harness: Callable | str | None = None,
    tools: Callable | Iterable[Callable] = (),
    realtime: bool = True,
    max_calls: int = MAX_CALLS,
    at_once: int = 1,
    provider=None,
    queue=None,
    config=None,
    on=None,
    log=None,
    dash: str | None = None,
) -> list[dict]:
    """Run one trial for each start, ``at_once`` of them at the same time.

    A trial whose harness, tool or simulator broke has the verdict ``unknown`` and an
    ``error``, and the others go on. ``unroll`` raises instead.

    With ``provider``, ``queue`` or ``config``, each start is a separate remote run. The worker
    pool determines the concurrency.

    The rest is as in ``unroll`` here, and ``log`` and ``dash`` as in ``vuer_lab.evaluate``.
    """
    provider = placement(provider, queue=queue, config=config, on=on)
    starts = list(starts)
    if not starts:
        raise ValueError("Give at least one start")
    if at_once < 1:
        raise ValueError("at_once must be at least 1")
    who = _Who(agent, model, harness, _several(tools))
    done = await _trials(
        env, who, starts, provider, realtime, max_calls, at_once, queue=queue
    )
    return keep(env, done, log, dash)


def _several(tools):
    return (tools,) if callable(tools) else tuple(tools)


async def _trials(env, who, starts, on, *rest, queue=None):
    starts = [dict(start or {}) for start in starts]
    if on is None:
        return await trials(env, who, starts, *rest)
    from .compute import run_there

    return await run_there(on, trials, env, who, starts, *rest, queue=queue)


async def trials(env: Env, who, starts, realtime, max_calls, at_once) -> list[tuple]:
    """Run them in this process: a trial and its curves for each start."""
    setups = list(who.tools)
    if (file := tools_file(env)) is not None:
        setups.insert(0, load_module(file).setup)
    if not setups:
        raise ValueError(
            f"{env.source} has no tools.py for its environment. Give tools="
        )
    done, left = [None] * len(starts), deque(enumerate(starts))

    async def work():
        # Each worker has a thread, and a simulator that belongs to it.
        with ThreadPoolExecutor(1, thread_name_prefix="simulation") as thread:
            while left:
                async with _opened(env, thread) as opened:
                    while left:
                        index, start = left.popleft()
                        episode = AgenticEnv(
                            opened,
                            env.folder,
                            realtime=realtime,
                            max_calls=max_calls,
                            thread=thread,
                        )
                        done[index] = await _trial(
                            env, episode, who, setups, start, realtime
                        )
                        if episode.fault is not None:
                            break  # the next one gets a new simulator

    workers = [asyncio.create_task(work()) for _ in range(min(at_once, len(starts)))]
    try:
        await asyncio.gather(*workers)
    finally:
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
    return done


@contextlib.asynccontextmanager
async def _opened(env, thread):
    opening = thread.submit(env.open)

    def close():
        if opening.exception() is None:
            opening.result().close()

    try:
        yield await asyncio.wrap_future(opening)
    finally:
        # Also if nobody waited until it was open.
        if not opening.cancelled():
            await asyncio.wrap_future(thread.submit(close))


async def _trial(env, episode, who, setups, start, realtime):
    """One trial and its curves. If a harness, a tool or the simulator broke, the trial has
    no result: the verdict is unknown, and ``error`` says why."""
    seed, options = split(env, start)
    try:
        await episode.reset(seed, options, setups)
        said = None
        try:
            said, error = await who.act(episode.tools, episode.instruction)
            if episode.fault is not None:
                raise episode.fault
            result = await episode.finish(error)
        except Exception as broken:
            result = {"success": None, "length": episode.steps, "error": _where(broken)}
        trial = {"start": start, **describe(episode._opened, result)}
        trial |= {
            "realtime": realtime,
            "calls": episode.calls,
            "events": episode.events,
        }
        trial |= {} if said is None else {"agent": said}
        return trial, curves_of(episode._opened)
    finally:
        await episode.leave()


def _where(error) -> str:
    """The error, and the line that raised it, for whoever wrote the tool."""
    at = traceback.extract_tb(error.__traceback__)[-1]
    return f"{_said(error)} ({Path(at.filename).name}, line {at.lineno})"
