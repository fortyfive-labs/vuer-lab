{/* Hand-written page. */}

# unroll and agentic.unroll

This page needs `vuer-lab` 0.7.0 and version 21 of Coffee Pick. In versions 19 and 20 of Coffee Pick, a tool returns before the robot is done, unless you pass `wait=True`.

`unroll` runs one trial and `evaluate` runs one for each start. Both exist twice: for a policy, and for an agent. Env, starts and verdict are the same.

## Install

You need the command `dl` with a login, and the packages that the bundle lists:

```sh
dl bundle pull fortyfive/coffee-pick@21 -o coffee
uv venv --python 3.12
uv pip install -r coffee/requirements.txt "vuer-lab[agentic]"
```

If a package is missing later, the error names it and the file that lists it.

## With a policy

The policy gets one observation and gives one action, at every step.

```python
from vuer_lab import Env, Policy, evaluate, unroll

env = Env.load("fortyfive/coffee-pick@21")
policy = Policy.load("fortyfive/coffee-pick@21")

# one trial
trial = unroll(env, policy, {"mug_offset": 0.12})
print(trial["verdict"], trial["reason"])

# many starts
starts = [{"mug_offset": 0.0}, {"mug_offset": 0.12}]
for trial in evaluate(env, policy, starts):
    print(trial["start"], trial["verdict"], trial["reason"])
```

`Policy.load` also takes a Python file with a class `Policy`, `"nop"`, or the `ws://` address of a policy that runs elsewhere.

## With an agent

An agent gets the task as text and calls a tool when it wants to. It is an async function. So are `agentic.unroll` and `agentic.evaluate`.

### Start simple

`await` a tool, and it returns when the robot is done. This runs on your own computer.

```python
import asyncio

from vuer_lab import Env, agentic

env = Env.load("fortyfive/coffee-pick@21")


async def serve(tools, instruction):
    for skill in ("milk", "sugar", "stir"):
        await tools.RunSkill(skill_id=skill)

    seen = await tools.Observe()
    if seen["things"]["mug"]["xyz"][0] > 0.60:
        await tools.RunSkill(skill_id="withdraw")
        return

    # The mug is in the way. Go up instead.
    x, y, z = seen["tool_xyz"]
    await tools.MoveArm(target_xyz=[x - 0.03, y, z + 0.04])
    await tools.MoveArm(target_xyz=[x - 0.03, y, 0.40])


trial = asyncio.run(agentic.unroll(env, agent=serve, start={"mug_offset": 0.0}))
print(trial["verdict"], len(trial["calls"]))
```

### Act while the robot moves

Use plain asyncio. Put the call in a task, and look while the robot moves. If you cancel the task, the robot stops.

```python
import asyncio

from vuer_lab import Env, agentic

env = Env.load("fortyfive/coffee-pick@21")


async def careful(tools, instruction):
    for skill in ("milk", "sugar", "stir"):
        await tools.RunSkill(skill_id=skill)

    leaving = asyncio.create_task(tools.RunSkill(skill_id="withdraw"))
    while not leaving.done():
        seen = await tools.Observe()
        if seen["things"]["mug"]["lean_deg"] > 1:  # the hand touched it
            leaving.cancel()
            x, y, _ = seen["tool_xyz"]
            await tools.MoveArm(target_xyz=[x, y, 0.40])
        await asyncio.sleep(0.1)


trial = asyncio.run(agentic.unroll(env, agent=careful, start={"mug_offset": 0.0}))
print(trial["verdict"], len(trial["calls"]))
```

- A newer motion takes the place of one that is still running.
- Simulated time goes on while the agent thinks or sleeps. Pass `realtime=False` to let it stand still, for example to compare agents without their speed. Then `asyncio.sleep` is no time for the robot, so wait for events instead.

### Wait for events

Events tell the agent what happens, so it does not have to look again and again. With `wait=False`, a tool returns at once with an `execution_id`, and the robot goes on. This is also how a model acts while the robot moves, because it has no asyncio.

```python
import asyncio

from vuer_lab import Env, agentic

env = Env.load("fortyfive/coffee-pick@21")


async def watch(tools, instruction):
    for skill in ("milk", "sugar", "stir"):
        await tools.RunSkill(skill_id=skill)

    news = await tools.Subscribe(source_ids=["mug", "withdraw"])
    motion = await tools.RunSkill(skill_id="withdraw", wait=False)
    heard = await tools.WaitForEvents(subscription_id=news)

    if heard["events"][0]["source_id"] == "mug":  # the hand touched it
        await tools.CancelExecution(execution_id=motion["execution_id"])
        x, y, _ = (await tools.Observe())["tool_xyz"]
        await tools.MoveArm(target_xyz=[x, y, 0.40])


starts = [{"mug_offset": 0.0}, {"mug_offset": 0.12}]
trials = asyncio.run(
    agentic.evaluate(env, agent=watch, starts=starts, at_once=2)
)
for trial in trials:
    print(trial["start"], trial["verdict"], len(trial["calls"]))
```

### With a model and a harness

A harness is the program that runs a model in a tool-calling loop. Install `vuer-lab[agentic]` and log in to Claude Code first.

```python
import asyncio

from vuer_lab import Env, agentic

env = Env.load("fortyfive/coffee-pick@21")
trial = asyncio.run(
    agentic.unroll(
        env,
        model="claude-sonnet-5-6",
        harness="claude-code",
        start={"mug_offset": 0.0},
        realtime=False,
    )
)
print(trial["verdict"], len(trial["calls"]), trial["agent"]["said"])
```

For another harness, pass an async function `(model, instruction, tools)`. Give either `agent`, or `model` and `harness` together. Anything else is an error.

## Tools

Tools come from two places, and both use the same form: a function `setup(ctx)` that returns async functions by name.

- **The environment** brings what its robot can do, in a `tools.py` next to its `env.py`.
- **The harness** or you add more with `tools=`.

```python
from vuer_lab.agentic import ToolError


def setup(ctx):
    def hold(seconds):  # a motion gives one action for each step
        for _ in range(round(seconds / ctx.step_s)):
            yield ctx.action

    async def Hold(*, seconds: float, wait: bool = True) -> dict:
        """Keep the last command for some seconds."""
        if ctx.action is None:
            raise ToolError("Nothing has moved yet")
        return await ctx.start(hold(seconds), name="Hold", wait=wait)

    return {"Hold": Hold}
```

`ctx` has `observation`, `action`, `action_space`, `time_s`, `step_s`, `instruction` and `folder`. It starts a motion with `start`, sends an event with `emit`, and calls a function after each step with `every_step`. A tool sees only what a policy may see.

**A tool can also answer with a picture.** Put an `Image` in the answer. A model sees it after the text, and the trial keeps it in `calls`, with its PNG file in `.png`.

```python
from vuer_lab.agentic import Image


def setup(ctx):
    async def Look() -> dict:
        """A picture of the table."""
        pixels = await ctx.render()  # height x width x 3 bytes
        return {"time_s": ctx.time_s, "picture": Image(pixels)}

    return {"Look": Look}
```

`ctx.render(...)` calls `render(...)` of the scene, so it works where the environment has one. The time that the computer needs for the picture does not count as thinking. To write a trial as JSON, use `json.dumps(trial, default=str)`: each picture becomes its name, such as `image-3.png`.

Every environment with tools also has these five:

| Tool | What it does |
| --- | --- |
| `WaitForEvents` | lets the robot go on until something happens |
| `Subscribe`, `Unsubscribe` | choose events by type or by source |
| `GetExecution` | says whether a motion runs, succeeded, failed or was cancelled |
| `CancelExecution` | stops a motion, and the robot holds its last command |

## On other compute

All four functions take `on`, a run config or a YAML file with one. Each start becomes a run of its own, and they go on at the same time.

```python
from dreamlake.lakeshore import RunConfig
from vuer_lab import Env, Policy, evaluate

env = Env.load("fortyfive/coffee-pick@21")
policy = Policy.load("fortyfive/coffee-pick@21")
starts = [{"mug_offset": 0.0}, {"mug_offset": 0.12}]

large = RunConfig(
    compute="my-team/my-cluster",  # your own compute
    resources={"cpu": 4, "memory": "16GiB", "gpu": 1},
    timeout_s=600,
)
for trial in evaluate(env, policy, starts, on=large):
    print(trial["start"], trial["verdict"])
```

The run config says which machine. The bundle says which packages, in its `requirements.txt`. This needs `vuer-lab[hosted]`.

## Logs

All four functions take `log`, the run of an open experiment. Without it, nothing is sent.

```python
from dreamlake import Experiment
from vuer_lab import Env, Policy, unroll

env = Env.load("fortyfive/coffee-pick@21")
policy = Policy.load("fortyfive/coffee-pick@21")
with Experiment("my-team/my-project/first-try", dash_url=True).run as run:
    unroll(env, policy, {"mug_offset": 0.12}, log=run)
```

- `dash_url=True` sends the run to DreamLake. Without it, `Experiment` only writes to the folder `.dreamlake` here.
- `unroll` logs the curves of the score and the verdict.
- `agentic.unroll` also logs every tool call with its answer, and keeps the pictures in the folder `images`.
- `evaluate` logs one row for each start. With `dash="my-team/my-project"`, each start gets a run of its own.

`unroll` can also keep the motion: `record="trial-01"` writes a recording to a new folder. This works for MuJoCo scenes whose actions are joint positions.

## What comes back

| Key | What it is |
| --- | --- |
| `verdict` | `passed` or `failed`, by the same rule for policies and agents, or `unknown` |
| `reason` | why it failed |
| `start`, `length`, `time_s` | the start, the steps and the simulated seconds |
| `results` | the numbers that the score wrote |
| `error` | what broke in the policy or the agent, if something did |
| `realtime` | agents only: whether time went on while the agent was thinking |
| `calls` | agents only: every tool call with its arguments, its answer and its times |
| `events` | agents only: everything that was reported |
| `agent` | agents only: what the agent or the harness returned |

If a harness, a tool or the simulator breaks, the trial has no result. `agentic.unroll` raises an error then. In `agentic.evaluate` the verdict of that trial is `unknown`, and the others go on.

## Limits

- An agent and its tools run in the same process as the score, so run only agents you trust. For a policy you do not trust, use [`dl bundle run`](https://cli.dreamlake.ai/bundles/evaluate).
- Tools answer with text and numbers, not with images.
- `harness="claude-code"` needs the command `claude` and its login on the machine that runs the trial, so with `on=` that machine has to have both.
