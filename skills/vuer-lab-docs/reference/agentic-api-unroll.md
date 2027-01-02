{/* Hand-written page. */}

# unroll and agentic.unroll

This page uses `vuer-lab` 0.8.2 and version 22 of Coffee Pick.

`unroll` runs one trial and `evaluate` runs one for each start. Both exist twice: for a policy, and for an agent. Env, starts and verdict are the same.

## Install

You need Linux, the command `dl` with a login, and the packages that the bundle lists:

```sh
dl bundle pull fortyfive/coffee-pick@22 -o coffee
uv venv --python 3.12
# Coffee Pick 22 pins the previous Vuer Lab. Keep its simulator dependencies.
grep -v '^vuer-lab==' coffee/requirements.txt > coffee-requirements.txt
uv pip install -r coffee-requirements.txt 'vuer-lab[agentic,hosted]==0.8.2'
source .venv/bin/activate
```

A graphics card is faster, but you do not need one. Without it, install the drivers that do its work on the processor. On Ubuntu or Debian:

```sh
sudo apt install mesa-vulkan-drivers libegl1 libgl1
```

If a package is missing later, the error names it and the file that lists it.

## First try

A robot pours milk into a cup of coffee. Then the agent takes a picture.

```python
import asyncio
from pathlib import Path

from vuer_lab import Env, agentic

env = Env.load("fortyfive/coffee-pick@22", task="milk")


async def pour(tools, instruction):
    await tools.RunSkill(skill_id="milk")
    return await tools.Observe(modalities=["rgb"])


trial = asyncio.run(agentic.unroll(env, agent=pour))
print(trial["verdict"], round(trial["results"]["milk_in_mug_ml"]), "ml")
Path("milk.png").write_bytes(trial["agent"]["rgb"].png)
```

```text
passed 44 ml
```

![The pitcher is back beside the plate, and the glass mug holds coffee with milk.](https://vuer-lab.dreamlake.ai/examples/coffee-milk.jpg)

This took 12 seconds with a graphics card, 30 seconds on 8 processor cores and 52 seconds on 4. The first time, the bundle is downloaded too.

The task `milk` is only the first part. The rest of this page uses `serve`, the whole cup with sugar and stirring. Without a graphics card, one trial of it takes 2 to 3 minutes.

## With a policy

The policy gets one observation and gives one action, at every step.

```python
from vuer_lab import Env, Policy, evaluate, unroll

env = Env.load("fortyfive/coffee-pick@22", task="serve")
policy = Policy.load("fortyfive/coffee-pick@22")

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

env = Env.load("fortyfive/coffee-pick@22", task="serve")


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

env = Env.load("fortyfive/coffee-pick@22", task="serve")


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

env = Env.load("fortyfive/coffee-pick@22", task="serve")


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

env = Env.load("fortyfive/coffee-pick@22", task="serve")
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

## Run the episode on a worker

The bundle supplies the task, expert and dependencies. Choose **either** a connection
with `provider=` **or** a queue with `queue=`. Pass resource settings separately with
`config=`. The worker runs the loop, so observations and actions stay there.

This example uses the default queue of a specific connection. Replace
`my-team/my-cluster` with a connection you can use.

```python
# remote_episode.py
from dreamlake.lakeshore import RunConfig
from vuer_lab import Env, Policy, unroll

env = Env.load("fortyfive/coffee-pick@22", task="serve")
policy = Policy.load("fortyfive/coffee-pick@22", name="expert")
cfg = RunConfig(resources={"cpu": 4, "memory": "16GiB"}, timeout_s=600)
trial = unroll(
    env, policy, start={"mug_offset": 0.12},
    provider="my-team/my-cluster", config=cfg,
)
print(trial["verdict"])
```

### Choose just a queue

If `dl lakeshore status` shows the right connection, leave out `provider=`.
Each start in this sweep becomes a separate run on that connection. Save the
resource settings separately so you can reuse them for a different queue.

```yaml
# worker.yaml
resources: {cpu: 4, memory: 16GiB}
timeout_s: 600
```

```python
# sweep.py
from vuer_lab import Env, Policy, evaluate

env = Env.load("fortyfive/coffee-pick@22", task="serve")
policy = Policy.load("fortyfive/coffee-pick@22", name="expert")
starts = [{"mug_offset": 0.0}, {"mug_offset": 0.12}]
for trial in evaluate(env, policy, starts, queue="default", config="worker.yaml"):
    print(trial["start"], trial["verdict"])
```

### Run an agent on the worker

The agent, its tools and the simulator run together. Each `await` below waits for
one motion to finish. Use `agentic.evaluate` with `starts=` for several trials.

```python
# remote_agent.py
import asyncio
from vuer_lab import Env, agentic

env = Env.load("fortyfive/coffee-pick@22", task="milk")

async def pour(tools, instruction):
    await tools.RunSkill(skill_id="milk")

trial = asyncio.run(agentic.unroll(
    env, agent=pour, queue="default", config="worker.yaml",
))
print(trial["verdict"], round(trial["results"]["milk_in_mug_ml"]), "ml")
```

The same rules apply to all four calls.

- Omit all placement options to run locally. Setting any of them selects remote execution.
- `provider="namespace/connection"` uses that connection’s default queue.
- `queue="batch"` uses the named queue on the selected connection. Set `compute` in the config to choose a different connection for this call.
- Combining `queue=` with `provider=` or its alias `on=` raises a ValueError before submission. To migrate a call that used both, move the connection into `RunConfig(compute="namespace/connection")` and keep `queue=`.
- `config=` accepts a RunConfig, mapping or YAML path. YAML supports `compute`, `resources`, `timeout_s` and `priority`. If you set both `compute` and `provider=`, they must agree.
- Older `provider=cfg` and `on=cfg` calls still work. Supply the config once. Choose one spelling for the provider.

## Serve a bundle policy on a different host

To keep the simulator local, start the expert on a trusted host with the same
dependencies. Set the same secret `VUER_ENV_TOKEN` on both machines. On the server,
set `PRIVATE_BIND` to its private interface and `CERT` and `KEY` to absolute TLS
certificate and key paths. This expert needs its Python code directory and a recipe.

```bash
# serve_expert.sh
dl bundle pull 'fortyfive/coffee-pick@22#expert' -o coffee-expert
cd coffee-expert
PYTHONPATH="$PWD/wrappers/python" vuer-lab act experts/serve/expert.py \
  --input recipe=model/recipe.json --host "$PRIVATE_BIND" --port 8768 \
  --cert "$CERT" --key "$KEY"
```

Set `EXPERT_URI` to a trusted address such as `wss://expert.example.org:8768`.
The client connects to the running service when the trial starts. Every step sends
an observation to the expert and receives one action. The server handles one trial
at a time. Stop it with Ctrl-C after the last trial.

```python
# local_sim.py
import os
from vuer_lab import Env, Policy, unroll

env = Env.load("fortyfive/coffee-pick@22", task="serve")
policy = Policy.load(os.environ["EXPERT_URI"])
trial = unroll(env, policy, start={"mug_offset": 0.12})
print(trial["verdict"], trial["length"])
```

## Logs

All four functions take `log`, the run of an open experiment. Without it, nothing is sent.

```python
from dreamlake import Experiment
from vuer_lab import Env, Policy, unroll

env = Env.load("fortyfive/coffee-pick@22", task="serve")
policy = Policy.load("fortyfive/coffee-pick@22")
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
- `harness="claude-code"` needs the command `claude` and its login on the machine that runs the trial, so with `provider=` that machine has to have both.
