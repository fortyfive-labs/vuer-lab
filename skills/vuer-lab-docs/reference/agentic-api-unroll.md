{/* Hand-written page. */}

# unroll and agentic.unroll

**API preview.** This API is proposed and not in any `vuer-lab` release yet. Versions 0.3.0 and 0.4.0 have a different `vuer_lab.unroll`, which takes a bundle folder.

## Normal

The policy gets one observation and gives one action, at every step.

```python
from vuer_lab import Env, Policy, evaluate, unroll  # proposed

env = Env.load("fortyfive/coffee-pick@16")
policy = Policy.load("fortyfive/coffee-pick@16")

# one trial
trial = unroll(env, policy, {"mug_offset": 0.0})
print(trial["verdict"], trial["reason"])

# many starts
starts = [{"mug_offset": 0.0}, {"mug_offset": 0.12}]
evaluate(env, policy, starts)
```

The same work on your team's compute:

```python
from dreamlake.lakeshore import RunConfig

large = RunConfig(
    compute="my-team/my-cluster",  # your own compute
    resources={"cpu": 8, "memory": "16GiB", "gpu": 1},
    timeout_s=600,
)
evaluate(env, policy, starts, on=large)
```

## Agentic

The same `env` and `starts`. The agent gets the task as text, and calls a tool when it wants to.

```python
from vuer_lab import agentic  # proposed

tools = agentic.Tools.load("fortyfive/coffee-pick@16")
```

Pass either `agent`, or `model` and `harness` together; anything else is an error.

### With an agent

An agent is a complete thing that decides which tool to call. Here it is a program:

```python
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


trial = agentic.unroll(
    env, agent=serve, tools=tools, start={"mug_offset": 0.0}
)
print(trial["verdict"], len(trial["calls"]))

agentic.evaluate(env, agent=serve, tools=tools, starts=starts)
```

### With a model and a harness

A harness is the program that runs a model in a tool-calling loop, such as Claude Code or Codex. The harness names here are examples, not a fixed list.

```python
trial = agentic.unroll(
    env,
    model="claude-sonnet-5-6",
    harness="claude-code",  # example name
    tools=tools,
    start={"mug_offset": 0.0},
)
print(trial["verdict"], len(trial["calls"]))

agentic.evaluate(
    env,
    model="claude-sonnet-5-6",
    harness="claude-code",  # example name
    tools=tools,
    starts=starts,
)
```

We ran every example on this page with a prototype of this API and Coffee Pick, with `claude-code` as the harness.

## What comes back

- `trial["verdict"]`: `passed` or `failed`. Both ways do the same task, judged by the same rule.
- `trial["reason"]`: why the trial got that verdict.
- `trial["calls"]`: the tool calls that the agent made (agentic only).
