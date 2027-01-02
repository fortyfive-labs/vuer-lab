# vuer-lab

Train and evaluate policies against a local `vuer-env` provider or a remote
environment service. Training parameters and sweeps use `params-proto`.

Install Vuer Lab from PyPI. Its dependencies include Vuer Env.

```sh
python -m pip install vuer-lab            # tasks, evaluation, serving, recording
python -m pip install 'vuer-lab[train]'   # also training, and running a trained policy.pt
```

Only `train` installs PyTorch. Up to version 0.2.5 it was always installed. When you upgrade, add
`[train]` if you train, or if your policy file imports `torch`: without it, every episode of such a
policy fails with `policy_error`.

To install both packages from source, run `uv pip install . './packages/vuer-lab[train]'` from the
repository root.

To learn from demonstrations instead of rewards, see the standalone
[YAM pick-and-place example](https://github.com/fortyfive-labs/vuer-env/tree/main/examples/yam-pick-place).

## Run a policy or an agent from Python

`unroll` runs one trial and `evaluate` runs one for each start. The task comes from a published
bundle, or from a folder with one.

```python
from vuer_lab import Env, Policy, evaluate, unroll

env = Env.load("fortyfive/coffee-pick@21")
policy = Policy.load("fortyfive/coffee-pick@21")

trial = unroll(env, policy, {"mug_offset": 0.12})
print(trial["verdict"], trial["reason"])

evaluate(env, policy, [{"mug_offset": 0.0}, {"mug_offset": 0.12}])
```

`vuer_lab.agentic` has the same two functions for an agent that calls tools. They are async:

```python
import asyncio

from vuer_lab import agentic


async def agent(tools, instruction):
    await tools.RunSkill(skill_id="milk")


trial = asyncio.run(agentic.unroll(env, agent=agent))
```

- Both can run on other compute (`provider="namespace/connection"`, `queue="default"`, `config=cfg`) and log to an open experiment (`log=`).
- [unroll and agentic.unroll](https://vuer-lab.dreamlake.ai/agentic-api/unroll) has more
  examples, the tools, and how to add your own.
- `Policy.load` also takes your own `policy.py`, and the `policy.pt` of `vuer-lab train`.
- To score a policy that you do not trust, [evaluate it on a task](#evaluate-a-policy-on-a-task).

## Read a recorded joint by name

Use the same signal name across runs, even when the simulator lists the joints in a different order. Save the bindings in the episode metadata. Each recorded vector supplies its own order.

```python
import numpy as np
from vuer_lab.signals import joint_signals, read_signals, recording_signals

hand = "robots.rizon.hand"
measured = joint_signals(hand, "q", ["right_1", "left_1"], role="measured", unit="rad")
columns = {"q": np.array([[0.1, 0.4], [0.2, 0.5]])}
signals = recording_signals(columns, measured)
left = read_signals(columns, signals, hand + ".joints.left_1")
print(left[hand + ".joints.left_1.position.measured"][:, 0])  # [0.4 0.5]
```

`read_signals` returns views with shape `[samples, components]`. A prefix ends at a dot boundary, so `left_1` never selects `left_10`. Use `role="target"` for a joint setpoint. See [Name signals in a recording](https://vuer-lab.dreamlake.ai/composition/robots-and-policies#name-signals-in-a-recording) for link poses, units and a save and load example.

For a new recording, pass each group of bindings separately to `recording_signals(columns, measured, targets)`. It checks the actual array widths and rejects missing or duplicate components. Use `read_signals` directly for a partial mapping from an older run. You can also run `python -m vuer_lab.check_signals --help` to check a saved manifest or export a name map for a numeric MCAP.

## Load an independently released Python policy

Use a trusted release record to pin the SHA-256 digest of `manifest.json`.
Supply the environment's own provider description and its kinematics object.
The loader checks the package before importing Python. It runs trusted code in
the current process with your privileges.

```python
from vuer_lab.policy_package import load_policy

def open_expert(directory, manifest_sha256, provider, kinematics):
    return load_policy(
        directory,
        digest=manifest_sha256,
        provider=provider,
        kinematics=kinematics,
    )
```

A flat `policy-package/1` directory contains `manifest.json` and at least
`policy.py`, `params.json`, `requirements.lock` and `smoke.json`. Set the
manifest's `entry` to `policy.py:load_policy`. Declare `requires.interface`
and any required provider fields. Map each payload filename to its SHA-256
hex digest in `files_sha256`. An optional `python` field pins the major and
minor version, for example `"3.11"`.

Install dependencies separately. The factory `load_policy(root, *, kinematics)`
receives a temporary directory of verified files and an object with callable
`pose` and `solve` methods. Read assets before returning the policy. The
directory is removed when the factory returns. For checks without executing
the policy, use `vuer_lab.compatibility.verify_package(directory, digest=manifest_sha256, provider=provider)`.

## Train a policy with PPO

This needs `vuer-lab[train]`. Supply one of three targets in `run.json`:

- a registered environment ID, to run the simulation in the training process;
- `shm:///path/to/socket`, to reach a simulation in another process or
  container on the same machine through shared memory;
- a `ws://` or `wss://` URL, to reach a simulation on another machine.

Local training can run several independent environments in one process. A
shared-memory target opens one simulation per environment, up to the server's
`--max-clients`. A remote URL identifies one simulation environment. Set
`VUER_ENV_TOKEN` or `DL_ENV_TOKEN` on the machine running `vuer-lab` to
authenticate a remote connection, or a shared-memory one when its server
requires a token. If you set `VUER_ENV_URI` or `DL_ENV_URI`, the target must
match that URI to use the token. For either setting, the first nonempty
`VUER_ENV_` value takes precedence. If the two prefixes name different URIs,
each token is used only with its own URI.

```json
{
  "target": "wss://simulation.example.com/env",
  "seed": 7,
  "num_envs": 1,
  "learning_rate": 0.0003,
  "experiment": "baseline"
}
```

```sh
vuer-lab envs
vuer-lab train run.json
vuer-lab play "runs/baseline/env/seed-7/<id>/policy.pt" --steps 1000
```

`play --steps` sums rewards over a fixed step budget. To compare policies, run
complete episodes on the same held-out seeds instead; see
[Evaluating complete episodes](#evaluating-complete-episodes).

By default, local runs live under `runs/<experiment>/<environment>/seed-<seed>/<id>`.
Each launch creates a fresh ID. Set `run_suffix` to `""` for a baseline whose
path ends at `seed-<seed>`.
The CLI mirrors the config path under `experiments/` unless the config sets
`experiment`. For example, `experiments/locomotion/flat.json` maps to
`locomotion/flat`. Configs elsewhere use their filename stem. Set `output`
to select an explicit directory for a single run.

To sweep, write axes such as `{"seed": [100, 200], "learning_rate": [0.0003, 0.001]}`
to `axes.json`. The swept settings form folders above the seed, such as
`baseline/cartpole-balance-v0/learning-rate-0.0003/seed-100/<id>`.

```sh
vuer-lab sweep run.json axes.json > plan.jsonl
vuer-lab launch plan.jsonl
```

`launch` and `sweep --run` train each trial in its own process, so a crash,
including a simulator segfault or an out-of-memory kill, ends only that trial.
Trials run one at a time unless you set `--jobs N`. Before raising N, check how
many clients the simulation accepts: a `ws://` or `shm://` server takes one
unless it was started with a higher `--max-clients`, and each shared-memory
trial uses `num_envs` of them. Local trials share the machine's memory and GPU.

```sh
vuer-lab launch plan.jsonl --jobs 4
vuer-lab launch plan.jsonl --rerun-failed
```

- Standard output has one checkpoint path per successful trial, in the order
  they finish. Progress and a summary go to standard error. The exit code is 0
  if every trial succeeded, 1 if any did not, and 128 plus the signal number
  after an interrupt (130 for Ctrl-C).
- `plan.results.jsonl`, beside the plan, gets one JSON line when a trial starts
  and one when it ends. Each has the status, output and log paths, exit code or
  signal, error, and duration. The last line for a trial is its current state.
  Use `--results` to put the file elsewhere.
- Each trial's output is saved in `<output>.log`, next to its run directory.
  Values of environment variables whose names end in `TOKEN`, `SECRET`,
  `PASSWORD`, `API_KEY`, or `ACCESS_KEY` are replaced with `[redacted]`.
- `--rerun-failed` runs every trial whose latest status is not `succeeded`,
  including interrupted ones. It recognizes a trial by its line in the plan, so
  keep the plan unchanged. Retries never reuse a run directory: they get a
  fresh ID, or an added suffix when the plan sets a fixed path that was used.
- Ctrl-C lets running trials close for up to 10 seconds, then kills them. Press
  it again to kill them at once.

`sweep --run` saves its plan beside the runs. If any trial does not succeed, it
prints the `launch --rerun-failed` command for that plan. Repeat `--bundle` and
`--task` when you retry. Launching trials needs a POSIX system such as Linux.

The saved plan contains the resolved local and Dash locations for every trial.
One launcher can consume plans from different experiments. An experiment
entrypoint can build its own plan with `sweep(config, axes, source=__file__)`
or start a single run with `configured(config, source=__file__)`.

The runner includes a native PPO algorithm and accepts an alternate on-policy optimizer. Environments can expose Box or Discrete actions, or
dictionaries of continuous Box actions. Observations are flattened before being
passed to the policy. Runs save the resolved parameters and trained policy locally.

## Depth cameras

[Keep depth consistent across capture and replay](../../docs/pages/depth-camera.md). Compare the five Unity encodings and check which measurement your policy receives.

## Evaluating complete episodes

```sh
vuer-lab play policy.pt --target my/task-v0 --seeds 100,101,102 --output report.json
vuer-lab play policy.pt --target my/task-v0 --seed 100 --episodes 50 --max-episode-steps 500
```

Each seed resets the environment and runs one episode with the policy's
deterministic actions, until the environment terminates or truncates it. An
episode that reaches the step cap first (1000 by default) is marked
`step_capped`. The report lists the return, length, ending and success of every
seed under `results`, and the aggregates under `summary`. Return and length
statistics include step-capped episodes, so compare policies with the same seeds
and cap, and check the `step_capped` count. `return_std` is the population
standard deviation.

Success comes only from the task. In a `ManagerBasedRLEnv`, add a `success` term
to its config. Any other environment sets `info["success"]` to `True` or `False`
on the step that ends the episode. If the key is missing or `None`, or the episode
was step-capped, success is unknown (`null`). `success_rate` covers the
`success_known` episodes and is `null` when there are none. It is never inferred
from the return or from `terminated`.

To run this after training, set `eval_episodes` to a count or `eval_seeds` to an
explicit list, and optionally `eval_max_episode_steps`. A count starts at
`eval_seed`, or at the first seed after the training seeds. Seeds that training
used to reset its environments are rejected. The report is saved as
`evaluation.json`, and to Dash when enabled. `eval_steps` still runs the
fixed-step evaluation, and both can be set.

## Building tasks

`vuer_lab.envs.ManagerBasedRLEnv` assembles named observation, action, reward,
termination, reset, and command terms around a scene factory. The factory
receives a `vuer_lab.scene.SceneCfg` with the model path, physics step,
decimation, episode horizon, and backend-specific settings. Bundle publishers
can declare these settings in a static physics entry. The consuming provider
reads that entry and passes it to the factory when constructing a task.

The CLI can register a task from a materialized bundle. Install the provider
wheel in the same Python environment as Vuer Lab, then pass the local bundle
path when listing environments, training, or playing a policy.

```sh
dl bundle pull 'fortyfive/cartpole-balance@2#balance' -o ./cartpole
uv pip install ./cartpole/wheels/*.whl
vuer-lab --bundle ./cartpole envs
vuer-lab --bundle ./cartpole train run.json
```

In this mode, `run.json` can omit `target` and the runner records the pinned
bundle reference automatically.

## DreamLake Dash

Install logging support from the repository root.

```sh
uv pip install . './packages/vuer-lab[train,dash]'
dl login
```

Set `dash_prefix` to `namespace/project` to use the same experiment,
environment, and seed hierarchy in Dash. For example, a config named
`baseline.json` can write to
`fortyfive/vuer-lab/baseline/cartpole-balance-v0/seed-100/<id>`. You can supply a
qualified run path such as `fortyfive/vuer-lab/bench/native/seed-100`, or supply
its parent `fortyfive/vuer-lab/bench/native` and let Vuer Lab add the seed and ID.
Use `{id}` or `{uuid}` at the end of `dash_prefix` to specify the ID placeholder
explicitly. Reusing a saved plan generates fresh IDs for the runs with generated leaves.
Append a hexadecimal hash after the seed, such as `seed-100/a1b2c3d`, to keep
a separate version of that run. Local output uses the same hash when `output`
is omitted.
Set `dash_root` to record locally.

Dash records resolved training parameters, environment-step curves for PPO
updates and rollout returns, plus the policy checkpoint and a per-run dashboard.
The Compute view shows throughput, seconds per training iteration, and elapsed
time. Set `eval_steps` to record a separate fixed-budget evaluation
of the saved policy. The simulator uses `VUER_ENV_TOKEN` at connection time.
For a bundle-backed run, include the pinned `bundle_ref` and the resolved
`scene_config` in the training JSON to preserve its simulation provenance.

## Resuming a run

A run that crashed, or that finished and needs a larger budget, continues in a
new child run. The parent's files are not changed.

```sh
vuer-lab train run.json --resume "runs/baseline/env/seed-7/<id>/checkpoints/step-2400.train.pt"
```

Pass the parent's own config or its `params.json`. If that config sets `output`,
add `--output <new directory>`. If it sets `run_suffix` to `""` and logs to Dash,
set the suffix to `"{id}"`. From Python, set `resume` in the config.

Every `checkpoint_interval` policy updates (50 by default), a run writes two files:

- `step-<step>.pt` holds the policy only, like `policy.pt`. Use it for `play` and `evaluate`.
- `step-<step>.train.pt` also holds the optimizer with its adaptive learning
  rate, the counters, recent episode statistics and PyTorch random state.
  Only this file can be resumed. One is also written at the last step.

Work after the last checkpoint is lost in a crash. Setting `checkpoint_interval`
to `0` writes neither file, so that run cannot be resumed.

The child continues from the parent's step. `total_steps` is the absolute budget,
including the parent's steps. `params.json` and Dash record the checkpoint's path,
step and SHA-256 under `parent`. Training stops with an error if the checkpoint is
corrupt or incomplete, if the parent already reached the budget, or if the settings
do not match. You always name the checkpoint; Vuer Lab never picks one for you.

A child may change `total_steps`, `checkpoint_interval`, the `eval_*` settings,
`device`, `experiment`, `output`, and the run ID and Dash settings. All other
settings must match, including `seed`, `num_envs`, `learning_rate` and the network.
A `ws://`, `wss://` or `shm://` address may change because a service can move, so
check that it serves the same task: only the spaces are compared.

**Environments restart.** The environment API does not expose simulator state, so
every environment resets on resume and unfinished episodes are dropped. A resumed
run is therefore not generally identical to an uninterrupted one. Environment `i`
resets with a new seed derived from the run seed and the resume step, plus `i`.
This avoids replaying the parent's first episodes, and resuming the same checkpoint
twice uses the same seeds. Moving between CPU and CUDA also changes the random
sequence.

A custom algorithm can be resumed if it implements `state_dict` and
`load_state_dict`. Without them it still trains, but resuming it is an error.

Resume reads local checkpoints only. Finding a parent run in DreamLake Dash is not
supported yet, and training checkpoints are not uploaded there.

## Serving a task

Install the task provider and both packages on the simulation machine. Set
`VUER_ENV_TOKEN` there and start the service with the downloaded task bundle.

```sh
vuer-lab --bundle ./cartpole serve
```

The trainer uses `ws://127.0.0.1:8767` on the same machine or a `wss://` URL
when the service is configured with a certificate and key. The service owns
physics and the task, and returns observations and rewards to the trainer.
Set `VUER_ENV_TOKEN` in the trainer's environment before connecting.

When the trainer runs in another container on the same machine, serve the task
on a Unix socket in a directory that both containers mount. The trainer then
uses `shm:///run/vuer/cartpole.sock` and may set `num_envs` up to
`--max-clients`. `VUER_ENV_TOKEN` is optional in this mode.

```sh
vuer-lab --bundle ./cartpole serve --socket /run/vuer/cartpole.sock --max-clients 4
```

[A task written as text](#open-an-environment-and-pick-a-task-written-as-text) is served the
same way. `--env` names the environment if it is not the task's own:

```sh
vuer-lab --bundle ./yam-tasks --task cube-lift serve
```

Of such a task the client gets what a policy may see: the `actor` observations, whether the
episode is over, and the rewards of `task.py`. The verdict, the ledger, the other observation
groups and the reward that `score.py` writes stay on the server.

### CI and evaluation

Run the runtime unit tests and a short training smoke run on pull requests.
Use a DreamLake CI/CD runner for the full pinned config and seed matrix.
Evaluate saved checkpoints in a separate
step using the fixed held-out reset seeds. Publish the checkpoint, per-seed
evaluation results, and timing alongside the Dash runs. Measure throughput on
the same runner and workload when using it to check for regressions. [DreamLake CI/CD](https://docs.dreamlake.ai/lakeshore/cicd)

## Open an environment and pick a task written as text

One environment can host many tasks. A task is a folder with texts, pictures and a little
code. The robot and the scene stay in the environment.

```text
yam-tasks/
├── bundles.json
├── envs/yam-workbench/env.py   # make_scene(): the robot, scene and resets
└── tasks/
    ├── cube-lift/
    │   ├── instruction.md      # what the robot is told
    │   ├── figures/            # pictures for both texts
    │   ├── verifier.md         # when an attempt passes, in words
    │   ├── score.py            # after every step: writes numbers to the ledger
    │   ├── verifier.py         # once, at the end: reads the ledger, gives the verdict
    │   └── oracles/lift.py     # optional: a policy that solves the task
    └── pick-place/...
```

```python
from pathlib import Path

from vuer_lab.bundles import open_env

with open_env(Path("yam-tasks"), task="cube_lift") as env:
    observation, info = env.reset(seed=0)
    print(env.commands["instruction"])
    ...
    env.end_episode()
    env.select_task({"task": "pick_place"})
    env.reset(seed=0)
```

`open_env` runs Python code from the bundle. Open only bundles you trust.

`bundles.json` needs one short entry for each folder:

```json
{
  "entries": {
    "yam-workbench": { "kind": "env", "uses": ["envs/yam-workbench/"] },
    "cube-lift": {
      "kind": "task",
      "uses": ["tasks/cube-lift/"],
      "deps": { "#yam-workbench": {} }
    }
  }
}
```

The task runs in the environment that its `deps` name.

**The environment** is a folder with `env.py`. It returns the scene and the
robot, and knows no task.

```python
def make_scene():
    scene = YamScene(ROOT)
    return scene, joint_positions(scene.joint_space)
```

A policy file is built from what `policy_inputs` gives and sees the `actor` observations:

```python
robot = joint_positions(scene.joint_space)
robot = replace(robot, policy_inputs=lambda env: {"model": env.scene.model})
```

Here `Policy(model)` gets its own copy of a MuJoCo model. Files, numbers, texts and arrays
work too.

**`score.py`** runs inside the simulation, once at the start and then after every step. It
writes down what happens and judges nothing.

```python
class Score:
    needs = {"cube"}                   # entities the scene must have

    def __init__(self, scene):         # the start, before the policy acts
        self.table_z = scene.entities["cube"].position_m[2]

    def step(self, scene, ledger):     # the same metrics at every step
        cube = scene.entities["cube"]
        ledger.metric("height_m", cube.position_m[2] - self.table_z)
        ledger.metric("grasped", cube.grasped)
        ledger.metric("reward", 1.0 * cube.grasped)
```

The metric called `reward` is the reward for learning. The environment returns it from
`step()`. The policy under test does not see it.

**`verifier.py`** runs once, when the episode is over. It sees the ledger and nothing else.

```python
def verify(ledger):
    grasped, height = ledger["grasped"] > 0, ledger["height_m"]    # one value per step
    if grasped[0]:
        return "not_evaluated", "cube_already_held"   # not a fair start: does not count
    held_s = ledger.longest_s(grasped & (height > 0.10))
    ledger.result("held_s", held_s)                   # one number for the report
    return ("passed", None) if held_s >= 1.0 else ("failed", "not_held_above_table")
```

`verifier.py` can read a file beside it:

```python
from pathlib import Path

import yaml

ANSWERS = yaml.safe_load((Path(__file__).parent / "answers.yaml").read_text())
```

Start the name of such a file or folder with `verifier` or `answer`. Then an agent
[never gets it](#test-a-policy-on-a-task).

Keep limits such as `0.10` in `verifier.py`. Then you can change the rule and judge old runs
again, without the simulation.

A ledger holds one world. To run a batch, open one environment for each world, for example
with `SyncVecEnv`. A scene that steps many worlds at once is not supported, and
`ledger.metric` raises an error if it gets an array.

**Older tasks** have `tests/verifier.py` instead of these two files. It judges during the
simulation, and it still works:

```python
class Verifier:
    requires = {"cube"}         # entities the scene must have

    def validate(self, scene): ...   # can this scene be checked?
    def reset(self, scene): ...      # check and remember the start
    def check(self, scene): ...      # return True once the task is done
    def failed(self, scene): ...     # optional: names of the checks not met, for env.failed
```

| Need | Do |
|---|---|
| Use a task from another checkout | Pass `tasks={"cube_lift": "path/to/cube-lift"}`. |
| Score with files from another folder | Pass `tasks={"cube_lift": load_task(folder, scoring="my-scoring")}`, or `verifier="pinned.py"` for an older task. |
| Add training rewards or a step limit | Add `task.py` with `build(instruction)` that returns a `Task`. |
| Run one env in several simulators | Name a file for each in the env's `backends`. |
| Open it by ID, as in Gym | `register_bundle(root, "cube-lift")` registers it as `cube-lift` for `vuer_env.make`. |

An entry named `cube-lift` has the task ID `cube_lift`.

## Evaluate a policy on a task

```sh
pip install 'vuer-lab[eval]' mujoco
vuer-lab --bundle . --task cube-lift evaluate policy.py --episodes 20 --out runs/1
```

```text
seed 0: passed  held_s=16.34  max_height_m=0.1921
seed 1: failed  not_held_above_table  held_s=0  max_height_m=0
...
19 of 20 fair starts passed
```

Vuer Lab does not install a simulator. `mujoco` is for an environment built on MuJoCo. For another
one, install what its `env.py` imports.

Instead of `policy.py` you can give [the `policy.pt` that you trained](#evaluate-the-policy-you-trained),
or name `nop`, `oracle` or `oracle:NAME`, see [below](#check-a-task-before-you-publish-it). Without `--out` nothing is stored,
except on a DreamLake machine.

`runs/1` then holds:

- `reward.txt`, the share of fair starts that passed
- `ledger/`, every number of every step
- `aggregate.json` and the heatmaps that DreamLake shows

The ledger is a [`dreamlake-eval`](https://pypi.org/project/dreamlake-eval/) record. Only its
owner can open what the run wrote, also afterwards, because it would tell the next policy
about its starts. When the scorer is root in a container, the results go to whoever owns the
folder they are stored in. Make that folder yourself before you mount it: one that Docker
makes belongs to root. After a hard kill the results stay with root. If the simulation
breaks or the run is cancelled, there is no `reward.txt`, because that is not a 0. After a hard
kill (`SIGKILL`) the finished episodes are still in the report, but `reward.txt` says 0.

### Evaluate the policy you trained

Give the `policy.pt` of `vuer-lab train` in place of a policy file. It works for `evaluate`, for
`dl bundle run` and in Python, for `Policy.load`.

```sh
vuer-lab --bundle yam-tasks --task cube-lift evaluate runs/<run>/policy.pt --episodes 20
dl bundle run 'my-team/yam-tasks@15#cube-lift' runs/<run>/policy.pt --episodes 100
```

- **The file says what the policy sees and does.** Both must be exactly as in this task. If they are
  not, nothing is scored, and the message names the difference. That is not a 0.
- **The policy always takes its most likely action**, and runs on the CPU. On your own computer it
  needs `vuer-lab[train]`.
- **Only data is read from the file.** Code in it does not run.

**A model from another tool needs a `policy.py`.** Isaac Lab also exports a `policy.pt`, and RSL-RL
saves `model_*.pt`. These files do not say which observations they expect, or in which order, so you
write that down:

```python
import numpy as np
import torch


class Policy:
    def __init__(self, checkpoint, **_):  # the environment may give more inputs
        self.network = torch.jit.load(checkpoint)  # needs PyTorch 2.15 or older

    def __call__(self, now):
        at = now["positions_m"]
        seen = np.concatenate([now["joints"], at["cube"], at["tray"]])  # the order of training
        with torch.inference_mode():
            return self.network(torch.as_tensor(seen, dtype=torch.float32)[None])[0].numpy()
```

```sh
dl bundle run 'my-team/yam-tasks@15#cube-lift' policy.py --input checkpoint=exported/policy.pt
```

### What a run stores

**What was tested** is stored with every start, in its `context`: the name and the digest of the
policy file, of `score.py` and of `verifier.py`, and under `tested`

| Value | Meaning |
|---|---|
| `files` | One digest over everything the task and its env use, as `uses` in the manifest says, with other bundles, the entries themselves and the `env.py` that ran |
| `task_files`, `scoring_files` | The digest of the task's folder, and of the folder with `score.py` and `verifier.py` |
| `task_from`, `scoring_from` | Where in the bundle these are, or `elsewhere`, or `given` for code that was passed as an object |
| `bundle`, `bundle_hash` | The published version that was pulled with `dl bundle pull`, if there is one |
| `bundle_changed` | The files that are not as published, with the added and the missing ones. `[]` if all are, `null` if it could not be checked |
| `bundle_unchecked` | Other bundles in `.dreamlake/refs` that this version does not list. They count in `files` |
| `inputs`, `max_steps` | The digests of the files given with `--input`, and the step limit |
| `packages` | The versions of `vuer-lab`, `vuer-env` and `mujoco` |

Two runs with the same values used the same files. Caches, runs and virtual environments in the
bundle do not count. A policy on another machine is only known by its address.

**Which starts?** `evaluate` uses the seeds 0 to 19, or as many from 0 up as `--episodes` says,
or the ones you name with `--seed` or `--seeds`. The same starts make two runs easy to compare,
and they are for practice: whoever has the environment can look at them, and a policy can know
them by heart. For a score that says how a policy does on starts it has never seen, draw new
ones for each run:

```python
from vuer_lab.bundles import open_env
from vuer_lab.config import draw_seeds
from vuer_lab.runs import run_evaluation

with open_env("yam-tasks", task="cube_lift") as env:
    run_evaluation(
        env, "policy.py", draw_seeds(20), starts="drawn", name="cube-lift", out="runs/2"
    )
```

The ledger keeps the seed of every start, so you can run it again, and as `starts` where the seeds
are from: `practice` (from 0 up), `given` (`--seed` or `--seeds`) or `drawn`.

**Show it in DreamLake, from your own computer.** This makes the private Source if there is
none. It needs the `dl` command and a login.

```sh
vuer-lab upload runs/1 my-team/my-evaluations
```

**Save the curves to Dash.** Install `vuer-lab[eval,dash]` and add a project:

```sh
vuer-lab --bundle . --task cube-lift evaluate oracle --out runs/2 --dash my-team/my-project
```

Every episode becomes one Dash run, and the ledger keeps its address. Evaluations then shows
**Open in Dash** for that start. The parameters of each run hold the task, the seed, the verdict and
the reason. `evaluation.id` is the same for all runs of one evaluation, and `evaluation.planned` is
how many there should be. If Dash cannot be reached, the score still counts and the
command says which part is missing.

**In a GitHub job on a DreamLake machine** nothing has to be uploaded. The machine finds the
folder after the job, also when the job failed or was stopped:

```yaml
- run: dl login --github my-team
- run: vuer-lab --bundle . --task cube-lift evaluate oracle
```

There, `--out` defaults to `outputs/cube-lift`, and `--dash` to `$DREAMLAKE_DASH`, which the
login sets if it may write to exactly one Dash project. Your own options win. Each Dash run
also stores its origin as parameters: the DreamLake run, the repository, the commit and the
GitHub run.

**Judge a finished run again** after you change `verifier.py`. This takes no simulation and
changes no file. It says which verdicts differ from the run, and whether `score.py`,
`verifier.py` or a file beside them has changed since.

```sh
vuer-lab --bundle . --task cube-lift verify runs/1
```

**Split an evaluation** over several processes or machines. The plan says what will be tested, and
is made before anything runs:

```python
import json
from pathlib import Path

from vuer_lab.config import draw_seeds
from vuer_lab.plans import make_plan, merge_shards, score_shard

plan = make_plan(
    "yam-tasks", "cube-lift", "policy.py", draw_seeds(100),
    name="cube-lift-7f3a", starts="drawn", size=5,
)
file = Path("plan.json")
file.touch()
file.chmod(0o600)  # it names the starts, and no policy should read them
file.write_text(json.dumps(plan))

# Anywhere, for each of the 20 shards. The second number is the attempt.
score_shard(plan, 0, 1, "yam-tasks", "policy.py", "shards/0")

# When they are done:
shards = sorted(Path("shards").iterdir())
merged = merge_shards(plan, shards, "runs/3", policy="policy.py")
print(merged["rate"], merged["missing"], merged["unfinished"])
```

- **Every start gets the result that it has in one run.** Each episode has a new policy and its own seed.
- **A shard runs only what was planned.** It stops before the first start if the bundle, the
  policy, its inputs or the versions in `packages` are not the same. Keep the plan and other files
  of your own out of the bundle's folder, because every file there counts. Inputs are files.
- **A start without a result is missing.** Then `complete` is false, there is no pass rate and
  no `reward.txt`. The finished starts are still in `results`, and `unfinished` has the numbers of
  the shards to run again.
- **The newest attempt of a shard counts**, also if it did not finish. Give `merge_shards`
  `newest={0: 2}` if attempt 2 of shard 0 was started and left nothing behind. Try a shard again
  only when the machine failed. A policy that fails is a result.
- **As root, run one shard at a time in a container.** Ending a policy ends all programs of its user.
- `verify` and `upload` take the merged folder like any other run. It keeps the plan and the
  ledgers of all attempts.

**Let DreamLake run it.** One command draws new starts, runs the task on your team's compute and
shows the score. Your computer needs `dl`, a login and [uv](https://docs.astral.sh/uv/), and
neither this package nor a simulator.

```sh
dl bundle run 'my-team/yam-tasks@15#cube-lift' policy.py --episodes 100
```

```text
Evaluation  cube-lift-7f3a91c2
Task        my-team/yam-tasks@15#cube-lift
Policy      policy.py  sha256:be74c7b89881…
Starts      drawn at random
Score       87 of 100 starts passed, 87% (95% interval 79% to 92%)
Failed      not_held_above_table 13
Page        https://dreamlake.ai/me/sources/evaluations/cube-lift/cube-lift-7f3a91c2?view=visualize
```

- **The policy** is one `.py` file, [the `policy.pt` that you trained](#evaluate-the-policy-you-trained),
  `oracle` or `nop`. Give a `.py` file other files, such as a checkpoint, with `--input NAME=FILE`.
  NumPy, MuJoCo and PyTorch are there.
- **Compare two policies** on the same starts with `--seeds 7,11,13`. Without it every evaluation
  has new ones, at most 1000.
- **Which machine** is in a run config, for `--config run.yaml`. Without one it is the compute that
  `dl lakeshore use` has chosen, with 4 CPUs and 8 GiB for each run, and an hour.

  ```yaml
  compute: my-team/production
  resources: {cpu: 8, memory: 16GiB, gpu: 1}
  timeout_s: 600
  ```

- **Up to 20 runs at the same time** share the starts, as a rule 5 or more each. A run that the
  platform lost is tried again, a few times while you wait. One that used up its time, memory or
  disk is not, and its starts have no result. Then there is no pass rate, only the results of the
  other runs.
- **You need not wait.** With `--detach`, or after Ctrl-C, runs that have begun go on without your
  computer. `dl bundle result NAME` waits for the rest, from any computer with your login, starts
  again what was lost, and fills the page. `dl bundle cancel NAME` stops all runs for good. The same
  command with the same `--name` finds its evaluation again and starts nothing twice.
- **The result is in your own Sources.** The first evaluation makes two, both private:
  `evaluations` has the pages, and `evaluation-files` the policy, its files and the bundle.
- **The policy is kept apart** from the task, the starts and the score. It can reach the internet.

**See the result in a DreamLake Source.** `vuer-lab upload runs/3 my-team/evaluations` copies the
merged folder. Open it there and choose **Visualize**:

- **The score**, with its 95% interval, why starts failed, and one square for each start.
- **`starts/`** has one folder for each start. Visualize plays it back in the browser, above the
  curves of `score.py`. The playback needs a scene in MuJoCo, and nothing from its author. The
  other simulators show only the curves.
- **The scene is copied too**, with its meshes and pictures. Whoever can open the Source can
  open them, so make it as private as the bundle.
- **A large scene is made smaller**, to about 16 MB. Its meshes get coarser first. Then things are
  left out, far ones before near ones. Nothing that moves is left out, so a scene where that alone
  is larger stays larger.
- **Not in the playback:** cloth and other soft bodies, tendons, and what changes during an
  episode without a joint, such as a colour. The page names what is missing.
- **`policy/`** has the policy that was scored, if you gave it to `merge_shards`.
- **A Source that `upload` makes** also shows all its evaluations below each other. An existing
  Source keeps its own `.dreamrc`.

**The policy runs on another machine**, for example a GPU server, while the evaluation runs in
a job that can connect out but that nothing can connect to. Set `VUER_ENV_TOKEN` to the same
token on both. Serve the policy file on its machine, and give the address to `evaluate`:

```sh
vuer-lab act policy.py --input model=scene.mjb --host 0.0.0.0 --cert cert.pem --key key.pem
vuer-lab --bundle . --task cube-lift evaluate wss://HOST:8768 --out runs/1
```

- **What is sent.** At the start of an episode: `instruction.md`, the action and observation
  spaces, the time between two steps and the time limit. Then one observation at a time, the
  part that a policy may see. The simulation, the ledger, the limits and the verdict stay with
  the evaluation, and the policy does not learn how an episode went.
- **What the policy is built from.** Its own files, with `--input` on `act`. The environment's
  inputs, such as its MuJoCo model, are not sent. If one is missing, the reason of the episode
  names it. A `Path` arrives, so load a model with `MjModel.from_binary_path(str(model))`.
- **When it fails.** Each episode gets a new policy, as on one machine, with the same 60
  seconds to load and 20 for each action. A lost connection also counts as a failed episode, and
  the next one connects again. If that is impossible for 60 seconds, the evaluation stops
  without a score.
- **Addresses.** `act` listens on `127.0.0.1:8768`. Anything else needs `--cert` and `--key`,
  and `wss://`. For a certificate of your own, set `SSL_CERT_FILE` where `evaluate` runs. The
  ledger keeps the host and port of the address as the policy, and never the token.
- `act` serves one evaluation at a time, until you stop it.
- In Python, `RemotePolicy(address)` from `vuer_lab.remote_policy` goes where a `PolicyProcess` does.
  Call its `close()` when you are done.

**The text of the task.** A policy whose `Policy` has an argument `instruction` gets the text of
`instruction.md`, here and on one machine.

**Variables.** Write a limit as `{{box_moved}}` in `instruction.md` and `verifier.md`, and give its
value once, in `verifier.py`:

```python
BOX_MOVED_M = 0.03
VARIABLES = {"box_moved": f"{100 * BOX_MOVED_M:g} cm"}
```

A policy and a handout get the instruction with the values filled in. A variable without a value is
an error. In a test, `vuer_env.task_card.read(folder)` returns both texts filled in, and also fails
if neither text mentions a value of `VARIABLES`. `vuer_env.environment_card` has the other card: how to
run and control an environment, in fixed fields.

**Let a coding agent write the policy.** `handout` makes the folder that it may see:

```sh
vuer-lab --bundle . --task cube-lift handout OUT
```

It holds the instruction, the files in the task's folder that the instruction links, and the
environment. Nothing else is copied.

Some names are never for the agent, in upper or lower case: everything that starts with
`verifier` or `answer`, such as `verifier_limits.yaml` or `answers/`, and also `score.py` and
`oracles/`. If the instruction links such a file, or the environment holds one, `handout`
stops and names it.

Give the agent only this folder, and test its `policy.py` in a container that it never
enters. Look through the folder first: the command cannot tell whether a text in the
environment gives the rule away. To practise, the agent writes its own `score.py` and
`verifier.py` and adds `--scoring FOLDER` to `evaluate`.

## Keep a policy apart from the simulation and the verifier

A score only means something if the policy cannot touch what produces it.
`PolicyProcess` runs the policy in its own process. It receives observations and returns
actions. The simulation, the verifier and the score stay with the scorer.

```python
from pathlib import Path

from vuer_lab.bundles import open_env
from vuer_lab.episodes import evaluate_episodes
from vuer_lab.policy_process import PolicyProcess

with open_env(Path("yam-tasks"), task="cube_lift") as env:
    policy = PolicyProcess("policy.py", inputs={"model": Path("scene.mjb")})
    report = evaluate_episodes(env, policy, seeds=range(20))
print(report["summary"]["success_rate"])
```

`policy.py` defines `Policy`. It is built once per episode, in a new process. `inputs`
is what you build it from, for example weights, a text, or a MuJoCo model saved with
`mj_saveModel`. Leave it out if the policy needs nothing.

```python
class Policy:
    def __init__(self, model):      # the names in inputs
        self.model = model          # a Path in inputs arrives as the path of a copy

    def __call__(self, observation):
        return observation["qpos"]  # one action inside the action space
```

**What the policy sees.** The `actor` group of the environment's observations, and
nothing else. This is the group that training uses too, and `policy` is accepted as its
name. Put what only the host may see in another group, such as `critic`. The verifier
needs no group, because it reads the scene itself. To show the policy more, add a term
where the environment builds its robot:

```python
from dataclasses import replace

import numpy as np
from vuer_env.spaces import Box
from vuer_lab.envs import ObservationTermCfg

def show_cube(robot):
    cube = ObservationTermCfg(
        lambda env: env.scene.entities["cube"].position_m.copy(),
        Box(-np.inf, np.inf, (3,)),
    )
    actor = {**robot.observations["actor"], "cube": cube}
    return replace(robot, observations={**robot.observations, "actor": actor})
```

An environment without an `actor` or `policy` group shows its whole observation.

**What can cross.** Finite numbers, strings, arrays, lists and dicts with string keys.
Arrays arrive as arrays with the same type, shape and values. Nothing that crosses can
run code in the scorer. An answer may be up to 1 MiB.

**When the policy fails.** It may raise, end, answer too late or return an action
outside the action space. Its episode then counts as failed and has an `error` in the
report. The policy has 60 seconds to load and 20 for each action. Change them with
`load_s` and `answer_s`. What it prints is not shown, except the end of it when the
process ends early.

In your own loop, use it as a context manager. It raises `PolicyError` when the policy
fails. Here you choose what to send, so pick the group yourself.

```python
from vuer_lab.policy import policy_observation

with PolicyProcess("policy.py") as policy:
    action = policy(policy_observation(env.observation_space, observation))
```

**Run the scorer as root in a Linux container** to score a policy you do not trust. The
policy then runs as user 10001, who has no rights, and everything it leaves running is
ended after each episode, also when the scorer is the first process of the container. If
something cannot be ended, that episode counts as failed, and the next one runs as another
user. That user must be able to open Python and its packages. Policies that run at the
same time each need their own `user`.

Without root, and on macOS, the policy runs as you. It is only kept out of the scorer's
memory, and a warning says so. Windows is not supported.

This is what you still have to take care of:

- **Files.** The policy can read every file that is open to all users. Give the bundle to root
  only, with `chmod -R go= FOLDER`, or only its `tasks` and `.git` if Python is in it. If the
  bundle is mounted read-only, copy it to a folder of root first. `evaluate` checks this
  before the first episode. It does not start while the policy could read or replace a file of
  the task, except `instruction.md` and what that links, the code that scores it, the Git
  repository these are in, or a run in the folder that `--out` is in. It also refuses an
  `--out` that everybody may write to. The message says what to change. It cannot know about
  other copies, or about secrets of your own.
- **The command line.** It can read the arguments the scorer was started with, so keep
  seeds and secrets out of them.
- **Network.** It can use the container's network. Start the container without one.
- **Notes.** It can save files in `/tmp` and read them in the next episode. Use one
  container per episode if that matters.
- **Computer time, memory, disk and the number of processes.** Limit them on the container.
  If a policy fills the memory, the system may end the scorer. Then the run is over, and
  `reward.txt` says 0.

A step costs about 0.1 ms more than a direct call, or 2 ms with a 480×640 colour image.
Starting and ending a policy takes about 0.1 s, plus what it imports.

## Check a task before you publish it

```sh
vuer-lab --bundle yam-tasks --task cube-lift check
```

```text
nop: 0 of 10 starts passed
oracle:lift: 8 of 10 starts passed
```

`check` runs two built-in agents, named as in Harbor.

- **`nop`** leaves the robot where it is. It must fail. If it passes, `check` says that
  the verifier accepts doing nothing, and exits with code 1.
- **`oracle`** runs a policy from the task's `oracles/` folder, a policy file like any other.
  A task may have none, or one that passes only some starts. `check` reports how many
  passed. The verifier is never given an oracle.

A task can have several. `oracle:fast` runs `oracles/fast.py`, and `check` runs them all. An
older task may keep them in `solution/`. The verdict at the end of the episode counts.

To score one policy, use `play` with an agent or your own file. The result is JSON.

```sh
vuer-lab --bundle yam-tasks --task cube-lift play nop
vuer-lab --bundle yam-tasks --task cube-lift play oracle:fast --episodes 20
vuer-lab --bundle yam-tasks --task cube-lift play policy.py --input model=scene.mjb
```

To run in another environment than the task's own, add `--env NAME`. For a registered environment,
use `--target ID` instead of `--bundle` and `--task`.

In Python, an agent goes wherever a policy file does: `evaluate_episodes(env, "nop", seeds)`.
In your own loop, use `policy_for(env, "nop")` from `vuer_lab.agents` after the reset.
`check_task(env, seeds)` from `vuer_lab.episodes` returns the full check.

**What "stay" means depends on the robot.** With joint position targets, zeros would move
the arm, so `nop` repeats the positions measured at the start. `joint_positions` does this
for you. With velocities, or with `DeltaJointAction` and `DeltaPoseAction`, it sends zeros.
For torques and other controls there is no safe default and `nop` raises an error. Say it
yourself with `ActionTermCfg(apply, stay=lambda env: ...)`, or define `stay_action()` on
your environment.

## Switch tasks on the same robot

You can ask the same robot to lift a cube or place it in a tray without
rebuilding the scene. Choose the task in one line. The host decides which
task providers and verifiers to trust.

```yaml
task: cube_lift
```

Install `vuer-lab[tasks]` for YAML. See the [lift](examples/tasks/cube_lift.yaml)
and [placement](examples/tasks/pick_place.yaml) files. The Python API also
accepts `{"task": "pick_place"}`. The tasks and verifiers in that directory are
examples. Copy them to start your own. Vuer Lab itself contains no tasks.

The following host setup takes a composed simulation and the robot's
position `JointSpace`. Run it from `packages/vuer-lab/examples/tasks`.

```python
from cube_lift import cube_lift
from pick_place import pick_place
from verifiers import CubeLiftVerifier, PickPlaceVerifier

from vuer_lab.robots import joint_positions
from vuer_lab.tasks import TaskRegistry

def make_host(scene, joint_space):
    tasks = TaskRegistry()
    tasks.register("cube_lift", cube_lift())
    tasks.register("pick_place", pick_place())
    return tasks.make(
        "cube_lift.yaml",
        scene=scene,
        robot=joint_positions(joint_space),
        verifiers={
            "cube_lift": CubeLiftVerifier(rise_m=0.15, hold_s=0.25),
            "pick_place": PickPlaceVerifier(),
        },
    )
```

Call `host.select_task("pick_place.yaml")` between episodes,
then `host.reset(seed=42)`. The same host, robot spaces and scene stay open.
To switch before the step limit, for example once `host.verified` is true, call
`host.end_episode()` first. Close the host when done. It owns the scene.

| Component | Contract |
|---|---|
| Scene | Exposes `config` (`SceneCfg`), `entities` and `robot`, plus the manager's reset, step and close methods. |
| Robot | `joint_positions` reads `scene.robot.joint_positions` and sends targets to `set_joint_positions`. A policy reads `obs["actor"]["qpos"]`. |
| Task | A provider declares required entities and builds commands, reset events, public rewards and stopping rules. The example tasks set `host.commands["instruction"]`. An optional `max_steps` can shorten the scene's episode limit. |
| Verifier | The host checks the raw scene after each control step. It stores the result in `host.verified`. The verdict stays out of observations, rewards and `info`. |

**Lift.** The cube must rise 15 cm above its reset height and stay there for
0.25 simulated seconds. The host reads `cube.position_m`. Timing starts on
the first qualifying sample. A drop restarts the interval. Once verified,
the result stays true until reset.

**Placement.** The host checks `cube.grasped` and `tray.supports(cube)`.
It requires a grasp, then a release with support from the tray for 0.25
simulated seconds. A new grasp or lost support restarts the interval. The
result becomes false again if the cube leaves the tray.
The host checks the scene's entities and verifier inputs before building a
task and again before reset. A missing tray stops placement before simulation.

**Scoring.** Host code can read `host.last_verified` after a step, even when a
vector environment has already started the next episode. `vuer-lab play --seeds`
uses it as the episode's success when the host runs in the same process. A
remote client reports success as unknown, because the verdict stays on the host.

**Installed providers.** A trusted package can publish a `TaskProvider`
object in the `vuer_lab.tasks` entry point group. Call
`tasks.load_installed("my_task")` in host code to register that provider,
and supply its verifier. Loading an entry point executes installed Python.
YAML selects one registered ID. It cannot name modules or change the
requirements. This in-process example assumes trusted code. Each host copies
the supplied verifiers. Run untrusted policies in a
[`PolicyProcess`](#keep-a-policy-apart-from-the-simulation-and-the-verifier).

## Run one episode from Python

Use [examples/rollout.py](examples/rollout.py) with a Vuer Lab checkpoint and a
matching simulator. The native API uses PyTorch tensors (`vuer-lab[train]`) and
Vuer Env. It does not require Gymnasium, mjlab, Isaac Lab, or RSL-RL.

```sh
python packages/vuer-lab/examples/rollout.py <registered-simulator-id> <policy.pt>
```

Register a materialized bundle in the same Python process that runs the
rollout. After installing the bundle's provider wheel, run from the repository
root and replace `path/to/policy.pt` with a checkpoint trained on that task.

```python
from pathlib import Path
from runpy import run_path

from vuer_lab.bundles import register_bundle

task_id, _ = register_bundle(Path("./cartpole"), "balance")
rollout = run_path("packages/vuer-lab/examples/rollout.py")["rollout"]
print(rollout(task_id, Path("path/to/policy.pt"), seed=7, device="cpu"))
```

- `load_env_cfg(task_id, num_envs=1, auto_reset=False)` configures a single
  simulator with manual reset.
- `RolloutEnv` opens the registered provider. It exposes a leading batch
  dimension of one, flattened `actor` and `critic` observations, and separate
  boolean termination and truncation tensors. Its former name,
  `ManagerBasedRlEnv`, still works with a `DeprecationWarning`.
- `VecEnv` adapts the simulator for `PolicyRunner`. Load the checkpoint before
  requesting the inference callable. The runner validates the checkpoint's
  observation and action spaces against the provider's spaces.
- Stop at the first termination or truncation. Track the caller's step budget
  independently. The `play --steps` command reports over a step budget and can
  reset across multiple episodes.

The backend simulation and the checkpoint's tensor device are independent.
The example uses CUDA for policy inference when available and accepts
`device="cpu"` for CPU runs.

## Run async policies in one environment

Use `run_episode` when two arms share one simulation. Each policy gets its
arm's observation from the same tick. The runner waits for both actions and
checks them before it advances the world once.

Pass an open synchronous environment and two async functions. Here the
observation and action dictionaries use `left` and `right` as arm names.

```python
from vuer_lab.evaluation import run_episode

async def evaluate_pair(env, left, right):
    result = await run_episode(
        env, policies={"left": left, "right": right}, seed=42, timeout_s=0.2
    )
    return result.steps
```

For a single policy, use `await run_episode(env, policy=both_arms, seed=42)`.
It receives the whole observation and returns the complete action. Each
callable takes one argument. The runner never passes reward or `info` to
a policy. It stops on termination or truncation and reports the step count
and both flags. The caller closes the environment.

`timeout_s` gives all policies one shared deadline per tick. If a policy
raises, supplies an invalid action or misses the deadline, the runner
cancels outstanding calls and raises before stepping. Reset and step are
synchronous and outside that deadline.

Use this helper for trusted policies that cooperate with async cancellation.
They run in the same process as the environment. Choose the observation
fields before calling the helper and keep private scoring separate.

## Schedule independent robots in one simulation

A fast arm can update its target while a slower arm keeps its last position.
`ScheduledWorld` counts fixed simulation steps. It never waits for a policy
or advances physics on a timer. Each call to `step()` closes the current
decision window and advances the shared world once if all required targets
are available.

For a simulation with two one-joint arms, give each arm an initial target.
Call the left policy on cycles 0, 2, 4, … and the right policy on 1, 5, 9, … .

```python
from vuer_lab.scheduling import Schedule, ScheduledWorld

world = ScheduledWorld(
    env,
    schedules={"left": Schedule(period=2), "right": Schedule(period=4, phase=1)},
    initial_actions={"left": [0.0], "right": [0.0]},
    fallback_actions={"right": [0.2]},
)
world.reset(seed=42)
left = world.due["left"]
world.submit(left, [0.1])
tick = world.step()  # cycle 0, left applied and right held at its initial target

right = world.due["right"]
tick = world.step()  # cycle 1, right missed its deadline and receives [0.2]
assert tick.status == {"left": "scheduled_hold", "right": "missed_deadline"}
assert not world.submit(right, [0.3])  # stale reply
```

Keep each handle from `world.due.items()` on the host. Dispatch only its
`request.observation` to a worker. On the host thread, submit replies as they
arrive. Each handle belongs to one cycle of one episode. Only the first valid
reply is accepted. The host chooses the cutoff and calls `step()` even if
some workers are still busy. Stop on `tick.terminated` or `tick.truncated`.

`tick.reward` and `tick.info` hold the simulator's results for that step. Read
`tick.info.get("success")` to score an episode. Keep both on the host. A
`Request` never includes them.

**Missing commands.** Without a configured fallback, a missing target raises
`MissedDeadline` before the simulation advances. Reset to start another
episode. An explicit fallback replaces the missed target until the next
scheduled update. Choose fallback values for the specific simulation.

**Synchronized interactions.** To require a joint update every fourth cycle,
set the right phase to zero and pass `sync_groups=({"left", "right"},)`.
On cycles 0, 4, 8, … both replies must arrive. A missing reply aborts that
episode even if a fallback is configured. On cycle 2 the left arm updates
alone. The scheduler rejects groups whose schedules never coincide.

**Clock boundaries.** Use separate environments and separate `ScheduledWorld`
instances for independent simulation clocks. This prototype assumes one
fixed-duration step per cycle and repeatable absolute position targets.
Use a position `JointSpace` or a `Box` with `joint_position` declared
in `env.spec.actions.parts()`. All target values must be finite and within
the action bounds. A declared action mode must be `joint_position`.
Delta commands, variable-duration goals, worker isolation and hardware
control are outside its scope. The host owns worker scheduling and cleanup.
