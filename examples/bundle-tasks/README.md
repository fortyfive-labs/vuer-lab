# Evaluate and record a bundle task

## Run a task from a bundle

Which simulation did the policy run against? Start with the task. The bundle declares its environment dependency and supplies the scoring rules. Pin the task revision and keep the resolved dependency hashes with the recording.

With Vuer Lab 0.2.5, the DreamLake CLI and a trusted MuJoCo task bundle that supplies an oracle, try the following. Set `TASK_REF` to a pinned reference you can read and `TASK` to its task name. Run in a fresh directory.

```sh
uv pip install 'vuer-lab[eval]==0.2.5' mujoco pillow
dl bundle pull "${TASK_REF:?set a pinned task reference}" -o tasks
vuer-lab --bundle tasks --task "${TASK:?set the task name}" evaluate oracle --seeds 0 --out reports/oracle
vuer-lab --bundle tasks --task "$TASK" evaluate nop --seeds 0 --out reports/nop
vuer-lab --bundle tasks --task "$TASK" verify reports/oracle
vuer-lab --bundle tasks --task "$TASK" verify reports/nop
```

The two policies start from the same seed. Compare their scores. A failed task can still pass `verify` because verification checks whether the saved ledger reproduces the verdict. It does not run the simulation again.

## Record a task trajectory

Vuer Lab 0.2.5 adds `unroll` and `verify-policy`. The [bundle example](https://github.com/fortyfive-labs/vuer-lab/tree/main/examples/bundle-tasks) uses a single robot with named MuJoCo joints and position commands. Keep the same task directory and variables.

```sh
uv pip install 'vuer-lab[record,eval]==0.2.5' mujoco pillow
vuer-lab --bundle tasks --task "$TASK" unroll oracle --seed 0 --robot arm --output trial
python -m vuer_lab.check_signals trial/composition.yaml
```

The robot name labels the recorded channels. A gripper can take one command and move two fingers. Select the measured finger by name, even if it has no command of its own. Substitute the names from your task.

```python
from vuer_lab.record import Recording

trial = Recording.open("trial")
view = trial.select(entity="cube", joint="arm/left_finger")
print(view.columns.keys())
```

Run `vuer-lab verify-policy examples/contracts/manifest.json examples/contracts/provider.json` to compare two JSON declarations without loading a policy. Substitute `incompatible.json` for `provider.json` to see a mismatch.

## Stream one episode to Dash

In this checkout, install the Dash extra and sign in with `dl login`. Use a
trusted task bundle and a project authorized to receive simulator state.

```sh
uv pip install -e 'packages/vuer-lab[dash,eval]' mujoco pillow
vuer-lab --bundle tasks --task "$TASK" unroll oracle --robot arm --dash team/project
```

The CLI creates a fresh run and prints its `dash_id`. In Python, open the
run yourself. Use a new prefix for each episode so simulation time can start
at zero without colliding with an earlier episode.

```python
import os
from dreamlake.dash import Experiment
from vuer_lab.unroll import unroll

experiment = Experiment(prefix="team/project/trial-01",
                        url="https://api.dreamlake.ai", root=None)
with experiment.run as run:
    result = unroll("tasks", task=os.environ["TASK"], policy="oracle",
                    robot="arm", dash=run)
    print(run.tracks("robots/arm/joints").read()["entries"][0])
```

At each step, Vuer Lab appends the current joint positions, free body poses
and command to Dash Tracks using simulation seconds. On completion it appends
the last measured state and flushes the tracks. For N commands there are N+1
measurements. Select a topic to read a single trajectory.

| Topic | `value` |
| --- | --- |
| `robots/arm/joints` | Measured joint positions |
| `robots/arm/ctrl` | Commanded positions in action order |
| `entities/cube/pose` | World position and xyzw quaternion for a free body named cube |

The run parameters include the bundle reference, resolved hashes, task, seed,
versions and signal bindings. Decode `signals_json` to look up a joint's
component index and unit. Strip the leading slash of a column to get the topic.

Dash alone streams without assembling an in-memory episode. Add `--output trial`
for a local copy or `--target SOURCE/PATH` for a Source copy, with the
`record` extra installed. Those copies retain the existing rectangular
format, where the last row repeats the final command. The Dash action track
ends with the last applied command.
