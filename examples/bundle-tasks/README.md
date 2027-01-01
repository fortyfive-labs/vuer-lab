# Evaluate and record a bundle task

## Run a task from a bundle

Which simulation did the policy run against? Start with the task. The bundle declares its environment dependency and supplies the scoring rules. Pin the task revision and keep the resolved dependency hashes with the recording.

With Vuer Lab 0.3.0, the DreamLake CLI and a trusted MuJoCo task bundle that supplies an oracle, try the following. Set `TASK_REF` to a pinned reference you can read and `TASK` to its task name. Run in a fresh directory.

```sh
uv pip install 'vuer-lab[eval]==0.3.0' mujoco pillow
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
uv pip install 'vuer-lab[record,eval]==0.3.0' mujoco pillow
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
