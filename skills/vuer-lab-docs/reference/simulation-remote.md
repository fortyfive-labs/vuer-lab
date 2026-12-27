# Remote WebSocket

The server owns the environment and steps the simulator. The policy uses a `ws://` or `wss://` URL with `vuer_env.make` or `vuer_env.aio.make`.

## Serve a task of a bundle

On the simulation machine, set `VUER_ENV_TOKEN` and start the service with `vuer-lab`. A task written as text, a folder with `instruction.md`, `score.py` and `verifier.py`, needs no registration. Name it, and the environment if it is not the task's own:

```sh
vuer-lab --bundle ./yam-tasks --task cube-lift serve
vuer-lab --bundle ./yam-tasks --task cube-lift serve --env yam-workbench --socket /run/vuer/lift.sock
```

The client gets what a policy may see: the `actor` group of the observations, whether the episode is over, and the rewards of `task.py`. The verdict, the ledger, the other observation groups and the reward that `score.py` writes stay on the server. So a client that acts well does not learn whether it passed. To score a policy, use `vuer-lab evaluate`.

The service listens on `ws://127.0.0.1:8767`. To listen on a network interface, pass `--host`, `--cert` and `--key`, and connect with `wss://`.

```python
from vuer_env import make

with make("ws://127.0.0.1:8767", token=token) as env:
    observation, _ = env.reset(seed=0)
    observation, reward, terminated, truncated, info = env.step(action)
```

## Score a policy on another machine

To score a policy that runs on another machine, turn it around: serve the policy, and let the evaluation connect to it. The simulation, the ledger and the verdict stay with the evaluation.

```sh
vuer-lab act policy.py --host 0.0.0.0 --cert cert.pem --key key.pem
vuer-lab --bundle ./yam-tasks --task cube-lift evaluate wss://HOST:8768 --out runs/1
```

Set the same `VUER_ENV_TOKEN` on both machines. The policy gets `instruction.md`, the action and observation spaces and one observation at a time. It brings its own files with `--input NAME=FILE`, because the environment's inputs, such as a MuJoCo model, are not sent. `act` listens on `127.0.0.1:8768` by default and serves one evaluation at a time. A late or invalid answer and a lost connection count as a failed episode.

## Serve a robot

Use [the server guide](guide-rigs-serve.md) to launch a server and the [client examples](guide-robot-control.md) to connect. See the [async client reference](api-aio.md) for the connection API.
