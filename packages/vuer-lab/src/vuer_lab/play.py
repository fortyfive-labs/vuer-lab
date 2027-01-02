"""Run a policy in an environment: ``unroll`` for one trial, ``evaluate`` for many.

    from vuer_lab import Env, Policy, evaluate, unroll

    env = Env.load("fortyfive/coffee-pick@21")
    policy = Policy.load("fortyfive/coffee-pick@21")
    trial = unroll(env, policy, {"mug_offset": 0.12})
    print(trial["verdict"], trial["reason"])

The policy gives one action for every observation. ``vuer_lab.agentic`` has the same two
functions for an agent, which calls tools when it wants to.
"""

import secrets
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

from .compute import placement
from .config import DEFAULT_EPISODE_STEPS
from .episodes import run_seed
from .loading import Env, Policy


@dataclass
class Curves:
    """What the score wrote at every step: ``columns`` by name, and its ``results``."""

    columns: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)
    step_s: float = 0.0


VERDICTS = {True: "passed", False: "failed", None: "unknown"}


def unroll(
    env: Env,
    policy: Policy | str | Path,
    start: Mapping | None = None,
    *,
    provider=None,
    queue=None,
    config=None,
    on=None,
    log=None,
    record: str | Path | None = None,
    robot: str = "arm",
) -> dict:
    """Run one trial, and return its verdict and what was measured.

    ``start`` supplies the reset seed and options. Choose either a compute connection
    with ``provider="namespace/connection"`` or a queue with ``queue="default"``.
    Either accepts a separate ``config`` (a RunConfig, mapping or YAML file).
    A queue uses the selected connection unless the config specifies one.
    The ``on`` alias follows the same rules as ``provider``. Omit all placement
    options to run in this process.
    ``log`` is an open experiment run that receives the curves and verdict.
    ``record`` names a new directory for the motion recording, with the robot
    named by ``robot``. There is no recording if the policy failed before acting.
    """
    provider = placement(provider, queue=queue, config=config, on=on)
    robot = robot if record is not None else None
    if record is not None and Path(record).exists():
        raise ValueError(f"{record} exists. Choose a new folder for the recording")
    ((trial, curves, recording),) = _trials(env, policy, [start], provider, robot, queue=queue)
    if recording is not None:
        recording.save(Path(record))
        trial["recording"] = str(record)
    if log is not None:
        from .dash import log_trial

        log_trial(log, trial, curves)
    return trial


def evaluate(
    env: Env,
    policy: Policy | str | Path,
    starts: Iterable[Mapping],
    *,
    provider=None,
    queue=None,
    config=None,
    on=None,
    log=None,
    dash: str | None = None,
) -> list[dict]:
    """Run one trial for each start, and return them in this order.

    As in ``unroll``, ``provider``, ``queue`` or ``config`` sends each start to compute.
    ``log`` is an open run that gets one row for each trial. ``dash`` is
    ``NAMESPACE/PROJECT``, where each trial becomes a run of its own.
    """
    provider = placement(provider, queue=queue, config=config, on=on)
    starts = list(starts)
    if not starts:
        raise ValueError("Give at least one start")
    done = _trials(env, policy, starts, provider, queue=queue)
    return keep(env, done, log, dash)


def keep(env, done, log, dash) -> list[dict]:
    """Log trials that are over, and return them without their curves."""
    if dash:
        from .dash import dash_episodes

        save, name = dash_episodes(dash, env.task, len(done)), secrets.token_hex(4)
        for index, (trial, curves, *_) in enumerate(done):
            result = {"seed": trial["start"].get("seed", 0), "name": f"start-{index}"}
            trial["dash"] = save(name, trial | result, curves)
    trials = [trial for trial, *_ in done]
    if log is not None:
        from .dash import log_trials

        log_trials(log, trials)
    return trials


def _trials(env, policy, starts, on, robot=None, *, queue=None):
    policy = Policy.load(policy)
    starts = [dict(start or {}) for start in starts]
    if on is None:
        return trials(env, policy, starts, robot)
    from .compute import run_there

    return run_there(on, trials, env, policy, starts, robot, queue=queue)


def trials(env: Env, policy: Policy, starts, robot: str | None = None) -> list[tuple]:
    """Run them in this process: a trial, its curves and its recording for each start."""
    done = []
    with env.open() as opened:
        for start in starts:
            seed, options = split(env, start)
            runs_in, acts = opened, policy.start()
            if robot is not None:
                from .task_recording import Measured

                runs_in = Measured(opened, robot)
            result = run_seed(
                runs_in, acts, seed, episode_steps(opened), options=options
            )
            trial = {"start": start, **describe(opened, result)}
            recording = None
            if robot is not None and runs_in.last is not None:
                recording = runs_in.finish()
                recording.metadata.update(_describe_recording(env, opened, acts, seed))
            done.append((trial, curves_of(opened), recording))
    return done


def split(env: Env, start: Mapping) -> tuple[int, dict | None]:
    """The seed and the options of a reset, with what the variant of ``env`` gives."""
    options = env.reset | dict(start)
    return options.pop("seed", 0), options or None


def episode_steps(opened) -> int:
    """How many steps an episode of this environment can have."""
    config = getattr(getattr(opened, "unwrapped", opened), "cfg", None)
    return getattr(
        getattr(config, "scene", None), "episode_steps", DEFAULT_EPISODE_STEPS
    )


def step_seconds(opened) -> float | None:
    """How long one step is, or ``None`` for an environment that does not say."""
    rate_hz = getattr(opened.spec, "rate_hz", None)
    return round(1 / rate_hz, 9) if rate_hz else None


def describe(opened, result: Mapping) -> dict:
    """What a trial returns of an episode: numbers, text and nothing of the simulator."""
    trial = {
        "verdict": result.get("verdict", VERDICTS[result["success"]]),
        "reason": result.get("reason"),
        "length": result["length"],
        "results": dict(result.get("results") or {}),
    }
    if step_s := step_seconds(opened):
        trial["time_s"] = round(result["length"] * step_s, 6)
    return trial | {key: result[key] for key in ("error",) if key in result}


def curves_of(opened) -> Curves:
    """A copy of the ledger, which belongs to the next episode soon."""
    scoring = getattr(getattr(opened, "unwrapped", opened), "scoring", None)
    if (ledger := getattr(scoring, "ledger", None)) is None:
        return Curves()
    columns = {name: list(row) for name, row in ledger.columns.items()}
    return Curves(columns, dict(ledger.results), ledger.step_s)


def _describe_recording(env, opened, policy, seed):
    from .bundles import _read_bundle
    from .runs import _describe

    _, index, _ = _read_bundle(env.folder)
    return {
        **_describe(opened, policy),
        "task": env.task,
        "env": env.env,
        "seed": seed,
        "entry": index.get("ref"),
        "bundle": index.get("rootHash"),
        "effective_hash": index.get("effectiveHash"),
        "vuer_lab": version("vuer-lab"),
    }


def destination(value: str) -> tuple[str, str]:
    """The Source and the path in ``SOURCE/PATH``."""
    source, sep, path = value.partition("/")
    if (
        not sep
        or not source
        or source.startswith("-")
        or any(
            part in ("", ".", "..") or part.strip() != part or "\\" in part
            for part in value.split("/")
        )
    ):
        raise ValueError("Expected SOURCE/PATH, for example runs/episodes/trial-01")
    return source, path


def upload(folder: str | Path, target: str, namespace: str | None = None) -> None:
    """Copy a recording to a path in a DreamLake Source that exists."""
    source, path = destination(target)
    words = ["--recursive", f"--source={source}", f"--to={path}"]
    if namespace:
        words.append(f"--namespace={namespace}")
    try:
        subprocess.run(["dl", "source", "upload", str(folder), *words], check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(
            f"Upload failed. Recording retained at {folder}: {error}"
        ) from error
