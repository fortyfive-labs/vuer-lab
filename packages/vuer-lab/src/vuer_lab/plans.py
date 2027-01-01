"""Evaluate one policy in several shards, on one machine or on many, as one evaluation.

``make_plan`` writes down what will be tested before anything runs. ``score_shard`` runs
one shard of it, and refuses files or packages that are not the planned ones.
``merge_shards`` puts the ledgers together. A start without a result stays without one, and
then there is no pass rate.
"""

import hashlib
import json
import os
import re
import shutil
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from .agents import is_agent
from .bundles import open_task, task_env, task_folder, task_name
from .config import check_seeds
from .policy_process import PolicyProcess
from .runs import (
    LEDGER,
    PLAN,
    REWARD_FILE,
    STARTS,
    make_suite,
    pass_rate,
    run_evaluation,
)
from .tested import describe_checkout, digest, installed

FORMAT = "vuer-lab.plan/1"
OPEN = {"not_run", "running", "unknown", "interrupted"}  # an episode that never ended


def make_plan(
    bundle,
    task: str,
    policy,
    seeds: Sequence[int],
    *,
    name: str,
    env: str | None = None,
    inputs: Mapping[str, Path] | None = None,
    starts: str = "given",
    max_steps: int | None = None,
    size: int = 5,
    attempts: int = 3,
    packages: Mapping[str, str] | None = None,
) -> dict:
    """What an evaluation will test, as plain data that fits into a JSON file.

    ``policy`` is a ``.py`` file or an agent such as ``"oracle"``, and ``inputs`` names the
    files it gets. ``name`` is the name of this evaluation, for example with the date: the
    ledgers of two evaluations never mix. ``starts`` says where the seeds are from, as in ``run_evaluation``. Every
    shard has ``size`` starts and may be tried ``attempts`` times. ``packages`` are the
    versions that each shard must have, by default the ones installed here.
    """
    seeds = check_seeds("seeds", seeds)
    title = task_name(bundle, task_folder(bundle, task)[0])
    plan = {
        "format": FORMAT,
        "name": name,
        "task": title,
        "env": env or task_env(bundle, title),
        "bundle": describe_checkout(bundle),
        "policy": _describe_policy(policy),
        "inputs": {key: digest(file) for key, file in (inputs or {}).items()},
        "starts": starts,
        "max_steps": max_steps,
        "packages": dict(installed() if packages is None else packages),
        "attempts": attempts,
        "shards": [
            list(seeds[at : at + size])
            for at in range(0, len(seeds), _count("size", size))
        ],
    }
    return check_plan(plan)


def check_plan(plan: Mapping) -> dict:
    """The plan itself, or a ``ValueError`` that says what is wrong with it."""
    if not isinstance(plan, Mapping) or plan.get("format") != FORMAT:
        raise ValueError(f"This is not a plan that this version can read ({FORMAT})")
    name, shards = plan.get("name"), plan.get("shards")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][\w.-]*", name, re.A):
        raise ValueError(
            "An evaluation needs a name of letters, digits, '.', '_' and '-', "
            f"not {name!r}"
        )
    if plan.get("starts") not in STARTS:
        raise ValueError(f"starts is one of {', '.join(STARTS)}")
    _count("attempts", plan.get("attempts"))
    if not isinstance(shards, list) or not all(shards) or not shards:
        raise ValueError("A plan needs at least one start, and no empty shard")
    check_seeds("seeds", [seed for seeds in shards for seed in seeds])
    return dict(plan)


def score_shard(
    plan: Mapping,
    shard: int,
    attempt: int,
    bundle,
    policy,
    out,
    *,
    inputs: Mapping[str, Path] | None = None,
    say=lambda result: None,
) -> list[dict]:
    """Run one shard and keep its ledger in the new folder ``out``.

    ``bundle``, ``policy`` and ``inputs`` are copies of what was planned. ``shard`` counts
    from 0 and ``attempt`` from 1. This returns what ``run_evaluation`` returns.
    """
    plan = check_plan(plan)
    if not 0 <= shard < len(plan["shards"]):
        raise ValueError(f"{plan['name']} has no shard {shard}")
    if not 1 <= attempt <= plan["attempts"]:
        raise ValueError(f"{plan['name']} allows {plan['attempts']} attempts")
    inputs = dict(inputs or {})
    found = {
        "packages": {key: installed().get(key) for key in plan["packages"]},
        "policy": _describe_policy(policy),
        "inputs": {key: digest(file) for key, file in inputs.items()},
        "bundle": describe_checkout(bundle),
    }
    for what, now in found.items():
        if now != plan[what]:
            raise ValueError(
                f"The {what} here differs from the plan of {plan['name']}: "
                f"{now}, not {plan[what]}"
            )
    with open_task(bundle, plan["task"], env=plan["env"]) as opened:
        return run_evaluation(
            opened,
            PolicyProcess(policy, inputs=inputs),
            plan["shards"][shard],
            out=out,
            context={"env": plan["env"], "plan": _identity(plan)},
            starts=plan["starts"],
            max_steps=plan["max_steps"],
            name=plan["task"],
            shard=(plan["name"], _job(shard), attempt),
            say=say,
        )


def merge_shards(
    plan: Mapping, runs: Iterable, out, *, newest: Mapping[int, int] | None = None
) -> dict:
    """Put the folders of ``score_shard`` together in the new folder ``out``.

    The newest attempt of a shard counts, also if it did not finish: an earlier result never
    stands in for it. ``newest`` is the number of the last attempt that was started, for each
    shard where you know it, so that one counts even if it left nothing behind.

    The answer has ``results``, one for each start with a result in the order of the plan,
    and ``missing``, the other seeds. ``rate`` is the share of fair starts that passed. It is
    ``None`` while ``complete`` is false. ``vuer-lab verify`` judges ``out`` again.
    """
    from dreamlake_eval import manifest, write_aggregate

    plan, out = check_plan(plan), Path(os.path.realpath(out))
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} is in use. Choose a new folder")
    found = {}
    for run in map(Path, runs):
        report = json.loads((run / LEDGER / "eval.json").read_text(encoding="utf-8"))
        place = _place(plan, run, report)
        if place in found:
            raise ValueError(f"{run} and {found[place][0]} are the same attempt")
        found[place] = run, report
    context = _shared_context(plan, found)
    last = {shard: max(n for s, n in found if s == shard) for shard, _ in found}
    for shard, number in (newest or {}).items():
        if number > last.get(shard, 0):
            last[shard] = number
    suites = {
        _job(shard): make_suite(plan["task"], seeds, context)
        for shard, seeds in enumerate(plan["shards"])
    }
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)
    kept = {}
    for (shard, number), (run, _) in sorted(found.items()):
        kept[shard, number] = out / LEDGER / _job(shard) / f"attempt-{number}"
        shutil.copytree(run / LEDGER, kept[shard, number])
    (out / LEDGER).mkdir(exist_ok=True)
    (out / PLAN).write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    counted = [place for place in last.items() if place in found]
    made = write_aggregate(
        manifest(plan["name"], suites),
        [kept[place] / "eval.json" for place in counted],
        out,
        metrics=sorted({m for place in counted for m in _metrics(found[place][1])}),
    )
    rows = {(row["jobId"], row["trialId"]): row["attempt"] for row in made["rows"]}
    results, missing = [], []
    for shard, seeds in enumerate(plan["shards"]):
        for seed in seeds:
            ended = rows[_job(shard), f"seed-{seed}"]
            if ended is None or ended["execution"] in OPEN:
                missing.append(seed)
                continue
            results.append(
                {
                    "seed": seed,
                    "verdict": ended["verdict"],
                    "reason": ended.get("reason"),
                    "results": ended["metrics"],
                    "shard": shard,
                    "attempt": last[shard],
                }
            )
    complete = made["complete"] and not missing
    rate = pass_rate([r["verdict"] for r in results]) if complete else None
    if rate is not None:
        (out / REWARD_FILE).write_text(f"{rate}\n")
    return {
        "name": plan["name"],
        "complete": complete,
        "rate": rate,
        "results": results,
        "missing": missing,
    }


def _count(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a whole number from 1")
    return value


def _describe_policy(policy):
    if is_agent(policy):
        return {"agent": str(policy)}
    policy = Path(policy)
    if policy.suffix != ".py" or not policy.is_file():
        raise ValueError(
            f"A plan needs a .py policy file, nop, oracle or oracle:NAME, not {policy}"
        )
    return {"file": policy.name, "digest": digest(policy)}


def _identity(plan):
    """One digest over the plan, which each ledger keeps."""
    text = json.dumps(plan, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def _job(shard):
    return f"shard-{shard:03}"


def _metrics(report):
    return {name for trial in report["trials"] for name in trial["attempt"]["metrics"]}


def _place(plan, run, report):
    """The shard and the attempt of a ledger, if it belongs to the plan."""
    jobs = {_job(shard): shard for shard in range(len(plan["shards"]))}
    context, attempt = report["trials"][0]["context"], report["attemptNumber"]
    if report["evaluationId"] != plan["name"] or report["jobId"] not in jobs:
        raise ValueError(f"{run} is not a part of {plan['name']}")
    if context.get("plan") != _identity(plan) or attempt > plan["attempts"]:
        raise ValueError(f"{run} ran by another plan of the name {plan['name']}")
    return jobs[report["jobId"]], attempt


def _shared_context(plan, found):
    """What the ledgers say was tested. It must be the same everywhere."""
    first = None
    for run, report in found.values():
        for trial in report["trials"]:
            first = first or (run, trial["context"])
            if trial["context"] != first[1]:
                differ = _differ(first[1], trial["context"])
                raise ValueError(
                    f"{first[0]} and {run} did not test the same: {', '.join(differ)}"
                )
    if first:
        return first[1]
    known = {key: plan[key] for key in ("task", "starts", "env")}
    return {**known, "plan": _identity(plan)}


def _differ(one, two, at=""):
    for key in sorted(one.keys() | two.keys()):
        old, new = one.get(key), two.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            yield from _differ(old, new, f"{at}{key}.")
        elif old != new:
            yield f"{at}{key} is {old} and {new}"
