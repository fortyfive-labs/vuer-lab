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
from .bundles import _read_bundle, open_task, task_env, task_folder, task_name
from .config import check_seeds
from .pages import write_pages
from .playback import tell
from .policy_process import PolicyProcess, _is_root
from .runs import (
    LEDGER,
    PLAN,
    REWARD_FILE,
    STARTS,
    give_to,
    make_suite,
    pass_rate,
    run_evaluation,
)
from .tested import NOT_READ, describe_checkout, digest, installed

FORMAT = "vuer-lab.plan/1"
NAME = re.compile(r"[A-Za-z0-9][\w.-]*", re.ASCII)  # of an evaluation
_OPEN = {"not_run", "running", "unknown", "interrupted"}  # an episode that never ended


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

    ``policy`` is a ``.py`` file, a ``policy.pt`` or an agent such as ``"oracle"``, and ``inputs`` names the
    files it gets. ``name`` is the name of this evaluation, for example with the date: the
    ledgers of two evaluations never mix. ``starts`` says where the seeds are from, as in ``run_evaluation``. Every
    shard has ``size`` starts and may be tried ``attempts`` times. ``packages`` are the
    versions that each shard must have, by default the ones installed here.
    """
    seeds = check_seeds("seeds", seeds)
    title = task_name(bundle, task_folder(bundle, task)[0])
    if env and _read_bundle(bundle)[2].get(env, {}).get("kind") != "env":
        raise ValueError(f"The bundle has no env {env!r}")
    plan = {
        "format": FORMAT,
        "name": name,
        "task": title,
        "env": env or task_env(bundle, title),
        "bundle": describe_checkout(bundle),
        "policy": _describe_policy(policy),
        "inputs": _describe_inputs(inputs or {}),
        "starts": starts,
        "max_steps": max_steps,
        "packages": dict(installed() if packages is None else packages),
        "attempts": attempts,
        "shards": [
            list(seeds[at : at + size])
            for at in range(0, len(seeds), _count("size", size))
        ],
    }
    return _check(plan)


def _check(plan: Mapping) -> dict:
    """The plan itself, or a ``ValueError`` that says what is wrong with it."""
    if not isinstance(plan, Mapping) or plan.get("format") != FORMAT:
        raise ValueError(f"This is not a plan that this version can read ({FORMAT})")
    name, shards = plan.get("name"), plan.get("shards")
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError(
            "An evaluation needs a name of letters, digits, '.', '_' and '-', "
            f"not {name!r}"
        )
    if plan.get("starts") not in STARTS:
        raise ValueError(f"starts is one of {', '.join(STARTS)}")
    _count("attempts", plan.get("attempts"))
    if plan.get("max_steps") is not None:
        _count("max_steps", plan["max_steps"])
    if not (isinstance(shards, list) and shards) or not all(
        isinstance(seeds, list) and seeds for seeds in shards
    ):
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
    plan = _check(plan)
    if not 0 <= shard < len(plan["shards"]):
        raise ValueError(f"{plan['name']} has no shard {shard}")
    if not 1 <= attempt <= plan["attempts"]:
        raise ValueError(f"{plan['name']} allows {plan['attempts']} attempts")
    inputs = dict(inputs or {})
    found = {
        "packages": installed(plan["packages"]),
        "policy": _describe_policy(policy),
        "inputs": _describe_inputs(inputs),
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
            playback=True,
            say=say,
        )


def merge_shards(
    plan: Mapping,
    runs: Iterable,
    out,
    *,
    newest: Mapping[int, int] | None = None,
    policy: Path | None = None,
) -> dict:
    """Put the folders of ``score_shard`` together in the new folder ``out``.

    The newest attempt of a shard counts, also if it did not finish: an earlier result never
    stands in for it. ``newest`` is the number of the last attempt that was started, for each
    shard where you know it, so that one counts even if it left nothing behind.

    The answer has ``results``, one for each start with a result in the order of the plan,
    ``missing``, the other seeds, and ``unfinished``, the numbers of the shards that did not
    end well. ``rate`` is the share of fair starts that passed. It is ``None`` unless
    ``complete`` is true. ``vuer-lab verify`` judges ``out`` again.

    ``out`` is also a folder for a DreamLake Source: a page with the score, a square for
    each start, and every start with its curves and its playback. ``policy`` is the file
    that was scored, to keep a copy there.
    """
    try:
        from dreamlake_eval import manifest, merge_reports, write_aggregate
    except ImportError as error:
        raise ValueError("Merging shards needs vuer-lab[eval]") from error
    plan, out = _check(plan), Path(os.path.realpath(out))
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} is in use. Choose a new folder")
    if policy is not None and _describe_policy(policy) != plan["policy"]:
        raise ValueError(f"{policy} is not the policy of {plan['name']}")
    found = {}
    for run in map(Path, runs):
        place, report = _read(plan, run)
        if place in found:
            raise ValueError(f"{run} and {found[place][0]} are the same attempt")
        found[place] = run, report
    last = _last(plan, found, newest or {})
    context = _shared_context(plan, found)
    suites = {
        _job(shard): make_suite(plan["task"], seeds, context)
        for shard, seeds in enumerate(plan["shards"])
    }
    declared = manifest(plan["name"], suites)
    counted = [place for place in last.items() if place in found]
    merge_reports(declared, [found[place][1] for place in counted])  # or it refuses

    folders = (out, *out.parents)
    ours = [folder for folder in folders if not folder.exists()]
    owner = next(folder for folder in folders if folder.exists()).stat()
    (out / LEDGER).mkdir(parents=True)
    for folder in (out, out / LEDGER):
        folder.chmod(0o700)
    (out / PLAN).write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    for (shard, number), (run, report) in found.items():
        to = _kept(out, shard, number)
        to.mkdir(parents=True)
        shutil.copyfile(run / LEDGER / "events.jsonl", to / "events.jsonl")
        (to / "eval.json").write_text(json.dumps(report), encoding="utf-8")
    made = write_aggregate(
        declared,
        [_kept(out, *place) / "eval.json" for place in counted],
        out,
        metrics=[],
    )
    answer = _answer(plan, made, last)
    if answer["rate"] is not None:
        (out / REWARD_FILE).write_text(f"{answer['rate']}\n")
    try:
        write_pages(plan, out, answer, [found[p][0] for p in sorted(counted)], policy)
    except Exception as error:  # the score is there, and ``verify`` can read it
        tell(f"The pages in {out} are not complete: {error!r}")
    if _is_root():
        give_to(owner, (*out.rglob("*"), out, *ours), stacklevel=3)
    return answer


def _answer(plan, made, last):
    """What ``merge_shards`` returns, from the merged report."""
    rows = {(row["jobId"], row["trialId"]): row["attempt"] for row in made["rows"]}
    results, missing = [], []
    for shard, seeds in enumerate(plan["shards"]):
        for seed in seeds:
            ended = rows[_job(shard), f"seed-{seed}"]
            if ended is None or ended["execution"] in _OPEN:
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
    done = {job["jobId"] for job in made["jobs"] if job["complete"]}
    unfinished = [n for n in range(len(plan["shards"])) if _job(n) not in done]
    complete = not unfinished and not missing
    return {
        "name": plan["name"],
        "complete": complete,
        "rate": pass_rate([r["verdict"] for r in results]) if complete else None,
        "results": results,
        "missing": missing,
        "unfinished": unfinished,
    }


def _count(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a whole number from 1")
    return value


def _describe_policy(policy):
    if is_agent(policy):
        return {"agent": str(policy)}
    policy = Path(policy)
    if policy.suffix not in (".py", ".pt") or not policy.is_file():
        raise ValueError(
            "A plan needs a .py policy file, a policy.pt, nop, oracle or oracle:NAME, "
            f"not {policy}"
        )
    return {"file": policy.name, "digest": _exact(policy)}


def _describe_inputs(inputs):
    for name, file in inputs.items():
        if not isinstance(file, Path) or not file.is_file():
            raise ValueError(
                f"The input {name} must be the Path of a file, not {file!r}: a plan "
                "knows only what is in files"
            )
    return {name: _exact(file) for name, file in inputs.items()}


def _exact(file):
    if file.is_symlink():  # a policy's process takes none either
        raise ValueError(f"{file} is a link. Pass the file it points to")
    if (found := digest(file)) == NOT_READ:
        raise ValueError(f"{file} cannot be read")
    return found


def _identity(plan):
    """One digest over the plan, which each ledger keeps."""
    text = json.dumps(plan, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def _job(shard):
    return f"shard-{shard:03}"


def _kept(out, shard, attempt):
    return out / LEDGER / _job(shard) / f"attempt-{attempt}"


def _read(plan, run):
    """The shard and the attempt in a folder of ``score_shard``, and its report."""
    from dreamlake_eval import replay

    journal, known = run / LEDGER / "events.jsonl", run / LEDGER / "eval.json"
    try:
        os.lstat(journal)
    except (FileNotFoundError, NotADirectoryError) as error:
        raise ValueError(
            f"{run} has no {LEDGER}/events.jsonl. If its attempt left nothing behind, "
            "leave the folder out and give the number of the attempt in newest"
        ) from error
    except OSError as error:
        raise ValueError(f"{run} cannot be read: {error}") from error
    try:
        if journal.is_symlink():
            raise ValueError("events.jsonl is a link")
        report = replay(journal, allow_truncated_tail=True)
        # Each event is stored before the report, so the report can only be behind.
        if (
            known.exists()
            and json.loads(known.read_bytes())["sequence"] > report["sequence"]
        ):
            raise ValueError("the end of events.jsonl is missing. Copy it again")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{run} cannot be read: {error}") from error
    jobs = {_job(shard): shard for shard in range(len(plan["shards"]))}
    if report["evaluationId"] != plan["name"] or report["jobId"] not in jobs:
        raise ValueError(f"{run} is not a part of {plan['name']}")
    shard, attempt = jobs[report["jobId"]], report["attemptNumber"]
    trials = report["trials"]
    if (
        any(trial["context"].get("plan") != _identity(plan) for trial in trials)
        or [trial["parameters"]["seed"] for trial in trials] != plan["shards"][shard]
        or attempt > plan["attempts"]
    ):
        raise ValueError(f"{run} ran by another plan of the name {plan['name']}")
    return (shard, attempt), report


def _last(plan, found, newest):
    """The number of the newest attempt of each shard, as far as anybody knows."""
    last = {}
    for shard, attempt in found:
        last[shard] = max(attempt, last.get(shard, 0))
    for shard, attempt in newest.items():
        if type(shard) is not int or not 0 <= shard < len(plan["shards"]):
            raise ValueError(f"newest names {shard!r}, which is not a shard's number")
        if _count("An attempt", attempt) > plan["attempts"]:
            raise ValueError(f"{plan['name']} allows {plan['attempts']} attempts")
        last[shard] = max(attempt, last.get(shard, 0))
    return last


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
