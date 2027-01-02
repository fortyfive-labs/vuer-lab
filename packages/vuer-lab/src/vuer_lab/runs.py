"""Evaluate a policy on a task and keep the ledger, or judge a finished run again."""

import hashlib
import json
import os
import shutil
import subprocess
import warnings
from collections.abc import Mapping, Sequence
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .agents import is_agent, solution
from .bundles import _task_id
from .checkpoint import refuse_other_spaces
from .closed import RUN as LEDGER
from .closed import refuse_open_files
from .config import check_seeds
from .dash import dash_episodes
from .episodes import run_seed
from .playback import FOLDER as PLAYBACK
from .playback import Track
from .policy_process import PolicyProcess, _is_root
from .remote_policy import RemotePolicy
from .tasks.scoring import BROKE, SCORE, VERIFIER, Ledger, judge
from .tested import describe_files, digest

PLAN = f"{LEDGER}/plan.json"  # only in the folder of an evaluation that ran in shards
REWARD_FILE = "reward.txt"
STARTS = ("practice", "given", "drawn")
BATCH = 1000  # files that ``dl`` takes at once


def _digest(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _describe(env, policy):
    """What exactly was tested, for the record. Fails if there is no such policy."""
    host = getattr(env, "unwrapped", env)
    about, file = {"step_s": host.cfg.scene.step_dt}, None
    name = str(getattr(policy, "file", ""))
    if isinstance(policy, RemotePolicy):
        policy.prepare(env)
        policy.connect()
        about["policy"] = policy.name
    elif is_agent(name):
        about["agent"] = name
        file = None if name == "nop" else solution(env, name.partition(":")[2] or None)
    else:
        file = policy.file
        if not file.is_file():
            raise FileNotFoundError(
                f"Expected a policy file, nop or oracle, not {name}"
            )
    if file is not None:
        about |= {"policy_file": file.name, "policy": _digest(file)}
    if host.scoring and host.scoring.folder:
        folder = host.scoring.folder
        about |= {
            "score": _digest(folder / SCORE),
            "verifier": _digest(folder / VERIFIER),
        }
    return about


def make_suite(task, seeds, context) -> dict:
    """The starts of a run as ``dreamlake_eval`` declares them, each with the context."""
    trials = [
        {
            "id": f"seed-{seed}",
            "nodeId": f"{task}[seed-{seed}]",  # a column for each start
            "caseId": task,
            "selection": "selected",
            "parameters": {"seed": seed},
            "context": context,
        }
        for seed in seeds
    ]
    return {
        "schemaVersion": "dreamlake.eval/v1",
        "kind": "suite",
        "suiteId": task,
        "trials": trials,
        "collection": {"complete": True, "observations": []},
        "source": {"provider": "local"},
    }


class _Record:
    """The folder of a run: the ledger, and the share of fair starts that passed."""

    def __init__(self, out, task, seeds, context, shard=None):
        try:
            from dreamlake_eval import Recorder
        except ImportError as error:
            raise ValueError("Storing a run needs vuer-lab[eval]") from error
        out = Path(os.path.realpath(out))
        self.reward, self.folder = out / REWARD_FILE, out / LEDGER
        if self.folder.exists() or self.reward.exists():
            raise FileExistsError(f"{out} already holds a run. Choose a new folder")
        self.suite = make_suite(task, seeds, context)
        self.id, job, attempt = shard or (str(uuid4()), "local", 1)
        folders = (out, *out.parents)
        self.ours = [folder for folder in folders if not folder.exists()]
        self.owner = next(folder for folder in folders if folder.exists()).stat()
        out.mkdir(parents=True, exist_ok=True)
        if self.ours:
            out.chmod(0o700)  # it would tell the next policy about its starts
        self.recorder = Recorder(
            self.suite,
            self.folder,
            run_id=self.id,
            job_id=job,
            attempt_id=f"attempt-{attempt}",
            attempt_number=attempt,
        )
        self.folder.chmod(0o700)
        (self.folder / "events.jsonl").chmod(0o600)
        self.reward.touch(0o600)
        self.reward.write_text("0\n")  # stands if a policy manages to end this process
        self.show()  # DreamLake finds the folder by cicd.json, also if this process is killed

    def close(self, verdicts, stopped=None):
        """Every policy has ended. Only the owner of the folder can open the results.

        A scorer that is root in a container gives them to whoever owns the place that
        it wrote them to, such as you outside of the container.
        """
        if stopped is None:
            self.recorder.finish()
        else:
            told = isinstance(stopped, (KeyboardInterrupt, SystemExit))
            self.recorder.finish(exit_code=2, interrupted=told)
        self.show()
        rate = pass_rate(verdicts)
        if stopped is None and rate is not None:
            self.reward.write_text(f"{rate}\n")
        else:
            self.reward.unlink()  # nothing was measured, which is not a 0
        if _is_root():
            self._hand_over()

    def _hand_over(self):
        names = ("aggregate.json", "cicd.json", ".dreamrc")
        out, wrote = self.folder.parent, [self.folder, self.reward]
        wrote += [out / name for name in (*names, *self.views)]
        wrote.append(out / PLAYBACK)
        inside = [file for path in wrote if path.is_dir() for file in path.rglob("*")]
        give_to(self.owner, (*inside, *filter(Path.exists, wrote), *self.ours))

    def show(self):
        """Write the report and the heatmaps that DreamLake's Evaluations and Sources read."""
        from dreamlake_eval import manifest, write_aggregate

        out, report = self.folder.parent, self.recorder.snapshot()
        metrics = {
            name
            for trial in report["trials"]
            for name in (trial["attempt"] or {}).get("metrics", ())
        }
        plan = manifest(report["runId"], {report["jobId"]: self.suite})
        made = write_aggregate(
            plan, [self.folder / "eval.json"], out, metrics=sorted(metrics)
        )
        self.views = [view["directory"] for view in made["views"]]


def give_to(owner: os.stat_result, paths, stacklevel=5) -> None:
    """As root: give these files and folders to the owner of another one."""
    try:
        for path in paths:
            os.chown(path, owner.st_uid, owner.st_gid, follow_symlinks=False)
    except OSError as error:  # as on some network folders
        warnings.warn(f"The results stay with root: {error}", stacklevel=stacklevel)


def pass_rate(verdicts) -> float | None:
    """The share of fair starts that passed, or ``None`` without a fair start."""
    fair = [verdict for verdict in verdicts if verdict != "not_evaluated"]
    return sum(verdict == "passed" for verdict in fair) / len(fair) if fair else None


def run_evaluation(
    env,
    policy,
    seeds: Sequence[int],
    *,
    out=None,
    dash: str | None = None,
    context: Mapping | None = None,
    starts: str = "given",
    max_steps: int | None = None,
    name: str | None = None,
    shard: tuple[str, str, int] | None = None,
    playback: bool = False,
    say=lambda result: None,
) -> list[dict]:
    """Run a policy from each start, and judge it: a policy file, the ``policy.pt`` of
    ``vuer-lab train``, an agent or a ``RemotePolicy``.

    ``out`` is a new folder for the ledger and ``reward.txt``, the share of fair starts
    that passed. DreamLake can show that folder as it is. ``dash`` is
    ``NAMESPACE/PROJECT``: every episode becomes one Dash run there, with its curves, and
    the ledger keeps its address. ``context`` is stored with every trial, for example the exact versions
    of the task and the environment. ``name`` is what the task is called there, instead
    of its ID. ``say`` is called with each result. ``shard`` is for ``vuer_lab.plans``: the
    name of the evaluation that this run is a part of, the name of the part, and which
    attempt this is. ``playback`` also keeps where everything was at every step, and the
    scene, for the pages that ``merge_shards`` makes.

    ``starts`` is stored as you give it and says where the seeds are from: ``"practice"``
    for the ones that everybody uses, 0 and up, ``"drawn"`` for ``draw_seeds``, and
    otherwise ``"given"``. A policy can know the starts of practice by heart.

    As root, this refuses to start while the policy could open the files that tell how it
    is judged, or an earlier run beside ``out``.
    """
    host = getattr(env, "unwrapped", env)
    seeds = check_seeds("seeds", seeds)
    if not seeds:
        raise ValueError("Specify at least one start")
    if starts not in STARTS:
        raise ValueError(f"starts is one of {', '.join(STARTS)}, not {starts!r}")
    if not isinstance(policy, (PolicyProcess, RemotePolicy)):
        policy = PolicyProcess(policy)
    name = name or host.task_id
    context = {**(context or {}), "task": name, "starts": starts}
    context |= _describe(env, policy)
    if dash and out is None:
        raise ValueError("--dash needs --out: the ledger keeps the address of each run")
    refuse_other_spaces(env, policy)
    steps = max_steps or host.cfg.scene.episode_steps
    save_curves = dash_episodes(dash, name, len(seeds)) if dash else None
    refuse_open_files(env, policy, out)
    record = None
    if out is not None:
        context["tested"] = describe_files(host, policy, steps)
        record = _Record(out, name, seeds, context, shard)
    if playback and record and host.scoring:
        host.scoring.watch = Track(record.folder.parent / PLAYBACK)
    results, stopped = [], None
    try:
        for seed in seeds:
            trial = record and record.recorder.trial(f"seed-{seed}")
            if trial:
                trial.start()
            if host.scoring:
                host.scoring.trial = trial
            result = run_seed(env, policy, seed, steps)
            if "verdict" not in result:
                result |= _outcome(result)
            if host.scoring and host.scoring.watch:
                host.scoring.watch.save(f"seed-{seed}")
            if save_curves and host.scoring:
                try:
                    url = save_curves(record.id, result, host.scoring.ledger)
                except Exception as error:  # the score must not depend on a website
                    result["dash_error"] = f"{type(error).__name__}: {error}"
                else:
                    trial.artifact(url, name="Dash run")
                    result["dash"] = url
            if trial:
                trial.complete("completed", result["verdict"], reason=result["reason"])
                record.show()
            results.append(result)
            say(result)
    except BaseException as error:
        stopped = error
        raise
    finally:
        if host.scoring:
            host.scoring.trial = host.scoring.watch = None
        policy.close()
        if record:
            record.close([result["verdict"] for result in results], stopped)
    return results


def _outcome(result):
    """The verdict of a task that judges during the simulation."""
    if "error" in result:
        verdict, reason = judge(lambda _: ("failed", None), None, result["error"])
    elif result["success"] is None:
        verdict, reason = "not_evaluated", "no_verdict"
    else:
        verdict = "passed" if result["success"] else "failed"
        reason = None if result["success"] else "not_done"
    return {"verdict": verdict, "reason": reason, "results": {}}


def verify_run(out, verify, task: str | None = None) -> list[dict]:
    """Judge a finished run again from its ledger alone. Changes no file.

    Each result has the new ``verdict`` and ``reason``, and ``before``, the verdict that
    the run ended with. An episode that never ended is left out. ``out`` may also be the
    folder that ``vuer_lab.plans.merge_shards`` made.
    """
    results = []
    for trial, ledger in episodes(out):
        ran, attempt = trial["context"]["task"], trial["attempt"]
        if task is not None and _task_id(ran) != _task_id(task):
            raise ValueError(f"This run is of the task {ran}, not {task}")
        if attempt["execution"] != "completed":
            continue
        if ledger is None:
            raise ValueError(
                "This run has no numbers to judge: its task had no score.py"
            )
        reason = attempt.get("reason") or ""
        error = reason.removeprefix(BROKE) if reason.startswith(BROKE) else None
        verdict, reason = judge(verify, ledger, error)
        results.append(
            {
                "seed": trial["parameters"]["seed"],
                "verdict": verdict,
                "reason": reason,
                "results": ledger.results,
                "before": attempt["verdict"],
            }
        )
    return results


def episodes(out):
    """Each episode of a run that ended, with its ``Ledger``, or ``None`` without one."""
    ledgers = {}
    for event in chain.from_iterable(map(_events, _journals(out))):
        if event["type"] == "run.created":
            trials = {trial["id"]: trial for trial in event["snapshot"]["trials"]}
        elif event["type"] == "metric.samples":
            name = event["trialId"]
            if name not in ledgers:
                ledgers[name] = Ledger(trials[name]["context"]["step_s"])
            _extend(ledgers[name], event["samples"])
        elif event["type"] == "trial.finished":
            yield event["trial"], ledgers.pop(event["trial"]["id"], None)


def changed_scoring(out, folder) -> list[str]:
    """What has changed in the folder with the scoring code since the run, in words."""
    if not (journals := _journals(out)):
        return []
    created = next(_events(journals[0]))  # all shards have the same
    then, folder = created["snapshot"]["trials"][0]["context"], Path(folder)
    changed = []
    if then.get("score") != _digest(folder / SCORE):
        changed.append(
            f"{SCORE} has changed since the run, so the numbers are from the earlier one"
        )
    if then.get("verifier") != _digest(folder / VERIFIER):
        changed.append(f"{VERIFIER} has changed since the run")
    known = then.get("tested", {}).get("scoring_files")
    if not changed and known is not None and known != digest(folder):
        changed.append(f"A file beside {VERIFIER} has changed since the run")
    return changed


def upload(out, source: str) -> str:
    """Copy a finished run to ``NAMESPACE/SOURCE`` and return what ``dl`` says.

    The Source is made private if there is none, and if the run is a merged evaluation,
    that new Source gets a page with all of its evaluations. The run gets a folder of its own,
    ``TASK/`` and the start of its ID. For an evaluation in shards, that is its name and
    the start of the digest of its plan.
    """
    out = Path(out)
    namespace, slash, name = source.partition("/")
    if not (namespace and slash and name) or "/" in name:
        raise ValueError(f"Name the Source as NAMESPACE/SOURCE, not {source!r}")
    if not (out / "aggregate.json").is_file():
        raise ValueError(f"{out} is not a finished run of vuer-lab evaluate")
    report = json.loads((out / "aggregate.json").read_text(encoding="utf-8"))
    merged = (out / PLAN).is_file()
    make_source(namespace, name, overview=merged)
    row, run = report["rows"][0], report["evaluationId"]
    if merged or row["jobId"] != "local":  # two plans may have the same name
        run += "-" + row["context"]["plan"].removeprefix("sha256:")[:6]
        if not merged:
            run += f"/{row['jobId']}/{report['jobs'][0]['attemptId']}"
    else:
        run = run[:8]
    return send(out, namespace, name, f"{row['caseId']}/{run}")


def make_source(namespace: str, name: str, *, overview=False) -> None:
    """Make a private Source if there is none, perhaps with a page for all evaluations."""
    if shutil.which("dl") is None:
        raise ValueError("Uploading needs the DreamLake command, dl, and a login")
    at = ("--namespace", namespace)
    made = _dl("source", "create", name, "--visibility", "private", *at)
    if made.returncode and "already exists" not in made.stderr + made.stdout:
        raise ValueError(f"dl could not make {namespace}/{name}: {made.stderr.strip()}")
    if overview and not made.returncode:
        from .pages import OVERVIEW

        with TemporaryDirectory() as folder:
            (Path(folder) / ".dreamrc").write_text(OVERVIEW, encoding="utf-8")
            _dl("source", "upload", f"{folder}/.dreamrc", "--source", name, *at)


def send(out, namespace: str, name: str, folder: str) -> str:
    """Copy the files of ``out`` to a folder of a Source and return what ``dl`` says."""
    out, to = Path(out), ("--source", name, "--to", folder, "-r")
    files = [path for path in out.rglob("*") if path.is_file()]
    # The ones at the top are the last: what they name is there then.
    files.sort(key=lambda path: (-len(path.relative_to(out).parts), path))
    with TemporaryDirectory() as batches:
        for start in range(0, max(1, len(files)), BATCH):
            part = out
            if len(files) > BATCH:
                part = Path(batches, str(start))
                for path in files[start : start + BATCH]:
                    at = part / path.relative_to(out)
                    at.parent.mkdir(parents=True, exist_ok=True)
                    link(path, at)
            sent = _dl("source", "upload", str(part), *to, "--namespace", namespace)
            if sent.returncode:
                raise ValueError(f"dl could not upload {out}: {sent.stderr.strip()}")
    return (sent.stdout.strip() or sent.stderr.strip()).splitlines()[-1]


def file_times(namespace: str, name: str, folder: str) -> dict[str, tuple[str, str]]:
    """When each file of a folder in a Source was stored, in an order without ties."""
    words = ("--source", name, "--namespace", namespace, "--json")
    shown = _dl("source", "browse", folder, *words)
    if shown.returncode:
        raise ValueError(f"dl could not list {name}/{folder}: {shown.stderr.strip()}")
    files = {Path(at["path"]).name: at["modifiedAt"] for at in json.loads(shown.stdout)}
    return {file: (str(at), file) for file, at in files.items()}


def link(file, to) -> None:
    """The same file at another place, without a copy if that can be."""
    try:
        os.link(file, to)
    except OSError:
        shutil.copyfile(file, to)


def _dl(*words):
    return subprocess.run(["dl", *words], capture_output=True, text=True, check=False)


def _extend(ledger, samples):
    for values in zip(*samples.values(), strict=True):
        for name, value in zip(samples, values, strict=True):
            ledger.metric(name, value)
        ledger.next_step()


def _journals(out):
    """The ``events.jsonl`` of a run, or the one of each shard that counts."""
    out = Path(out)
    if not (out / PLAN).is_file():
        return [out / LEDGER / "events.jsonl"]
    report = json.loads((out / "aggregate.json").read_text(encoding="utf-8"))
    return [
        out / LEDGER / job["jobId"] / job["attemptId"] / "events.jsonl"
        for job in sorted(report["jobs"], key=lambda job: int(job["jobId"][6:]))
        if job["attemptId"]
    ]


def _events(path):
    # Not splitlines(), which also splits at characters that JSON leaves in a text.
    lines = path.read_text(encoding="utf-8").rstrip("\n").split("\n")
    for number, line in enumerate(lines, 1):
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            if number < len(lines):
                raise
            # The run was stopped in the middle of its last line.
