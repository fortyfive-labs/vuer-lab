"""Evaluate a policy on DreamLake's compute. ``dl bundle run`` starts this.

An evaluation is a record: an ID, its plan, its run config, the names of its inputs' files,
and the folder of its pages. The record is stored before anything runs, so every computer with the
same login can wait for the evaluation, try missing shards again, or stop it. The pages are
in the private Source ``evaluations``. The records, what a shard gets and what it leaves are
in the private Source ``evaluation-files``.
"""

import argparse
import ast
import contextlib
import gzip
import hashlib
import json
import re
import secrets
import sys
import tarfile
import threading
import time
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from .agents import is_agent, solution
from .bundles import _read_bundle, task_folder
from .checkpoint import is_checkpoint, read
from .cli import _input, seed_list
from .config import draw_seeds
from .hosted_shard import RESULT, SCENE, scene_files, score
from .loading import OURS, requirements
from .pages import between, percent
from .plans import NAME, make_plan, merge_shards
from .playback import FOLDER, MODEL
from .runs import LEDGER, file_times, link, make_source, send
from .tested import SKIPPED, installed

PAGES, FILES = "evaluations", "evaluation-files"  # the two Sources
RECORDS, STOPPED = "plans", "cancelled"  # folders of FILES, by name of the evaluation
PAGE, ANSWER = "README.md", f"{LEDGER}/answer.json"  # of an evaluation, among its pages
SETTLE = 2  # seconds
SITE = "https://dreamlake.ai"
SHARDS, SIZE = 20, 5  # at most so many shards, and at least so many starts in each
MOST = 1000  # starts of one evaluation
TRIES, ATTEMPTS = 3, 100  # of a shard: while somebody waits for it, and in all
SAVED_S = 600  # a run has to save its files in this time
# For a bundle that does not say which MuJoCo it needs.
UNLISTED = {"mujoco": "4.2.0"}
LEFT_OUT = SKIPPED - {".dreamlake"}
RESOURCES, TIMEOUT_S = {"cpu": 4, "memory": "8GiB"}, 3600
SETS = ("compute", "resources", "timeout_s", "priority")  # in a run config


def read_config(path) -> dict:
    """The run config in a YAML file, checked: which machine does the work."""
    import yaml
    from dreamlake.lakeshore import RunConfig

    try:
        body = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path} is not YAML: {error}") from error
    if not isinstance(body, dict):
        raise ValueError(f"{path} needs lines such as `compute: team/connection`")
    if unknown := [str(name) for name in body if name not in SETS]:
        raise ValueError(
            f"{path} cannot set {', '.join(unknown)}. A run config has {', '.join(SETS)}"
        )
    try:
        RunConfig(**body)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    return body


class DreamLake:
    """The Sources and the compute of one namespace, with the login of this computer."""

    def __init__(self, owner: str):
        self.owner = owner

    def find(self, name: str) -> dict | None:
        """The record of an evaluation: the first one that was stored under its name."""
        import dreamlake.lakeshore as dls

        folder = f"{RECORDS}/{name}"
        try:
            found = self._at(FILES, folder).glob("*.json")
        except dls.SourceNotFound:
            return None
        if len(found) > 1:
            times = file_times(self.owner, FILES, folder)
            found.sort(key=lambda at: times[Path(at.path).name])
        if not found:
            return None
        with TemporaryDirectory() as to:
            return json.loads(found[0].download(to).read_text(encoding="utf-8"))

    def claim(self, record, *, alone: bool) -> dict:
        """Store a new record. Returns the one that counts, which somebody else may have
        stored at the same moment, unless nobody else can have this name (``alone``)."""
        name = record["plan"]["name"]
        with TemporaryDirectory() as made:
            _write(Path(made) / f"{record['id']}.json", record)
            send(made, self.owner, FILES, f"{RECORDS}/{name}")
        if alone:
            return record
        time.sleep(SETTLE)  # a file that comes after this has a later time, in seconds
        return self.find(name)

    def stop(self, name: str) -> None:
        with TemporaryDirectory() as made:
            _write(Path(made) / f"{name}.json", {"cancelled": True})
            send(made, self.owner, FILES, STOPPED)

    def stopped(self, name: str) -> bool:
        import dreamlake.lakeshore as dls

        try:
            return bool(self._at(FILES, STOPPED).glob(f"{name}.json"))
        except dls.SourceNotFound:
            return False

    def read(self, folder: str, file: str) -> bytes | None:
        """A file among the pages of an evaluation."""
        import dreamlake.lakeshore as dls

        with TemporaryDirectory() as to:
            try:
                return (self._at(PAGES, folder) / file).download(to).read_bytes()
            except dls.SourceNotFound:
                return None

    def show(self, folder: str, *parts: Path) -> None:
        """Put the pages of an evaluation there, one part after the other."""
        make_source(self.owner, PAGES, overview=True)
        for part in parts:
            send(part, self.owner, PAGES, folder)

    def keep(self, digest: str, name: str, write) -> None:
        """Keep a file under its digest. ``write`` makes it, if it is not there yet."""
        import dreamlake.lakeshore as dls

        folder = digest[7:23]
        try:
            if self._at(FILES, folder).glob(name):
                return
        except dls.SourceNotFound:
            pass
        make_source(self.owner, FILES)
        with TemporaryDirectory() as made:
            write(Path(made) / name)
            send(made, self.owner, FILES, folder)

    def fetch(self, digest: str, name: str, to: Path) -> Path:
        return (self._at(FILES, digest[7:23]) / name).download(to)

    def compute(self) -> str | None:
        """The compute connection that is chosen where this runs, for other computers."""
        from dreamlake.lakeshore.login import place, resolve

        session = resolve()
        return session.compute or "/".join(place(session.url) or ()) or None

    def submit(self, record, shard, attempt) -> str:
        """Start one attempt of a shard. If it has started before, this finds its run."""
        import dreamlake.lakeshore as dls

        def kept(digest, name):
            return self._at(FILES, digest[7:23]) / name

        plan, config = record["plan"], record["config"]
        policy = plan["policy"]
        needs = " ".join(
            f"'{name}{'[eval]' if name == 'vuer-lab' else ''}=={version}'"
            for name, version in plan["packages"].items()
        )
        run = dls.udf(
            config=dls.RunConfig(
                **config,
                root=True,  # so that the policy can be another user
                keep_files=False,
                run_setup=[f"uv pip install --system -q {needs}"],
            )
        )(score)
        try:
            return run.submit(
                plan,
                shard,
                attempt,
                kept(plan["bundle"]["files"], "bundle.tar.gz"),
                policy.get("agent") or kept(policy["digest"], policy["file"]),
                {
                    name: kept(digest, record["inputs"][name])
                    for name, digest in plan["inputs"].items()
                },
                dls.Output(f"{self.owner}/{FILES}/runs/{plan['name']}"),
                _key=self._key(record, shard, attempt),
            )
        except dls.Unsatisfiable as error:
            raise ValueError(
                f"{error}\n{config['compute']} cannot take this evaluation. --config "
                "FILE names other machines, with a line `compute: TEAM/CONNECTION`"
            ) from error

    def wait(self, run: str, record, to: Path) -> Path:
        """The folder that a shard left, in the new folder ``to``."""
        import dreamlake.lakeshore as dls

        where, gone = record["config"]["compute"], None
        try:
            dls.result(run, compute=where)
        except dls.ResultExpired as error:  # the files of a run stay
            gone = error
        if not self._unpack(run, where, RESULT, to):
            raise gone or dls.OutputsIncomplete(f"it left no {RESULT}", run_id=run)
        return to

    def scene(self, run: str, record, to: Path) -> None:
        """Add what every start of this shard needs of the scene to its folder."""
        self._unpack(run, record["config"]["compute"], SCENE, to)

    def _unpack(self, run, where, name, to):
        import dreamlake.lakeshore as dls

        for file in dls.outputs(run, SAVED_S, compute=where):
            if file.name == name:
                with TemporaryDirectory() as at:
                    with tarfile.open(file.download(at)) as archive:
                        archive.extractall(to, filter="data")
                return True
        return False

    def started(self, record, shard, attempt) -> str | None:
        import dreamlake.lakeshore as dls

        key = self._key(record, shard, attempt)
        return dls.find_run(key, compute=record["config"]["compute"])

    def cancel(self, run: str, record) -> bool:
        import dreamlake.lakeshore as dls

        return dls.cancel(run, compute=record["config"]["compute"])

    def page(self, folder: str) -> str:
        return f"{SITE}/{self.owner}/sources/{PAGES}/{folder}?view=visualize"

    def _at(self, source, folder=""):
        import dreamlake.lakeshore as dls

        return dls.Source("/".join(filter(None, (self.owner, source, folder))))

    def _key(self, record, shard, attempt):
        # Everybody who uses this compute shares the keys, so it starts with the owner.
        name = f"{self.owner}/{record['plan']['name']}/{record['id']}"
        return f"{name}/shard-{shard}/attempt-{attempt}"


def start(
    lake: DreamLake,
    bundle,
    task: str,
    policy,
    *,
    name: str | None = None,
    episodes: int = 20,
    seeds=None,
    inputs: Mapping[str, Path] | None = None,
    config: Mapping | None = None,
) -> dict:
    """The record of a new evaluation, or of the one that has this ``name`` already.

    ``config`` is a run config, see ``read_config``. Without ``seeds`` the starts are drawn
    here, when the policy is fixed.
    """
    _check_task(bundle, task)
    inputs, config = dict(inputs or {}), dict(config or {})
    if "resources" in config:
        config["resources"] = RESOURCES | (config["resources"] or {})
    policy = _check_policy(bundle, task, policy, inputs)
    count = len(seeds) if seeds else episodes
    if not 1 <= count <= MOST:
        raise ValueError(f"An evaluation has 1 to {MOST} starts, not {count}")
    plan = make_plan(
        bundle,
        task,
        policy,
        seeds or draw_seeds(episodes),
        name=name or f"{task}-{secrets.token_hex(4)}",
        inputs=inputs,
        starts="given" if seeds else "drawn",
        size=max(SIZE, ceil(count / SHARDS)),
        attempts=ATTEMPTS,
        packages=installed(OURS) | _packages(bundle),
    )
    if name and (found := lake.find(name)):
        return _same(lake, found, plan, config)
    made = {
        "id": secrets.token_hex(8),
        "plan": plan,
        "config": {
            "timeout_s": TIMEOUT_S,
            "resources": RESOURCES,
            **config,
            "compute": config.get("compute") or lake.compute(),
        },
        "inputs": {key: file.name for key, file in inputs.items()},
        "folder": f"{plan['task']}/{plan['name']}",
    }
    digest = plan["bundle"]["files"]
    lake.keep(digest, "bundle.tar.gz", lambda to: pack(Path(bundle), to))
    files = [(plan["inputs"][key], file) for key, file in inputs.items()]
    if isinstance(policy, Path):
        files.append((plan["policy"]["digest"], policy))
    for digest, file in files:
        lake.keep(digest, file.name, lambda to, file=file: link(file, to))
    record = _same(lake, lake.claim(made, alone=name is None), plan, config)
    if record["id"] == made["id"]:  # else its own computer stores the pages
        with TemporaryDirectory() as out:
            merge_shards(plan, [], out)
            lake.show(record["folder"], Path(out))
    return record


def _packages(bundle) -> dict[str, str]:
    """What the container must have beside Vuer Lab: the versions that the bundle pins."""
    pins = {}
    for line, need in requirements(bundle).items():
        exact = re.fullmatch(r"==([^*,]+)", str(need.specifier)) if need else None
        if exact and not (need.extras or need.marker):
            pins[need.name] = exact[1]
        else:
            said = f"requirements.txt: {line} is no NAME==VERSION, so it is left out"
            print(said, file=sys.stderr)
    own = any(name.lower().startswith("mujoco") for name in pins)
    return pins if own else UNLISTED | pins


def _same(lake, found, plan, config):
    """The record that was found under a name, if it is of the evaluation that is asked for."""
    name, differ = plan["name"], _differ(found["plan"], plan)
    if config != {key: found["config"].get(key) for key in config}:
        differ.append("run config")
    if differ:
        raise ValueError(
            f"There is an evaluation {name} already, with other {', '.join(differ)}. "
            "Choose another name"
        )
    if lake.stopped(name):
        raise ValueError(
            f"{name} was cancelled. `dl bundle result {name}` shows what it has, and "
            "another name starts a new evaluation"
        )
    return found


def finish(lake: DreamLake, record, say, scored) -> dict:
    """Wait for all shards, and try those again that did not get to an end.

    Returns what ``merge_shards`` returns, with ``ended``, which says why a shard has no
    result. ``scored`` gets the same before the pages are stored, which takes longer.
    """
    plan, folder = record["plan"], record["folder"]
    if answer := _finished(lake, folder):
        scored(answer)
        return answer
    with TemporaryDirectory() as at:
        at = Path(at)
        shards = _follow(lake, record, at, say, range(len(plan["shards"])), TRIES)
        # Somebody else who waits may have started what this one has given up.
        while later := [
            shard
            for shard, (last, run, _) in shards.items()
            if run is None and lake.started(record, shard, last + 1)
        ]:
            shards |= _follow(lake, record, at, lambda *done: None, later, 0)
        _scenes(lake, record, shards)
        policy = plan["policy"]
        if file := policy.get("file"):
            file = lake.fetch(policy["digest"], file, at / "policy")
        answer = merge_shards(
            plan,
            [run for _, run, _ in shards.values() if run],
            at / "pages",
            newest={shard: last for shard, (last, _, _) in shards.items() if last},
            policy=file,
        )
        ended = {str(shard): why for shard, (_, _, why) in shards.items() if why}
        answer["ended"] = dict(sorted(ended.items()))
        scored(answer)
        # Whoever reads the answer later does not store the pages again. So it is the last,
        # and says to which pages it belongs: somebody else may store theirs just now.
        page = at / "pages" / PAGE
        page = _digest(page.read_bytes()) if page.exists() else None
        _write(at / "last" / ANSWER, {"page": page, "answer": answer})
        lake.show(folder, at / "pages", at / "last")
    return answer


def _finished(lake, folder):
    """The answer of a complete evaluation, if its pages are there too."""
    known = lake.read(folder, ANSWER)
    if known is None:
        return None
    known = json.loads(known)
    if not known["answer"]["complete"]:
        return None
    page = lake.read(folder, PAGE)
    return known["answer"] if page and _digest(page) == known["page"] else None


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _scenes(lake, record, shards):
    """Get the files of the scenes that the starts need, each from one shard."""
    known = set()
    for shard, (attempt, run, _) in sorted(shards.items()):
        if run is None:
            continue
        needed, model = set().union(*scene_files(run).values()), run / FOLDER / MODEL
        for last in (False, True):
            if not needed - known - {at.name for at in model.glob("*")}:
                break
            try:
                lake.scene(lake.started(record, shard, attempt), record, run)
            except Exception as error:
                if last:  # the score is there, and the pages name what is missing
                    _tell(f"The scene of some starts could not be loaded: {error}")
        known |= {at.name for at in model.glob("*")}


CANCELLED = "it was cancelled, and only another name starts a new evaluation"


def _follow(lake, record, at, say, numbers, most):
    """For each of these shards its last attempt, the folder that this left, and else why not.

    A shard that was lost is tried again, ``most`` times at most.
    """
    import dreamlake.lakeshore as dls

    # The platform lost the run, or it ended before any code of the policy ran. A crash of
    # the scorer itself is a PlatformError too. What a policy uses up has other names.
    again = (
        dls.InputError,
        dls.OutputsIncomplete,
        dls.PlatformError,
        dls.SetupFailed,
        dls.WorkerLost,
    )
    plan, done, over = record["plan"], SimpleQueue(), threading.Event()
    name = plan["name"]
    if lake.stopped(name):
        over.set()

    def follow(shard):
        runs, why = _runs(lake, record, shard), None
        attempt, tries = len(runs), 0
        run = runs[-1] if runs else None
        while True:
            if run is None:
                if tries == most or attempt == plan["attempts"]:
                    return attempt, None, why
                if over.is_set() or (tries and lake.stopped(name)):
                    return attempt, None, why or CANCELLED
                attempt, tries = attempt + 1, tries + 1
                run = _begin(lake, record, shard, attempt)
            try:
                to = at / f"shard-{shard}-{attempt}"
                return attempt, lake.wait(run, record, to), None
            except dls.RunCancelled:
                over.set()  # nothing else starts any more
                return attempt, None, CANCELLED
            except again as error:
                why, run = str(error), None
            except (dls.RemoteError, dls.ResultExpired) as error:
                return attempt, None, str(error)

    def work(shard):
        try:
            done.put((shard, follow(shard), None))
        except BaseException as error:
            done.put((shard, None, error))

    for shard in numbers:  # as daemons, so that Ctrl-C need not wait for them
        threading.Thread(target=work, args=(shard,), daemon=True).start()
    found = {}
    while len(found) < len(numbers):
        shard, ended, error = done.get()
        if error is not None:
            raise error
        found[shard] = ended
        say(sum(len(plan["shards"][n]) for n in found), sum(map(len, plan["shards"])))
    return found


def _runs(lake, record, shard):
    """The runs of a shard so far, one for each attempt."""
    runs = []
    while run := lake.started(record, shard, len(runs) + 1):
        runs.append(run)
    return runs


def _begin(lake, record, shard, attempt):
    """Start an attempt. Either this sees that somebody cancels, or they see this run."""
    run = lake.submit(record, shard, attempt)
    if lake.stopped(record["plan"]["name"]):
        lake.cancel(run, record)
    return run


def submit(lake: DreamLake, record) -> None:
    """Start the first attempt of every shard, without waiting for any."""
    with ThreadPoolExecutor(SHARDS) as pool:
        shards = range(len(record["plan"]["shards"]))
        list(pool.map(lambda shard: _begin(lake, record, shard, 1), shards))


def cancel(lake: DreamLake, record) -> int:
    """Stop every shard that has not ended, and start none any more. Returns how many."""
    if _finished(lake, record["folder"]):
        return 0
    lake.stop(record["plan"]["name"])

    def end(shard):
        runs = _runs(lake, record, shard)
        return bool(runs) and lake.cancel(runs[-1], record)

    with ThreadPoolExecutor(SHARDS) as pool:
        return sum(pool.map(end, range(len(record["plan"]["shards"]))))


def report(plan, answer) -> str:
    """The score of an evaluation, as a person reads it."""
    policy, results = plan["policy"], answer["results"]
    digest = f"  {policy['digest'][:19]}…" if "digest" in policy else ""
    rows = [
        ("Evaluation", plan["name"]),
        ("Task", plan["bundle"]["ref"] or plan["task"]),
        ("Policy", (policy.get("file") or policy["agent"]) + digest),
        ("Starts", "drawn at random" if plan["starts"] == "drawn" else "given"),
    ]
    verdicts = Counter(result["verdict"] for result in results)
    passed, fair = verdicts["passed"], verdicts["passed"] + verdicts["failed"]
    planned = len(results) + len(answer["missing"])
    if not answer["complete"]:
        text = f"not finished, {len(results)} of {planned} starts have a result"
        rows.append(("Score", text))
    elif answer["rate"] is None:
        rows.append(("Score", "none, no start was a fair one"))
    else:
        text = f"{passed} of {fair} starts passed, {percent(answer['rate'])}"
        rows.append(("Score", f"{text} ({between(passed, fair)})"))
    if unfair := verdicts["not_evaluated"]:
        rows.append(("Not counted", f"{unfair} starts that were not fair"))
    failed = [r["reason"] or "none" for r in results if r["verdict"] == "failed"]
    kinds = Counter(reason.partition(": ")[0] for reason in failed)
    if kinds:
        text = ", ".join(f"{kind} {count}" for kind, count in kinds.most_common())
        rows.append(("Failed", " ".join(text.split())[:200]))
    if example := next((r for r in failed if r.startswith("policy_error: ")), None):
        rows.append(("For example", " ".join(example.split())[14:300]))
    for why in dict.fromkeys(answer["ended"].values()):
        count = sum(1 for other in answer["ended"].values() if other == why)
        rows.append(("Ended early", f"{count} runs: {' '.join(why.split())[:400]}"))
    return "\n".join(f"{name:<12}{text}" for name, text in rows)


def _check_task(bundle, task):
    _, _, entries = _read_bundle(bundle)
    if entries.get(task, {}).get("kind") != "task":
        names = [name for name, entry in entries.items() if entry["kind"] == "task"]
        raise ValueError(
            f"{task!r} is not a robot task of this bundle. "
            + (f"It has {', '.join(names)}" if names else "It has none")
        )
    try:
        task_folder(bundle, task)
    except ValueError as error:
        raise ValueError(
            f"{task!r} has no instruction.md. Only robot tasks that are written as text can "
            "be evaluated this way"
        ) from error


def _check_policy(bundle, task, policy, inputs):
    """What ``make_plan`` takes as the policy. What cannot run is refused here already."""
    if bad := [name for name in inputs if not name.isidentifier()]:
        raise ValueError(
            f"An input is an argument of Policy, and {bad[0]!r} cannot be the name of one"
        )
    if is_agent(policy):
        kind, _, name = str(policy).partition(":")
        if kind == "oracle":
            folder = task_folder(bundle, task)[1]
            solution(
                SimpleNamespace(task_provider=SimpleNamespace(folder=folder)),
                name or None,
            )
        return str(policy)
    policy = Path(policy)
    if policy.suffix not in (".py", ".pt") or not policy.is_file():
        raise ValueError(
            f"The policy is a .py file, a policy.pt, oracle or nop, not {policy}"
        )
    if is_checkpoint(policy):
        if inputs:
            raise ValueError(f"{policy.name} takes no --input")
        read(policy)
        return policy
    try:
        ast.parse(policy.read_bytes(), str(policy))
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"{policy} is not Python: {error}") from error
    return policy


def _differ(plan, made):
    """What a person chose differently. The seeds only count if they were given."""
    keys = ("task", "bundle", "policy", "inputs")
    found = [key for key in keys if plan[key] != made[key]]
    seeds, other = (sum(each["shards"], []) for each in (plan, made))
    drawn = plan["starts"] == made["starts"] == "drawn"
    if (len(seeds) if drawn else seeds) != (len(other) if drawn else other):
        found.append("starts")
    return found


def pack(folder, to):
    """The same bytes for the same files, whenever this runs. Leaves out what is no part of
    a bundle, such as what Python has compiled."""
    with (
        open(to, "wb") as file,
        gzip.GzipFile("", "wb", 6, file, mtime=0) as packed,
        tarfile.open(fileobj=packed, mode="w") as archive,
    ):
        for path in sorted(folder.rglob("*")):
            if not LEFT_OUT.isdisjoint(path.relative_to(folder).parts):
                continue
            about = archive.gettarinfo(path, path.relative_to(folder).as_posix())
            about.mtime = about.uid = about.gid = 0
            about.uname = about.gname = ""
            if about.isreg():
                with open(path, "rb") as data:
                    archive.addfile(about, data)
            else:
                archive.addfile(about)


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", "utf-8")


def main(words=None) -> int:
    parser = argparse.ArgumentParser(prog="dl bundle")
    parser.add_argument("--owner", required=True, help="the namespace of the Sources")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("bundle", type=Path, help="the folder of a checkout")
    run.add_argument("task")
    run.add_argument("policy")
    run.add_argument("--episodes", type=int, default=20)
    run.add_argument("--seeds", type=seed_list)
    run.add_argument("--input", type=_input, action="append", default=[])
    run.add_argument("--name")
    run.add_argument("--config", type=Path)
    run.add_argument("--detach", action="store_true")
    for name in ("result", "cancel"):
        commands.add_parser(name).add_argument("name")
    for name in ("run", "result"):
        commands.choices[name].add_argument("--json", action="store_true")
    args = parser.parse_args(words)
    try:
        return _main(args)
    except KeyboardInterrupt:
        print("\nStopped waiting", file=sys.stderr)
        return 130
    except (ValueError, OSError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _main(args):
    lake = DreamLake(args.owner)
    if args.command == "run":
        record = start(
            lake,
            args.bundle,
            args.task,
            args.policy,
            name=args.name,
            episodes=args.episodes,
            seeds=args.seeds,
            inputs=dict(args.input),
            config=args.config and read_config(args.config),
        )
    elif not NAME.fullmatch(args.name) or not (record := lake.find(args.name)):
        raise ValueError(f"{lake.owner} has no evaluation {args.name}")
    plan, page = record["plan"], lake.page(record["folder"])
    name = plan["name"]
    if args.command == "cancel":
        print(f"{name}: {cancel(lake, record)} runs stopped")
        return 0
    starts, where = sum(map(len, plan["shards"])), record["config"]["compute"]
    _tell(f"{name}: {starts} starts in {len(plan['shards'])} runs on {where}")
    # The platform would send the project of the folder where somebody works along.
    with TemporaryDirectory() as empty, contextlib.chdir(empty):
        if args.command == "run" and args.detach:
            submit(lake, record)
            if args.json:
                print(json.dumps({"name": name, "page": page}))
            else:
                print(
                    f"`dl bundle result {name}` waits for the score and fills the page"
                )
                print(f"Page        {page}")
            return 0
        try:
            answer = finish(
                lake,
                record,
                _progress,
                lambda answer: args.json or print(report(plan, answer), flush=True),
            )
        except KeyboardInterrupt:
            _tell(
                f"\nRuns that have begun go on without this computer. `dl bundle result "
                f"{name}` waits for the score, and `dl bundle cancel {name}` stops them"
            )
            return 130
    print(json.dumps(answer | {"page": page}) if args.json else f"Page        {page}")
    return 0 if answer["complete"] else 1


def _tell(text):
    """What happens now. The result alone is in the standard output."""
    print(text, file=sys.stderr, flush=True)


def _progress(done, planned):
    """One line that changes in a terminal, and nothing but the last in a file."""
    if sys.stderr.isatty():
        end = "\n" if done == planned else ""
        print(
            f"\r{done} of {planned} starts done", end=end, file=sys.stderr, flush=True
        )
    elif done == planned:
        _tell(f"{done} of {planned} starts done")


if __name__ == "__main__":
    sys.exit(main())
