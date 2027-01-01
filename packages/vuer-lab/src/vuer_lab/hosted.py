"""Evaluate a policy on DreamLake's compute. ``dl bundle run`` starts this.

An evaluation has the folder TASK/NAME in the private Source ``evaluations``. The plan is
there before anything runs, so every computer with the same login can wait for the
evaluation, try missing shards again, or stop it. What a shard gets and what it leaves are
in the private Source ``evaluation-files``.
"""

import argparse
import ast
import contextlib
import gzip
import json
import secrets
import sys
import tarfile
import threading
from collections import Counter
from collections.abc import Mapping
from math import ceil
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory

from .agents import is_agent
from .bundles import _read_bundle, task_folder
from .cli import _input, seed_list
from .config import draw_seeds
from .hosted_shard import RESULT, score
from .pages import between, percent
from .plans import NAME, make_plan, merge_shards
from .runs import LEDGER, PLAN, link, make_source, send
from .tested import installed

PAGES, FILES = "evaluations", "evaluation-files"  # the two Sources
SETTINGS = f"{LEDGER}/run.json"  # its run config and the names of its inputs' files
ANSWER = f"{LEDGER}/answer.json"  # what ``merge_shards`` returned
STOPPED = f"{LEDGER}/cancelled.json"
SITE = "https://dreamlake.ai"
SHARDS, SIZE = 20, 5  # at most so many shards, and at least so many starts in each
MOST = 1000  # starts of one evaluation
# What the container must have. A task is written for one MuJoCo, and a plan names it.
SIMULATOR = {"mujoco": "4.2.0"}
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

    def find(self, name: str) -> str | None:
        """The folder TASK/NAME of an evaluation."""
        import dreamlake.lakeshore as dls

        try:
            found = self._at(PAGES).glob(f"*/{name}/{PLAN}")
        except dls.SourceNotFound:
            return None
        if len(found) > 1:
            places = ", ".join(at.path.removesuffix(f"/{PLAN}") for at in found)
            raise ValueError(f"There are several evaluations {name}: {places}")
        return found[0].path.removesuffix(f"/{PLAN}") if found else None

    def read(self, folder: str, file: str) -> dict | None:
        """A JSON file of an evaluation."""
        import dreamlake.lakeshore as dls

        with TemporaryDirectory() as to:
            try:
                at = (self._at(PAGES, folder) / file).download(to)
            except dls.SourceNotFound:
                return None
            return json.loads(at.read_text(encoding="utf-8"))

    def show(self, folder: str, out: Path) -> str:
        """Put the pages of an evaluation there. Returns their address, as ``dl`` says it."""
        make_source(self.owner, PAGES, overview=True)
        return send(out, self.owner, PAGES, folder)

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

    def submit(self, plan, settings, shard, attempt) -> str:
        """Start one attempt of a shard. If it has started before, this finds its run."""
        import dreamlake.lakeshore as dls

        def kept(digest, name):
            return self._at(FILES, digest[7:23]) / name

        policy = plan["policy"]
        needs = " ".join(
            f"'{name}{'[eval]' if name == 'vuer-lab' else ''}=={version}'"
            for name, version in plan["packages"].items()
        )
        run = dls.udf(
            config=dls.RunConfig(
                **settings["config"],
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
                    name: kept(digest, settings["inputs"][name])
                    for name, digest in plan["inputs"].items()
                },
                dls.Output(f"{self.owner}/{FILES}/runs/{plan['name']}"),
                _key=self._key(plan, shard, attempt),
            )
        except dls.Unsatisfiable as error:
            raise ValueError(
                f"{error}\n{settings['config']['compute']} cannot take this evaluation. "
                "--config FILE names other machines, with a line `compute: TEAM/CONNECTION`"
            ) from error

    def wait(self, run: str, settings, to: Path) -> Path:
        """The folder that a shard left, in the new folder ``to``."""
        import dreamlake.lakeshore as dls

        where = settings["config"]["compute"]
        dls.result(run, compute=where)
        files = [f for f in dls.outputs(run, compute=where) if f.name == RESULT]
        if not files:
            raise dls.OutputsIncomplete(f"run {run} left no {RESULT}", run_id=run)
        with tarfile.open(files[0].download(to / "archive")) as archive:
            archive.extractall(to / "run", filter="data")
        return to / "run"

    def started(self, plan, settings, shard, attempt) -> str | None:
        import dreamlake.lakeshore as dls

        key = self._key(plan, shard, attempt)
        return dls.find_run(key, compute=settings["config"]["compute"])

    def cancel(self, run: str, settings) -> bool:
        import dreamlake.lakeshore as dls

        return dls.cancel(run, compute=settings["config"]["compute"])

    def page(self, folder: str) -> str:
        return f"{SITE}/{self.owner}/sources/{PAGES}/{folder}?view=visualize"

    def _at(self, source, folder=""):
        import dreamlake.lakeshore as dls

        return dls.Source("/".join(filter(None, (self.owner, source, folder))))

    def _key(self, plan, shard, attempt):
        # Everybody who uses this compute shares the keys, so it starts with the owner.
        return f"{self.owner}/{plan['name']}/shard-{shard}/attempt-{attempt}"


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
) -> tuple[dict, dict, str]:
    """Write down a new evaluation, or find the one of this ``name``.

    Returns its plan, its settings and its folder. ``config`` is a run config, see
    ``read_config``. Without ``seeds`` the starts are drawn here, when the policy is fixed.
    """
    _check_task(bundle, task)
    inputs, config = dict(inputs or {}), dict(config or {})
    if "resources" in config:
        config["resources"] = RESOURCES | (config["resources"] or {})
    if is_agent(policy):
        policy = str(policy)
    else:
        _check_policy(policy := Path(policy))
    count = len(seeds) if seeds else episodes
    if not 1 <= count <= MOST:
        raise ValueError(f"An evaluation has 1 to {MOST} starts, not {count}")
    made = make_plan(
        bundle,
        task,
        policy,
        seeds or draw_seeds(episodes),
        name=name or f"{task}-{secrets.token_hex(2)}",
        inputs=inputs,
        starts="given" if seeds else "drawn",
        size=max(SIZE, ceil(count / SHARDS)),
        packages=installed(("vuer-lab", "vuer-env")) | SIMULATOR,
    )
    if folder := lake.find(made["name"]):
        plan, settings = lake.read(folder, PLAN), lake.read(folder, SETTINGS)
        differ = _differ(plan, made)
        if config and config != {key: settings["config"].get(key) for key in config}:
            differ.append("run config")
        if differ:
            raise ValueError(
                f"There is an evaluation {name} already, with other {', '.join(differ)}. "
                "Choose another name"
            )
        return plan, settings, folder
    config["compute"] = config.get("compute") or lake.compute()
    config.setdefault("timeout_s", TIMEOUT_S)
    config.setdefault("resources", RESOURCES)
    settings = {
        "config": config,
        "inputs": {key: file.name for key, file in inputs.items()},
    }
    digest = made["bundle"]["files"]
    lake.keep(digest, "bundle.tar.gz", lambda to: _pack(Path(bundle), to))
    files = [(made["inputs"][key], file) for key, file in inputs.items()]
    if isinstance(policy, Path):
        files.append((made["policy"]["digest"], policy))
    for digest, file in files:
        lake.keep(digest, file.name, lambda to, file=file: link(file, to))
    folder = f"{made['task']}/{made['name']}"
    with TemporaryDirectory() as out:
        merge_shards(made, [], out)
        _write(Path(out) / SETTINGS, settings)
        lake.show(folder, Path(out))
    return made, settings, folder


def finish(lake: DreamLake, plan, settings, folder, say, scored) -> dict:
    """Wait for all shards, and try those again that did not get to an end.

    Returns what ``merge_shards`` returns, with ``ended``, which says why a shard has no
    result. ``scored`` gets the same before the pages are stored, which takes longer.
    """
    answer = lake.read(folder, ANSWER)
    if answer and answer["complete"]:
        scored(answer)
        return answer
    stopped = lake.read(folder, STOPPED) is not None
    with TemporaryDirectory() as at:
        at = Path(at)
        shards = _follow(lake, plan, settings, at, stopped, say)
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
        _write(at / "pages" / SETTINGS, settings)
        _write(at / "pages" / ANSWER, answer)
        lake.show(folder, at / "pages")
    return answer


def _follow(lake, plan, settings, at, stopped, say):
    """For each shard its last attempt, the folder that this left, and else why not."""
    import dreamlake.lakeshore as dls

    # A policy cannot bring these about: its code has not run, or the machine is gone.
    again = (
        dls.InputError,
        dls.OutputsIncomplete,
        dls.PlatformError,
        dls.SetupFailed,
        dls.WorkerLost,
    )
    numbers, done, over = range(len(plan["shards"])), SimpleQueue(), threading.Event()

    def follow(shard):
        why = None
        for attempt in range(1, plan["attempts"] + 1):
            if stopped or over.is_set():
                run = lake.started(plan, settings, shard, attempt)
                if run is None:
                    return (attempt - 1, None, why or "it was cancelled")
            else:
                run = lake.submit(plan, settings, shard, attempt)
            try:
                to = at / f"shard-{shard}-{attempt}"
                return attempt, lake.wait(run, settings, to), None
            except dls.RunCancelled:
                over.set()  # nothing else starts any more
                return attempt, None, "it was cancelled"
            except dls.RemoteError as error:
                why = str(error)
                if not isinstance(error, again):
                    break
            except dls.OutputsIncomplete as error:
                why = str(error)
        return attempt, None, why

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


def submit(lake: DreamLake, plan, settings) -> None:
    """Start the first attempt of every shard, without waiting for any."""
    for shard in range(len(plan["shards"])):
        lake.submit(plan, settings, shard, 1)


def cancel(lake: DreamLake, plan, settings, folder) -> int:
    """Stop every shard that has not ended, and start none any more. Returns how many."""
    with TemporaryDirectory() as out:
        _write(Path(out) / Path(STOPPED).name, {"cancelled": True})
        lake.show(f"{folder}/{LEDGER}", Path(out))
    stopped = 0
    for shard in range(len(plan["shards"])):
        for attempt in range(plan["attempts"], 0, -1):
            if run := lake.started(plan, settings, shard, attempt):
                stopped += bool(lake.cancel(run, settings))
                break
    return stopped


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


def _check_policy(policy):
    if policy.suffix != ".py" or not policy.is_file():
        raise ValueError(f"The policy is a .py file, oracle or nop, not {policy}")
    try:
        ast.parse(policy.read_bytes(), str(policy))
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"{policy} is not Python: {error}") from error


def _differ(plan, made):
    """What a person chose differently. The seeds only count if they were given."""
    keys = ("task", "bundle", "policy", "inputs")
    found = [key for key in keys if plan[key] != made[key]]
    seeds, other = (sum(each["shards"], []) for each in (plan, made))
    drawn = plan["starts"] == made["starts"] == "drawn"
    if (len(seeds) if drawn else seeds) != (len(other) if drawn else other):
        found.append("starts")
    return found


def _pack(folder, to):
    """The same bytes for the same files, whenever this runs."""
    with (
        open(to, "wb") as file,
        gzip.GzipFile("", "wb", 6, file, mtime=0) as packed,
        tarfile.open(fileobj=packed, mode="w") as archive,
    ):
        for path in sorted(folder.rglob("*")):
            about = archive.gettarinfo(path, path.relative_to(folder).as_posix())
            about.mtime = about.uid = about.gid = 0
            about.uname = about.gname = ""
            if about.isreg():
                with open(path, "rb") as data:
                    archive.addfile(about, data)
            else:
                archive.addfile(about)


def _write(path, data):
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
        plan, settings, folder = start(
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
    elif folder := NAME.fullmatch(args.name) and lake.find(args.name):
        plan, settings = lake.read(folder, PLAN), lake.read(folder, SETTINGS)
    else:
        raise ValueError(f"{lake.owner} has no evaluation {args.name}")
    name, page = plan["name"], f"Page        {lake.page(folder)}"
    if args.command == "cancel":
        print(f"{name}: {cancel(lake, plan, settings, folder)} runs stopped")
        return 0
    starts, where = sum(map(len, plan["shards"])), settings["config"]["compute"]
    _tell(f"{name}: {starts} starts in {len(plan['shards'])} runs on {where}")
    # The platform would send the project of the folder where somebody works along.
    with TemporaryDirectory() as empty, contextlib.chdir(empty):
        if args.command == "run" and args.detach:
            submit(lake, plan, settings)
            print(f"{page}\n`dl bundle result {name}` waits for the score")
            return 0
        try:
            answer = finish(
                lake,
                plan,
                settings,
                folder,
                _progress,
                lambda answer: args.json or print(report(plan, answer), flush=True),
            )
        except KeyboardInterrupt:
            _tell(
                f"\n{name} goes on without this computer. `dl bundle result {name}` "
                f"waits for it, and `dl bundle cancel {name}` stops it"
            )
            return 130
    print(json.dumps(answer | {"page": lake.page(folder)}) if args.json else page)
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
