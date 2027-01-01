"""The pages of a merged evaluation, for the folder of a DreamLake Source.

``README.md`` has the score and why starts failed. ``.dreamrc`` draws one square for each
start. ``starts/`` has every start with its curves and, for MuJoCo, its playback.
"""

import csv
import io
import json
import math
import re
import shutil
import stat
from collections import Counter
from pathlib import Path

import numpy as np

from .agents import is_agent
from .mujoco_scene import called
from .playback import FOLDER, MODEL, tell
from .runs import episodes

_FILE = re.compile(r"(scene|mesh|texture)-[0-9a-f]{16}\.(xml|msh|png)")
WIDE = 10  # starts in one row of the grid
LISTED = 50  # failed starts that the page names
STATUS = {"passed": "passed", "failed": "failed", "not_evaluated": "skipped"}
# What a playback may lack, as ``mujoco_scene.not_shown`` and ``Track`` call it.
HIDDEN = {
    "soft": "cloth and other soft bodies",
    "tendons": "tendons",
    "changes": "changes during an episode that no joint makes, such as of a colour",
}
# Every evaluation of a Source, one below the other. It belongs in the root of the Source.
OVERVIEW = """version: 1
name: Evaluations
dataset:
  format: folder
  episodes: "*/*/"
views:
  - view: metaPanel
  - view: activityHeatmap
    title: Starts
    records: [cicd]
    row: { field: attributes.row, label: Start }
    column: { field: attributes.column, label: last digit }
    status: status
"""


def interval(passed: int, fair: int) -> tuple[float, float]:
    """Where the real pass rate is with 95% confidence (Wilson)."""
    z, rate = 1.96, passed / fair
    wide = 1 + z * z / fair
    middle = (rate + z * z / 2 / fair) / wide
    half = z * math.sqrt(rate * (1 - rate) / fair + z * z / 4 / fair / fair) / wide
    return max(middle - half, 0.0), min(middle + half, 1.0)


def write_pages(plan, out, answer, runs, policy=None) -> None:
    """Write the pages into the merged folder ``out``.

    ``answer`` is what ``merge_shards`` returns and ``runs`` are the folders of the
    shards that count.
    """
    out = Path(out)
    seeds = [seed for shard in plan["shards"] for seed in shard]
    number = {seed: n for n, seed in enumerate(seeds, 1)}
    results = {result["seed"]: result for result in answer["results"]}
    folders, played = _starts(out, number, results, runs)
    title = _title(answer, len(seeds))
    _grid(out, title, number, results, folders)
    if policy is not None and not is_agent(policy):
        (out / "policy").mkdir()
        shutil.copyfile(policy, out / "policy" / Path(policy).name)
    text = _readme(out, plan, title, answer, number, folders, played)
    (out / "README.md").write_text(text, encoding="utf-8")


def _title(answer, planned):
    verdicts = Counter(result["verdict"] for result in answer["results"])
    fair = verdicts["passed"] + verdicts["failed"]
    if not answer["complete"]:
        return (
            f"Not finished: {len(answer['results'])} of {planned} starts have a result"
        )
    if not fair:
        return "No start was a fair one"
    kind = "fair starts" if fair < planned else "starts"
    return f"{verdicts['passed']} of {fair} {kind} passed"


def _starts(out, number, results, runs):
    """One folder for each start that has numbers. Returns their names, and the playbacks."""
    runs = list(runs)
    files = {at.stem: at for run in runs for at in (run / FOLDER).glob("seed-*.json")}
    scenes = _scenes(run / FOLDER for run in runs)
    digits = max(3, len(str(len(number))))
    folders, played, curves = {}, [], set()
    for trial, ledger in episodes(out):
        seed = trial["parameters"]["seed"]
        if ledger is None or seed not in results:
            continue
        result, n = results[seed], number[seed]
        folders[seed] = f"{result['verdict']}/start-{n:0{digits}}"
        at = out / "starts" / folders[seed]
        at.mkdir(parents=True)
        times = np.arange(ledger.steps)[:, None] * ledger.step_s
        told = {"schema": 1, "start": n, "seed": seed}
        told |= {key: result[key] for key in ("verdict", "reason")}
        told |= {"frames": ledger.steps, "duration": round(float(times[-1, 0]), 6)}
        columns, track = [], np.empty((ledger.steps, 0))
        if file := files.get(f"seed-{seed}"):
            try:
                about, columns, track = _playback(
                    out / "starts", file, scenes, ledger.steps
                )
                told |= about.pop("view")
                played.append(about)
            except Exception as error:
                tell(f"No playback of start {n}, from {file.parent}: {error!r}")
        # A metric may have any name, and the view takes the time from the column t.
        names = {}
        for name in ledger.columns:
            names[name] = name
            while names[name] in ("t", *columns, *list(names.values())[:-1]):
                names[name] += "_"
        curves |= set(names.values())
        parts = [times, track, *(ledger[name][:, None] for name in names)]
        with (at / "steps.csv").open("w", encoding="utf-8", newline="") as file:
            header = ["t", *columns, *names.values()]
            csv.writer(file, lineterminator="\n").writerow(header)
            np.savetxt(file, np.hstack(parts), fmt="%.7g", delimiter=",")
        _write(at / "episode.json", told)
    if folders:
        _write(out / "starts/.dreamrc", _start_view(sorted(curves), played))
    return folders, played


def _scenes(folders):
    """The files of all scenes. One shard may lack those that another one has."""
    return {at.name: at for folder in folders for at in (folder / MODEL).glob("*")}


def _playback(out, file, scenes, steps):
    """What was written down about a start: for its page, its columns, and the rows."""
    about = json.loads(_bytes(file))
    channels, files = about["channels"], about["files"]
    columns = [c for made in channels for c in made.get("cols") or [made["col"]]]
    rows = np.load(io.BytesIO(_bytes(file.with_suffix(".npy"))))
    if rows.dtype != np.float32 or rows.shape != (steps, len(columns)):
        raise ValueError("it does not fit to the numbers of the start")
    if not files or not all(map(_FILE.fullmatch, files)) or files[0][:5] != "scene":
        raise ValueError("it names files that are not of a scene")
    if not set(about["hidden"]) <= HIDDEN.keys():
        raise ValueError("it lacks something unknown")
    for name in files:
        if (out / MODEL / name).exists():
            continue
        if name not in scenes:
            raise ValueError(f"{name} is missing")
        data = _bytes(scenes[name])
        if name != called(name.partition("-")[0], data, name.rpartition(".")[2]):
            raise ValueError(f"{name} is not complete")
        (out / MODEL).mkdir(parents=True, exist_ok=True)
        (out / MODEL / name).write_bytes(data)
    view = {"sim": "mujoco", "channels": channels}
    view["model"] = {"path": f"{MODEL}/{files[0]}", "files": files}
    view |= {"camera": about["camera"]} if about["camera"] else {}
    told = {"view": view, "away": int(about["away"]), "hidden": list(about["hidden"])}
    return told, columns, rows


def _bytes(file):
    if not stat.S_ISREG(file.lstat().st_mode):
        raise ValueError(f"{file.name} is a link, or no file")
    return file.read_bytes()


def _start_view(curves, played):
    views = [{"view": "metaPanel"}]
    if played:
        views.append(
            {"view": "mujoco", "qpos": ["steps"], "meta": ["episode"], "height": 420}
        )
    views.append({"view": "timeline"})
    for name in curves:
        series = [{"field": ["steps", name]}]
        views.append(
            {"view": "lineChart", "title": name, "series": series, "height": 130}
        )
    files = {"format": "folder", "episodes": "*/*/"}
    return {"version": 1, "name": "Starts", "dataset": files, "views": views}


def _grid(out, title, number, results, folders):
    """One square for each start, ten in a row, instead of one row for each shard."""
    report = json.loads((out / "cicd.json").read_text(encoding="utf-8"))
    report["name"] = title
    for record in report["records"]:
        seed = json.loads(record["id"])[1].removeprefix("seed-")
        n = number[int(seed)]
        first = (n - 1) // WIDE * WIDE + 1
        result = results.get(int(seed))
        record["name"] = f"Start {n}"
        record["status"] = STATUS[result["verdict"]] if result else "not_run"
        known = record["attributes"]
        record["attributes"] = {
            "reason": (result and result["reason"]) or "",
            "seed": int(seed),
            "row": f"{first}-{first + WIDE - 1}",
            "column": str((n - 1) % WIDE + 1),
            "jobId": known["jobId"],
            "attemptId": known.get("attemptId"),
        }
        if int(seed) in folders:
            record["attributes"]["folder"] = f"starts/{folders[int(seed)]}"
    _write(out / "cicd.json", report)
    grid = {
        "view": "activityHeatmap",
        "title": title,
        "records": ["records"],
        "row": {"field": "attributes.row", "label": "Start"},
        "column": {"field": "attributes.column", "label": "last digit"},
        "status": "status",
        "cellSize": 28,
    }
    _write(
        out / ".dreamrc",
        {
            "version": 1,
            "dataset": {"format": "cicd", "file": "cicd.json"},
            "browser": {"readmePlacement": "start", "readmeWidth": 460},
            "views": [grid],
        },
    )


def _readme(out, plan, title, answer, number, folders, played):
    passed, failed, unfair = (
        [r for r in answer["results"] if r["verdict"] == verdict]
        for verdict in ("passed", "failed", "not_evaluated")
    )
    fair = len(passed) + len(failed)
    text = [f"# {title}", ""]
    if answer["rate"] is not None:
        text += [f"**{percent(answer['rate'])}** ({between(len(passed), fair)})", ""]
    policy = plan["policy"]
    name = policy.get("file") or policy["agent"]
    digest = f", `{policy['digest'][7:19]}`" if "digest" in policy else ""
    how = {"drawn": ", drawn at random", "practice": ", the ones for practice"}
    rows = [
        ("Task", _code(plan["bundle"]["ref"] or plan["task"])),
        ("Policy", _code(name) + digest),
        ("Starts", f"{len(number)}{how.get(plan['starts'], '')}"),
    ]
    if unfair:
        rows.append(("Not fair, so they do not count", str(len(unfair))))
    if answer["missing"]:
        rows.append(("Without a result", str(len(answer["missing"]))))
    text += [*_table(("", ""), rows), ""]
    if folders:
        text += ["Click a square to see the numbers of that start.", ""]
    if failed:
        # What follows the colon may be different for every start.
        kinds = Counter((r["reason"] or "none").partition(": ")[0] for r in failed)
        text += ["## Why starts failed", ""]
        rows = [(_code(kind), str(count)) for kind, count in kinds.most_common()]
        text += [*_table(("Reason", "Starts"), rows), "", "## Failed starts", ""]
        if (out / "starts/failed").is_dir():
            text += [
                "[Watch them](starts/failed/): open the folder, then **Visualize**.",
                "",
            ]
        names = sorted({name for r in failed for name in r["results"]})
        rows = []
        for r in sorted(failed, key=lambda r: number[r["seed"]])[:LISTED]:
            n, at = str(number[r["seed"]]), folders.get(r["seed"])
            values = [_number(r["results"].get(name)) for name in names]
            why = _code(r["reason"] or "none")
            rows.append((f"[{n}](starts/{at}/)" if at else n, *values, why))
        text += _table(("Start", *map(_code, names), "Reason"), rows)
        if len(failed) > LISTED:
            text += ["", f"There are {len(failed) - LISTED} more in the grid."]
        text.append("")
    files = {
        "starts": _shown(folders, played),
        "policy": "The policy that was scored",
        "ledger": "Every number of every step. A new rule can judge them again",
    }
    rows = [(f"[{k}]({k}/)", v) for k, v in files.items() if (out / k).is_dir()]
    text += ["## Files", "", *_table(("", ""), rows), ""]
    return "\n".join(text)


def _shown(folders, played):
    """What is in ``starts/``, and what is not in the playback."""
    text = "Every start with its curves"
    if not played:
        return text + ", without a playback"
    text += ", to play back"
    if without := len(folders) - len(played):
        text += f" ({without} of them without a playback)"
    hidden = {key for about in played for key in about["hidden"]}
    lacks = (
        [f"{n} things without room"] if (n := max(p["away"] for p in played)) else []
    )
    lacks += [what for key, what in HIDDEN.items() if key in hidden]
    return text + (f". Not shown: {', '.join(lacks)}" if lacks else "")


def between(passed: int, fair: int) -> str:
    """How sure a pass rate is, as text."""
    low, high = interval(passed, fair)
    return f"95% interval {percent(low)} to {percent(high)}"


def percent(rate: float) -> str:
    """As a whole number, but 100% and 0% only if there is no exception."""
    text = f"{rate:.0%}"
    if 0 < rate < 1 and text in ("0%", "100%"):
        return "under 1%" if rate < 0.5 else "over 99%"
    return text


def _table(head, rows):
    lines = [head, ["---"] * len(head), *rows]
    return [f"| {' | '.join(line)} |" for line in lines]


def _number(value):
    return "" if value is None else f"{value:.3g}"


def _code(text):
    """As it is, in one cell of a table. A policy may have written it."""
    text = " ".join(str(text).split())[:200]
    return f"`{text.replace('`', chr(39)).replace('|', '¦')}`"


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
