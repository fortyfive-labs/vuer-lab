"""The pages of a merged evaluation, for the folder of a DreamLake Source.

``README.md`` has the score and why starts failed. ``.dreamrc`` draws one square for each
start. ``starts/`` has every start with its curves and, for MuJoCo, its playback.
"""

import csv
import json
import math
import shutil
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

from .agents import is_agent
from .playback import ABOUT, FOLDER, MODEL
from .runs import episodes
from .tested import digest

WIDE = 10  # starts in one row of the grid
LISTED = 50  # failed starts that the page names
STATUS = {"passed": "passed", "failed": "failed", "not_evaluated": "skipped"}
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
    folders, about = _starts(out, number, results, runs)
    title = _title(answer, len(seeds))
    _grid(out, title, number, results, folders)
    if policy is not None and not is_agent(policy):
        (out / "policy").mkdir()
        shutil.copyfile(policy, out / "policy" / Path(policy).name)
    text = _readme(out, plan, title, answer, number, folders, about)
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
    """One folder for each start that has numbers. Returns their names, and a scene."""
    played = _playbacks(out / "starts", runs)
    digits = max(3, len(str(len(number))))
    folders, curves, about = {}, set(), None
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
        if (kept := played.get(f"seed-{seed}")) and len(kept[1]) == ledger.steps:
            about, track, model = kept
            channels = about["channels"]
            told |= {"sim": "mujoco", "model": model, "channels": channels}
            told |= {"camera": about["camera"]} if about["camera"] else {}
            columns = [
                c for made in channels for c in made.get("cols", [made.get("col")])
            ]
        # A metric may have any name, and the view takes the time from the column t.
        names = {name: f"{name}_" if name == "t" else name for name in ledger.columns}
        curves |= set(names.values())
        parts = [times, track, *(ledger[name][:, None] for name in names)]
        with (at / "steps.csv").open("w", encoding="utf-8", newline="") as file:
            header = ["t", *columns, *names.values()]
            csv.writer(file, lineterminator="\n").writerow(header)
            np.savetxt(file, np.hstack(parts), fmt="%.7g", delimiter=",")
        _write(at / "episode.json", told)
    if folders:
        _write(out / "starts/.dreamrc", _start_view(sorted(curves), about))
    return folders, about


def _playbacks(out, runs):
    """Copy the scenes of the shards, each one once, and find the playback of each start."""
    found, made = {}, {}
    for folder in (run / FOLDER for run in runs):
        try:
            found |= _playback(out, folder, made)
        except (OSError, ValueError, KeyError) as error:  # the score is not touched
            warnings.warn(f"No playback from {folder}: {error!r}", stacklevel=4)
    return found


def _playback(out, folder, made):
    if not (folder / ABOUT).is_file():
        return {}
    if any(file.is_symlink() for file in (folder, *folder.rglob("*"))):
        raise ValueError("there is a link in it")
    about = json.loads((folder / ABOUT).read_text(encoding="utf-8"))
    files = sorted(f for f in (folder / MODEL).iterdir() if f.suffix != ".xml")
    same = tuple((file.name, digest(file)) for file in files)
    if same not in made:
        at = out / (f"{MODEL}-{len(made) + 1}" if made else MODEL)
        at.mkdir(parents=True)
        for file in files:
            shutil.copyfile(file, at / file.name)
        made[same] = at, {}
    (at, scenes), found = made[same], {}
    for start, scene in about["starts"].items():
        text = (folder / MODEL / scene).read_text(encoding="utf-8")
        if text not in scenes:
            scenes[text] = f"scene-{len(scenes) + 1}.xml"
            (at / scenes[text]).write_text(text, encoding="utf-8")
        names = [scenes[text], *(file.name for file in files)]
        model = {"path": f"{at.name}/{scenes[text]}", "files": names}
        track = np.load(folder / f"{start}.npy", mmap_mode="r")
        found[start] = about, track, model
    return found


def _start_view(curves, about):
    views = [{"view": "metaPanel"}]
    if about:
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


def _readme(out, plan, title, answer, number, folders, about):
    passed, failed, unfair = (
        [r for r in answer["results"] if r["verdict"] == verdict]
        for verdict in ("passed", "failed", "not_evaluated")
    )
    fair = len(passed) + len(failed)
    text = [f"# {title}", ""]
    if answer["rate"] is not None:
        low, high = interval(len(passed), fair)
        text += [f"**{answer['rate']:.0%}** (95% interval {low:.0%} to {high:.0%})", ""]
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
        "starts": "Every start with its curves" + _shown(about),
        "policy": "The policy that was scored",
        "ledger": "Every number of every step. A new rule can judge them again",
    }
    rows = [(f"[{k}]({k}/)", v) for k, v in files.items() if (out / k).is_dir()]
    text += ["## Files", "", *_table(("", ""), rows), ""]
    return "\n".join(text)


def _shown(about):
    if about is None:
        return ""
    away = len(about["left_out"])
    hidden = [f"{away} things that are far from the robot"] if away else []
    hidden += ["cloth and other soft bodies"] if about["soft"] else []
    return ", to play back" + (f", without {' and '.join(hidden)}" if hidden else "")


def _table(head, rows):
    lines = [head, ["---"] * len(head), *rows]
    return [f"| {' | '.join(line)} |" for line in lines]


def _number(value):
    return "" if value is None else f"{value:.3g}"


def _code(text):
    """As it is, in one cell of a table. A policy may have written it."""
    text = str(text).replace("`", "'").replace("|", "\\|")
    return f"`{text[:200]}`"


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
