"""Files that a policy must not be able to open: how it is judged, and earlier runs."""

import os
from pathlib import Path

from .agents import is_agent
from .handout import linked_files
from .policy_process import PolicyProcess, _is_root

RUN = "ledger"


def refuse_open_files(env, policy, out=None):
    """Raise ``ValueError`` if the policy could read how it is judged, or an earlier run.

    ``out`` is the folder of this run, and earlier runs are the ones beside it. Only a
    scorer that is root on Linux can keep a policy from a file. Without root there is
    nothing to check, and ``PolicyProcess`` warns.
    """
    if not isinstance(policy, PolicyProcess) or is_agent(policy.file):
        return
    if out is not None and _is_root():
        for folder in (Path(out).absolute(), *Path(out).absolute().parents):
            if folder.exists() and folder.stat().st_uid == policy.user:
                raise ValueError(
                    f"The policy runs as user {policy.user}, who owns {folder}. Store the "
                    "run somewhere else"
                )
    places = [
        *((folder, "tells how it is judged") for folder in _judging(env)),
        *((folder, "belongs to an earlier run") for folder in _earlier_runs(out)),
    ]
    found = {file: place for place in places for file in _files(place[0])}
    if (file := policy.can_open(found)) is not None:
        folder, why = found[file]
        raise ValueError(
            f"The policy could read {file}, which {why}. Give this folder to root only, "
            f"then score it: chmod -R go= {folder}"
        )


def _judging(env):
    """The folder of the task, and the one with the code that scores it."""
    host = getattr(env, "unwrapped", env)
    for part in ("task_provider", "scoring"):
        if folder := getattr(getattr(host, part, None), "folder", None):
            yield Path(folder)


def _earlier_runs(out):
    out = None if out is None else Path(out).absolute()
    if out is None or not out.parent.is_dir():
        return
    for folder in sorted(out.parent.iterdir()):
        if folder != out and (folder / RUN).is_dir():
            yield folder


def _files(folder):
    """Every file in a folder, but not what a task shows to everybody."""
    shown = set()
    if (folder / "instruction.md").is_file():
        shown = {Path("instruction.md"), *linked_files(folder, needed=False)}
    seen = set()
    for at, folders, names in os.walk(folder, followlinks=True):
        if (real := os.path.realpath(at)) in seen:
            folders.clear()  # a link back to where we were
            continue
        seen.add(real)
        for name in names:
            if (file := Path(at, name)).relative_to(folder) not in shown:
                yield file
