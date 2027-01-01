"""Files that a policy must not be able to open or replace: how it is judged, and runs."""

import os
import shlex
import sys
from itertools import chain
from pathlib import Path

from .agents import is_agent
from .handout import linked_files
from .policy_process import PolicyProcess, _is_root

RUN = "ledger"
RULE, EARLIER, OUT = (
    "which tells how it is judged",
    "which belongs to an earlier run",
    "where this run is stored",
)


def refuse_open_files(env, policy, out=None):
    """Raise ``ValueError`` if the policy could know or change what it is judged by.

    That is every file of the task but ``instruction.md`` and what this links, the code
    that scores it, and the runs beside ``out``, the folder of this run. Only a scorer
    that is root on Linux can keep a policy from a file. Without root there is nothing to
    check, and ``PolicyProcess`` warns.
    """
    if not _is_root() or not isinstance(policy, PolicyProcess):
        return
    if is_agent(policy.file):
        return  # one of ours
    found = {}
    for path, why, folder in _secrets(env, policy, out):
        # A link may lead out of a closed folder to a file that is open where it is.
        real = Path(os.path.realpath(path))
        found.setdefault(path, (why, folder))
        found.setdefault(real, (why, folder if real.is_relative_to(folder) else None))
    if not (reached := policy.can_reach(found)):
        return
    how, path, place = reached[0]
    why, folder = found[path]
    if how == "read" and folder is None:
        raise ValueError(
            f"The policy could read {path}, {why}. A link leads there. Put a copy in "
            "place of the link, or let only root open it"
        )
    same = [(at, found[file][1]) for kind, file, at in reached if kind == how]
    places, folders = (
        " ".join(shlex.quote(str(path)) for path in dict.fromkeys(filter(None, paths)))
        for paths in zip(*same, strict=True)
    )
    raise ValueError(
        {
            "read": f"The policy could read {path}, {why}. Give it to root only, then "
            f"score the policy: chmod -R go= {folders}",
            "owns": f"The policy runs as user {policy.user}, who owns {place}, {why}. "
            "Give it to root, or choose another place",
            "replace": f"The policy could replace {path}, {why}, because everybody may "
            f"write to {place}. Change that first, or choose another place: "
            f"chmod go-w {places}",
        }[how]
    )


def _secrets(env, policy, out):
    """Each path with what it is, and the folder to close for it."""
    host = getattr(env, "unwrapped", env)
    provider = getattr(host, "task_provider", None)
    for part in (provider, getattr(host, "scoring", None)):
        if folder := getattr(part, "folder", None):
            folder = Path(folder).absolute()
            bundle = _bundle(folder)
            for file in _files(folder):
                yield file, RULE, bundle
            yield from _history(folder)
    if code := getattr(provider, "verifier", None):
        code = Path(code).absolute()
        yield code, RULE, code
        yield from _history(code.parent)
    if out is None:
        return
    out = Path(os.path.realpath(out))
    if not (out / RUN).exists():  # else this run does not start anyway
        yield out / RUN, OUT, out
    if out.parent.is_dir():
        for folder in sorted(out.parent.iterdir()):
            if folder == out or folder.is_symlink():
                continue
            # What a policy left there is not one of our runs.
            if folder.is_dir() and folder.stat().st_uid != policy.user:
                for file in _written(folder):
                    yield file, EARLIER, folder


def _written(folder):
    """The files of a run, but no link: a run does not make any."""
    ledger = folder / RUN
    if ledger.is_dir() and not ledger.is_symlink():
        kept = ("ledger/shard-*/*", "metric-*", "playback", "starts/*/*")
        for at in (ledger, *chain.from_iterable(map(folder.glob, kept))):
            if at.is_dir() and not at.is_symlink():
                yield from (file for file in at.iterdir() if not file.is_symlink())
        for report in (folder / "aggregate.json", folder / "cicd.json"):
            if report.is_file() and not report.is_symlink():
                yield report


def _bundle(folder):
    """The bundle that a folder is in. The folder, if that holds the policy's Python."""
    for parent in (folder, *folder.parents):
        if any((parent / name).is_file() for name in ("bundles.json", "bundle.json")):
            return folder if Path(sys.prefix).is_relative_to(parent) else parent
    return folder


def _history(folder):
    """The Git repository that a folder is in: it holds the files too."""
    for parent in (folder, *folder.parents):
        git = parent / ".git"
        if git.is_file():  # a worktree or a submodule names the real place
            git = (
                parent / git.read_text(errors="replace").removeprefix("gitdir:").strip()
            )
            if (common := git / "commondir").is_file():
                git = git / common.read_text().strip()
            git = Path(os.path.normpath(git))
        if git.is_dir():
            yield git / "HEAD", RULE, git
            yield git / "objects", RULE, git
            return


def _files(folder):
    """Every file in a folder, but not what a task shows to everybody."""
    shown = set()
    if (folder / "instruction.md").is_file():
        shown.add(folder / "instruction.md")
        try:
            shown |= {folder / file for file in linked_files(folder, needed=False)}
        except ValueError:
            pass  # it links something odd, so only the text itself is open for sure
    shown, seen = {os.path.realpath(file) for file in shown}, set()
    for at, folders, names in os.walk(folder, followlinks=True, onerror=_fail):
        if (real := os.path.realpath(at)) in seen:
            folders.clear()  # a link back to where we were
            continue
        seen.add(real)
        for name in names:
            if os.path.realpath(file := Path(at, name)) not in shown:
                yield file


def _fail(error):
    raise error
