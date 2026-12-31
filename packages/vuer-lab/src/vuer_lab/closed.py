"""Files that a policy must not be able to open or replace: how it is judged, and runs."""

import os
import shlex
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
    for path, why, folder in _secrets(env, out):
        # A link may lead out of a closed folder to a file that is open where it is.
        real = Path(os.path.realpath(path))
        found.setdefault(path, (why, folder))
        found.setdefault(real, (why, folder if real.is_relative_to(folder) else real))
    if not (reached := policy.can_reach(found)):
        return
    how, path, _ = reached[0]
    why = found[path][0]
    same = [(place, found[file][1]) for kind, file, place in reached if kind == how]
    places, folders = (
        " ".join(shlex.quote(str(path)) for path in dict.fromkeys(paths))
        for paths in zip(*same, strict=True)
    )
    raise ValueError(
        {
            "read": f"The policy could read {path}, {why}. Give it to root only, then "
            f"score the policy: chmod -R go= {folders}",
            "owns": f"The policy runs as user {policy.user}, who owns {places}, {why}. "
            "Give it to root, or choose another place",
            "replace": f"The policy could replace {path}, {why}, because everybody may "
            f"write to a folder that it is in. Change that first: chmod go-w {places}",
        }[how]
    )


def _secrets(env, out):
    """Each path with what it is, and the folder to close for it."""
    host = getattr(env, "unwrapped", env)
    provider = getattr(host, "task_provider", None)
    for part in (provider, getattr(host, "scoring", None)):
        if folder := getattr(part, "folder", None):
            folder = Path(folder).absolute()
            root, git = _checkout(folder)
            for file in _files(folder):
                yield file, RULE, root
            if git:  # the files are in there too
                yield git / "HEAD", RULE, root
                yield git / "objects", RULE, root
    if code := getattr(provider, "verifier", None):
        yield Path(code).absolute(), RULE, Path(code).absolute()
    if out is None:
        return
    out = Path(os.path.realpath(out))
    yield out / RUN, OUT, out
    if out.parent.is_dir():
        for folder in sorted(out.parent.iterdir()):
            if folder != out and (folder / RUN).is_dir():
                for file in _files(folder):
                    yield file, EARLIER, folder


def _checkout(folder):
    """The bundle or the repository that a folder is in, and the repository's ``.git``."""
    root, git = folder, None
    for parent in (folder, *folder.parents):
        if any((parent / name).is_file() for name in ("bundles.json", "bundle.json")):
            root = parent
        if (parent / ".git").is_dir():
            return parent, parent / ".git"
    return root, git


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
