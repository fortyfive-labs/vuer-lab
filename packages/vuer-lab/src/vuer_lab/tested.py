"""What exactly was tested: the files that a score depends on, and the bundle they came from."""

import hashlib
import json
import os
from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .bundles import Checkout, _read_bundle, task_name
from .tasks.providers import TaskProvider

PACKAGES = ("vuer-lab", "vuer-env", "mujoco")
SKIPPED = {"__pycache__", ".git", ".dreamlake", "node_modules", "MUJOCO_LOG.TXT"}
OF_A_RUN = {"ledger", "aggregate.json", "cicd.json", ".dreamrc", "reward.txt"}
NAMED = 20  # files that the record names
NOT_READ = "not read"


def describe_files(host, policy, max_steps: int) -> dict:
    """What the ledger keeps with every trial about the files behind its score.

    Each ``..._files`` is one digest over names and contents. ``files`` is the one of
    everything that the entries of the task and its env use, as the manifest says, with
    these entries, the ``env.py`` that ran and all other bundles. ``task_files`` and
    ``scoring_files`` are the folder of the task and the code that scores it, and
    ``..._from`` is their place in the bundle, or ``elsewhere``, or ``given`` for code that
    was passed as an object. ``bundle`` is the published version that was pulled.
    ``bundle_changed`` names the files that are not as published, or is ``None`` when that
    could not be checked, and ``bundle_unchecked`` the other bundles that this version does
    not list.
    """
    about = {"packages": installed(), "max_steps": int(max_steps)}
    known = {}  # each file is read once
    if inputs := getattr(policy, "inputs", None):
        about["inputs"] = {
            key: digest(value, known) if isinstance(value, Path) else "given"
            for key, value in inputs.items()
        }
    opened = getattr(host, "_checkout", None)
    opened = opened if isinstance(opened, Checkout) else None
    provider = getattr(host, "task_provider", None)
    places = {}
    if isinstance(provider, TaskProvider):
        places = {"task": provider.folder, "scoring": _scoring(host)}
    for name, place in places.items():
        if place is None:
            about[f"{name}_from"] = "given"
            continue
        place = Path(place).resolve()
        inside = opened is not None and place.is_relative_to(opened.root)
        about[f"{name}_from"] = _name(place, opened.root) if inside else "elsewhere"
        about[f"{name}_files"] = digest(place, known)
    if opened is not None:
        about |= _describe_bundle(host, opened, known)
    return about


def _scoring(host):
    """The folder or the file with the code that judges, if it is from one."""
    if scoring := getattr(host, "scoring", None):
        return scoring.folder
    return getattr(getattr(host, "_verifier", None), "_file", None)


def digest(path, known: dict | None = None) -> str:
    """One digest over a file, or over the names and the contents of a folder's files."""
    path, known = Path(path), {} if known is None else known
    if os.path.isfile(path):
        return _sha256(path, known)
    return _whole(path, _walk(path), known)


def installed(names: Iterable[str] = PACKAGES) -> dict[str, str]:
    """The versions of these packages, by default of the ones that a score depends on."""
    found = {}
    for name in names:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            pass
    return found


def describe_checkout(root) -> dict:
    """The published version in a folder, if it was pulled, and a digest over all its files."""
    root, index, _ = _read_bundle(root)
    own, known = root / ".dreamlake", {}
    places = (root, own / "bundle-index.json", *(own / "refs").glob("*/*"))
    files = _whole(root, {file for at in places for file in _walk(at)}, known)
    for file, found in known.items():
        # A folder that is linked twice counts with its name. All others must be read.
        if found == NOT_READ and not (os.path.isdir(file) and os.access(file, os.R_OK)):
            raise ValueError(f"{file} cannot be read, so nobody knows what it is")
    return {
        "ref": index.get("ref"),
        "hash": index.get("effectiveHash") or index.get("rootHash"),
        "files": files,
    }


def _describe_bundle(host, opened, known):
    root, index, entries = _read_bundle(opened.root)
    task = opened.task or task_name(root, host.task_id)
    found = _needed(entries, (opened.env, task))
    files = {file for entry in found.values() for file in _uses(root, entry)}
    others = sorted((root / ".dreamlake/refs").glob("*/*"))
    about = {
        "files": _whole(
            root,
            files.union(*map(_walk, others)),
            known,
            json.dumps(found, sort_keys=True),
            _name(opened.loaded, root),
        )
    }
    # An index of another entry says nothing about the files of this one.
    if index.get("parts") and index.get("entry") in (None, task, opened.env):
        listed = {root / part.get("dir", "") for part in index["parts"]}
        for other in listed.intersection(others):
            files |= set(_walk(other))
        about |= {
            "bundle": index.get("ref"),
            "bundle_hash": index.get("effectiveHash") or index.get("rootHash"),
            "bundle_changed": _changed(root, index, files),
            "bundle_unchecked": [
                "/".join(_name(other, root).split("/")[2:])
                for other in others
                if other not in listed
            ],
        }
    return about


def _needed(entries, names) -> dict:
    """These entries, and all of the same bundle that they name anywhere as ``#entry``."""
    found, todo = {}, list(names)
    while todo:
        if (name := todo.pop()) in entries and name not in found:
            found[name] = entries[name]
            todo += [word[1:] for word in _words(entries[name]) if word[:1] == "#"]
    return found


def _words(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.items():
            yield from _words(list(item))
    elif isinstance(value, list):
        for item in value:
            yield from _words(item)


def _uses(root, entry):
    """The files of an entry: folders, name prefixes such as ``a/b*``, or ``/`` for all."""
    uses = entry.get("uses")
    for use in [*(["/"] if uses is None else uses), entry.get("path") or ""]:
        place, star, _ = use.lstrip("/").partition("*")
        if not use or ".." in Path(place).parts:
            continue
        if not star:
            yield from _walk(root / place)
            continue
        folder, start = os.path.split(place)
        folder = root / folder
        for name in os.listdir(folder) if os.path.isdir(folder) else ():
            if name.startswith(start) and not _skipped(folder / name):
                yield from _walk(folder / name)


def _skipped(path):
    """What nobody wrote as a part of the bundle: caches, tools and the runs themselves."""
    return (
        path.name in SKIPPED
        or path.suffix == ".pyc"
        or os.path.isfile(path / "pyvenv.cfg")
        or _is_run(path)
    )


def _is_run(path):
    """Whether this folder has a run and nothing else. Other files beside it would count."""
    return any(
        os.path.isfile(path / "ledger" / name) for name in ("events.jsonl", "plan.json")
    ) and all(name in OF_A_RUN or name[:7] == "metric-" for name in os.listdir(path))


def _walk(path):
    """A file, or all files in a folder, also in folders that it links.

    A folder that is there twice counts once with its files, and then with its name.
    """
    todo, seen = [path], set()
    while todo:
        path = todo.pop()
        if not os.path.isdir(path):
            if os.path.isfile(path):
                yield path
            continue
        real = os.path.realpath(path)
        try:
            names = sorted(os.listdir(path), reverse=True)
        except OSError:
            names = None
        if names is None or real in seen:
            yield path
            continue
        seen.add(real)
        todo += [file for name in names if not _skipped(file := Path(path, name))]


def _sha256(file, known):
    if file not in known:
        whole = hashlib.sha256()
        try:
            with open(file, "rb") as data:
                while part := data.read(1 << 20):
                    whole.update(part)
            known[file] = "sha256:" + whole.hexdigest()
        except OSError:
            known[file] = NOT_READ
    return known[file]


def _whole(root, files: Iterable[Path], known, *texts) -> str:
    whole = hashlib.sha256()
    for text in texts:
        whole.update(text.encode() + b"\0")
    for file in sorted(set(files)):
        name = os.fsencode(file.relative_to(root))
        whole.update(_sha256(file, known).encode() + b" " + name + b"\0")
    return "sha256:" + whole.hexdigest()


def _name(path, root) -> str:
    """The place of a path in a folder, as text that every report can hold."""
    path = path.relative_to(root) if path.is_relative_to(root) else path
    return os.fsencode(path.as_posix()).decode(errors="backslashreplace")


def _changed(root, index, used) -> list[str] | None:
    """The files that differ from the published ones, or were added or removed."""
    try:
        from blake3 import blake3
    except ImportError:
        return None
    published = {
        file: item.get("hash")
        for part in index["parts"]
        for item in part.get("files", ())
        if not _skipped(file := root / part.get("dir", "") / item["path"])
    }

    def differs(file, known):
        try:
            return "blake3:" + blake3().update_mmap(file).hexdigest() != known
        except OSError:
            return True

    here = {file for file in published if os.path.isfile(file)}
    changed = {file for file in here if differs(file, published[file])}
    changed |= set(used) - published.keys()
    if os.path.isfile(own := root / "bundles.json"):  # it wins over a bundle.json
        changed |= {own} - published.keys()
    if not index.get("lazy"):  # then a file that is not here was never fetched
        changed |= published.keys() - here
    names = [_name(file, root) for file in sorted(changed)]
    rest = len(names) - NAMED
    return names[:NAMED] + ([f"and {rest} more"] if rest > 0 else [])
