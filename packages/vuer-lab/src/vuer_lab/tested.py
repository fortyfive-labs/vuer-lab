"""What exactly was tested: the files that a score depends on, and the bundle they came from."""

import hashlib
import json
import os
from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .bundles import Checkout, _read_bundle, task_name

PACKAGES = ("vuer-lab", "vuer-env", "mujoco")
SKIPPED = {"__pycache__", ".git", ".dreamlake", "node_modules", "MUJOCO_LOG.TXT"}
NAMED = 20  # files that the record names
GONE = "unreadable"


def describe_files(host, policy, max_steps: int) -> dict:
    """What the ledger keeps with every trial about the files behind its score.

    Each ``..._files`` is one digest over names and contents. ``files`` is the one of
    everything that the entries of the task and its env use, as the manifest says, with
    these entries, the ``env.py`` that ran and the other bundles. ``task_files`` and
    ``scoring_files`` are the folder of the task and the code that scores it, and
    ``..._from`` is their place in the bundle, or ``elsewhere``. ``bundle`` is the published
    version that was pulled, and ``bundle_changed`` names the files that are not as
    published, or is ``None`` when that could not be checked.
    """
    about = {"packages": dict(_versions()), "max_steps": max_steps}
    if inputs := getattr(policy, "inputs", None):
        about["inputs"] = {
            key: digest(value) if isinstance(value, Path) else "given"
            for key, value in inputs.items()
        }
    opened = getattr(host, "_checkout", None)
    opened = opened if isinstance(opened, Checkout) else None
    provider = getattr(host, "task_provider", None)
    scoring = getattr(host, "scoring", None)
    places = {
        "task": getattr(provider, "folder", None),
        "scoring": getattr(scoring, "folder", None)
        or getattr(provider, "verifier", None),
    }
    for name, place in places.items():
        if place is not None:
            place = Path(place).resolve()
            inside = opened is not None and place.is_relative_to(opened.root)
            about[f"{name}_from"] = _name(place, opened.root) if inside else "elsewhere"
            about[f"{name}_files"] = digest(place)
    if opened is not None:
        about |= _describe_bundle(host, opened)
    return about


def digest(path) -> str:
    """One digest over a file, or over the names and the contents of a folder's files."""
    path = Path(path)
    if os.path.isfile(path):
        return _sha256(path)
    return _whole(path, _walk(path))


def _versions():
    for name in PACKAGES:
        try:
            yield name, version(name)
        except PackageNotFoundError:
            pass


def _describe_bundle(host, opened):
    root, index, entries = _read_bundle(opened.root)
    task = opened.task or task_name(root, host.task_id)
    found = _needed(entries, (opened.env, task))
    files = {file for entry in found.values() for file in _uses(root, entry)}
    # An index of another entry says nothing about the files of this one.
    ours = index.get("parts") and index.get("entry") in (None, task, opened.env)
    refs = [part.get("dir") for part in index["parts"]] if ours else [".dreamlake/refs"]
    files |= {file for ref in refs if ref for file in _walk(root / ref)}
    about = {
        "files": _whole(
            root, files, json.dumps(found, sort_keys=True), _name(opened.loaded, root)
        )
    }
    if ours:
        about |= {
            "bundle": index.get("ref"),
            "bundle_hash": index.get("effectiveHash") or index.get("rootHash"),
            "bundle_changed": _changed(root, index, files),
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
        place = use.lstrip("/")
        if use and ".." not in Path(place).parts:
            whole = os.path.exists(root / place)
            for path in [root / place] if whole else root.glob(place):
                if path == root or not _skipped(path):
                    yield from _walk(path)


def _skipped(path):
    """What nobody wrote as a part of the bundle: caches, tools and the runs themselves."""
    return (
        path.name in SKIPPED
        or path.suffix == ".pyc"
        or os.path.isfile(path / "pyvenv.cfg")
        or os.path.isfile(path / "ledger/events.jsonl")
    )


def _walk(path):
    """A file, or all files in a folder, also in the folders that it links."""
    if not os.path.isdir(path):
        if os.path.isfile(path):
            yield path
        return
    seen, unreadable = set(), []
    for at, folders, names in os.walk(
        path, followlinks=True, onerror=lambda error: unreadable.append(error.filename)
    ):
        if (real := os.path.realpath(at)) in seen:
            folders.clear()  # a link back to where we were
            continue
        seen.add(real)
        folders[:] = [name for name in folders if not _skipped(Path(at, name))]
        for name in names:
            if os.path.isfile(file := Path(at, name)) and not _skipped(file):
                yield file
    yield from map(Path, unreadable)


def _sha256(file):
    known = hashlib.sha256()
    try:
        with open(file, "rb") as data:
            while part := data.read(1 << 20):
                known.update(part)
    except OSError:
        return GONE
    return "sha256:" + known.hexdigest()


def _whole(root, files: Iterable[Path], *texts) -> str:
    whole = hashlib.sha256()
    for text in texts:
        whole.update(text.encode() + b"\0")
    for file in sorted(set(files)):
        name = os.fsencode(file.relative_to(root))
        whole.update(_sha256(file).encode() + b" " + name + b"\0")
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
