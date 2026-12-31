"""What exactly was tested: every file that a score depends on, and the bundle it came from."""

import os
from collections.abc import Iterable, Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .bundles import _read_bundle, task_name
from .handout import _refs

PACKAGES = ("vuer-lab", "vuer-env", "mujoco")
SKIPPED = {"__pycache__", ".git", ".dreamlake", "MUJOCO_LOG.TXT"}
NAMED = 20  # changed files that the record names


def describe_files(host) -> dict:
    """What the ledger keeps with every trial, beside the policy.

    ``bundle_files`` is one digest over all files that the task and its env use, and
    ``scoring_files`` one over the folder with ``score.py`` and ``verifier.py``. Two runs
    with the same digests were tested with the same files. ``bundle`` is the published
    version that the files came from, and ``bundle_changed`` names the files that are no
    longer as published. Without ``bundle`` they never came from a published version.
    """
    about = {"packages": dict(_versions())}
    if host.scoring and host.scoring.folder:
        about["scoring_files"] = files_digest(host.scoring.folder)
    if (opened := getattr(host, "bundle", None)) is None:
        return about
    root, index, entries = _read_bundle(opened.root)
    names = opened.env, opened.task or task_name(root, host.task_id)
    used = _hashes(_used(root, entries, names))
    about["bundle_files"] = _digest(root, used)
    if index.get("parts"):
        about |= {
            "bundle": index["ref"],
            "bundle_hash": index.get("effectiveHash") or index["rootHash"],
            "bundle_changed": _changed(root, index, used),
        }
    return about


def files_digest(folder) -> str:
    """One digest over the names and the contents of all files in a folder."""
    return _digest(folder, _hashes(_walk(Path(folder))))


def _versions():
    for name in PACKAGES:
        try:
            yield name, version(name)
        except PackageNotFoundError:
            pass


def _blake3():
    """The hash that DreamLake's bundles use."""
    try:
        from blake3 import blake3
    except ImportError as error:
        raise ValueError("Storing a run needs vuer-lab[eval]") from error
    return blake3()


def _hashes(files: Iterable[Path]) -> dict[Path, str]:
    return {
        file: "blake3:" + _blake3().update_mmap(file).hexdigest()
        for file in sorted(set(files))
    }


def _digest(root, hashes: Mapping[Path, str]) -> str:
    whole = _blake3()
    for file, one in hashes.items():
        whole.update(one.encode() + b" " + os.fsencode(file.relative_to(root)) + b"\0")
    return "blake3:" + whole.hexdigest()


def _walk(path):
    """A file, or every file in a folder that somebody wrote."""
    if path.is_file():
        yield path
    for at, folders, names in os.walk(path):
        folders[:] = [name for name in folders if name not in SKIPPED]
        yield from (
            file
            for name in names
            if name not in SKIPPED and (file := Path(at, name)).is_file()
        )


def _used(root, entries, names):
    """The files of these entries and of everything they need, also in other bundles."""
    found, todo = {}, list(names)
    while todo:
        if (name := todo.pop()) in found or name not in entries:
            continue
        entry = found[name] = entries[name]
        needs = [*entry.get("deps", ()), *entry.get("backends", {}).values()]
        todo += [need[1:] for need in needs if str(need).startswith("#")]
    for entry in found.values():
        for use in [*entry.get("uses", ()), *filter(None, [entry.get("path")])]:
            for path in [root / use] if (root / use).exists() else root.glob(use):
                yield from _walk(path)
    for name in _refs(root, found.values()):
        yield from _walk(root / ".dreamlake/refs" / name)


def _changed(root, index, used) -> list[str]:
    """The files that differ from the published ones, or were added or removed."""
    published = {
        root / part["dir"] / file["path"]: file["hash"]
        for part in index["parts"]
        for file in part["files"]
    }
    here = [file for file in published if file.is_file()]
    now = used | _hashes(file for file in here if file not in used)
    changed = {file for file in now if now[file] != published.get(file)}
    if not index.get("lazy"):  # then a file that is not here was never fetched
        changed |= published.keys() - now.keys()
    names = sorted(file.relative_to(root).as_posix() for file in changed)
    rest = len(names) - NAMED
    return names[:NAMED] + ([f"and {rest} more"] if rest > 0 else [])
