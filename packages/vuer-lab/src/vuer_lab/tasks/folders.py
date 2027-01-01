"""Read a task from a folder: ``instruction.md`` and the code that scores it."""

import importlib.util
from contextlib import suppress
from importlib.machinery import SourceFileLoader
from pathlib import Path

from vuer_env import task_card

from . import scoring as new
from .providers import Task, TaskProvider

VERIFIER = "tests/verifier.py"  # inside a task folder without a score.py


def has_scoring(folder: Path) -> bool:
    return (folder / new.SCORE).is_file() or (folder / VERIFIER).is_file()


def load_scoring(folder) -> new.Scoring:
    """``Score`` from ``score.py`` and ``verify`` from ``verifier.py`` in a folder."""
    folder = Path(folder).resolve(strict=True)
    found = []
    for file, name in ((new.SCORE, "Score"), (new.VERIFIER, "verify")):
        if not (folder / file).is_file():
            raise ValueError(f"{folder} has no {file}")
        found.append(getattr(load_module(folder / file), name, None))
        if not callable(found[-1]):
            raise TypeError(f"{folder / file} must define {name}")
    return new.Scoring(*found, folder)


class _FromSource(SourceFileLoader):
    """Never takes ``__pycache__``, which can be older than a file that just changed."""

    def get_code(self, fullname):
        return self.source_to_code(self.get_data(self.path), self.path)


def load_module(path: Path):
    """Run a trusted Python file and return it as a module."""
    name = f"_vuer_lab_{path.stem}"
    loader = _FromSource(name, str(path))
    spec = importlib.util.spec_from_file_location(name, path, loader=loader)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_task(folder, *, verifier=None, scoring=None):
    """Return the ``(provider, verifier)`` pair of a task folder.

    ``instruction.md`` is the text the policy receives, with the ``VARIABLES`` of
    ``verifier.py`` filled in (``vuer_env.task_card``). ``score.py`` defines
    ``Score``, which writes numbers to a ledger after every step, and
    ``verifier.py`` defines ``verify(ledger)``, which judges them at the end.
    Pass ``scoring`` to take both from another folder. ``Score.needs`` names the
    entities the task needs.

    Instead of these two, a task may have ``tests/verifier.py`` with a
    ``Verifier`` that judges during the simulation. Pass ``verifier`` to use such
    a file kept elsewhere.

    ``task.py`` is optional. It defines ``build(instruction)`` and returns a
    ``Task`` with rewards, stopping rules or reset events. ``oracles/`` is
    optional too. Only the ``oracle`` agent reads it, never the verifier.
    """
    folder = Path(folder).resolve(strict=True)
    instruction = task_card.instruction(folder).strip()
    if not instruction:
        raise ValueError(f"{folder / 'instruction.md'} is empty")
    if verifier is None and (scoring is not None or (folder / new.SCORE).is_file()):
        judge = load_scoring(folder if scoring is None else scoring)
        needs = getattr(judge.Score, "needs", ())
    else:
        judge = _load_verifier(
            folder, folder / VERIFIER if verifier is None else verifier
        )
        needs = getattr(type(judge), "requires", ())
    custom = folder / "task.py"
    build = load_module(custom).build if custom.is_file() else Task.instruction
    return (
        TaskProvider(
            frozenset(needs),
            lambda: build(instruction),
            folder,
            None if verifier is None else Path(verifier).resolve(),
        ),
        judge,
    )


def _load_verifier(folder, code):
    code = Path(code)
    if not code.is_file():
        raise ValueError(
            f"No verifier code at {code}. Write it from {folder / 'verifier.md'}, or "
            "pass a folder with your own score.py and verifier.py as scoring"
        )
    checks = getattr(load_module(code.resolve()), "Verifier", None)
    if not callable(checks):
        raise TypeError(f"{code} must define Verifier")
    judge = checks()
    with suppress(AttributeError, TypeError):  # the record says where it is from
        judge._file = code.resolve()
    return judge
