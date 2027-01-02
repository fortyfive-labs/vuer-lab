"""Load an environment or a policy from a published bundle, or from a folder with one.

What a bundle needs, it says itself: ``requirements.txt`` names its packages, an ``env-set``
names the variants of an environment, and a ``policy`` entry names the ``inputs`` of its
file. Nothing here knows a certain bundle or simulator.
"""

import json
import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import mkdtemp

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

from .agents import is_agent
from .bundles import _folder, _read_bundle, _select, open_task, task_env
from .policy_process import PolicyProcess
from .remote_policy import RemotePolicy

REFERENCE = re.compile(r"([a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9._-]*)(?:@([1-9]\d*))?")
OURS = ("vuer-lab", "vuer-env")  # they run the bundle, so the caller's versions count


def _cache() -> Path:
    home = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(home) / "vuer-lab" / "bundles"


def _dl(*words) -> dict:
    """What ``dl bundle`` answers in JSON."""
    if shutil.which("dl") is None:
        raise ValueError(
            "Loading a bundle needs the DreamLake command, dl, and a login"
        )
    done = subprocess.run(
        ["dl", "bundle", *map(str, words), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        raise ValueError(
            f"dl bundle {words[0]}: {(done.stderr or done.stdout).strip()}"
        )
    return json.loads(done.stdout)


class Bundle:
    """One version of a bundle. Its entries are known, and files come when they are needed.

    ``source`` is ``NAMESPACE/NAME`` or ``NAMESPACE/NAME@VERSION``, or the path of a folder,
    as a ``Path`` or beginning with ``.``, ``/`` or ``~``.
    """

    def __init__(self, source: str | Path):
        if isinstance(source, Path) or str(source).startswith((".", "/", "~")):
            self.folder, _, self.entries = _read_bundle(Path(source).expanduser())
            self.name = str(self.folder)
            return
        if not (found := REFERENCE.fullmatch(source)):
            raise ValueError(
                f"{source!r} is no bundle. Give NAMESPACE/NAME@VERSION, or a folder as ./NAME"
            )
        name, number = found.groups()
        self.folder = None
        if number is None:
            number = _dl("entries", name)["version"]
        self.name = f"{name}@{number}"
        self._place = _cache() / self.name
        _, _, self.entries = _read_bundle(self._pull())

    def files(self, *entries: str) -> Path:
        """A folder with the files of these entries and of all that they depend on."""
        return self.folder or self._pull(*sorted(set(entries)))

    def _pull(self, *entries):
        folder = self._place / ("+".join(entries) or "manifest")
        if folder.is_dir():
            return folder
        self._place.mkdir(parents=True, exist_ok=True)
        new = Path(mkdtemp(prefix=".", dir=self._place))
        try:
            if not entries:
                _dl("pull", self.name, "--lazy", "--force", "-o", new)
            for entry in entries:
                _dl("pull", f"{self.name}#{entry}", "--force", "-o", new)
            try:
                new.rename(folder)
            except OSError:  # somebody else was faster, with the same files
                if not folder.is_dir():
                    raise
        finally:
            shutil.rmtree(new, ignore_errors=True)
        return folder


class Env:
    """A task in its environment, from a bundle. It is a description: ``open`` builds it.

    ``task`` and ``env`` are names of entries, ``variant`` is the chosen one of
    ``variants``, and ``reset`` holds what this variant gives to every reset.
    """

    def __init__(
        self, source, folder, task, env, *, variants=(), variant=None, reset=None
    ):
        self.source, self.folder, self.task, self.env = source, Path(folder), task, env
        self.variants, self.variant, self.reset = (
            list(variants),
            variant,
            dict(reset or {}),
        )

    @classmethod
    def load(cls, source, task: str | None = None, variant: str | None = None):
        """``task`` is needed only if the bundle has several. ``variant`` is one of the names
        in the ``env-set`` that the environment of the task is in."""
        bundle = Bundle(source)
        task = _select(bundle.entries, {}, "task", task)
        folder = bundle.files(task)
        env = task_env(folder, task)
        if (
            env is None
            and sum(e["kind"] == "env" for e in bundle.entries.values()) == 1
        ):
            env = _select(bundle.entries, {}, "env", None)
            folder = bundle.files(task, env)
        variants = _variants(bundle.entries, env)
        reset = {}
        if variant is not None:
            if variant not in variants:
                known = ", ".join(variants) or "none"
                raise ValueError(f"{task} has no variant {variant!r}. It has: {known}")
            env, reset = variants[variant]
            folder = bundle.files(task, env)
        return cls(
            bundle.name,
            folder,
            task,
            env,
            variants=variants,
            variant=variant,
            reset=reset,
        )

    def __repr__(self):
        variant = f", variant={self.variant!r}" if self.variant else ""
        return f"Env.load({self.source!r}, task={self.task!r}{variant})"

    def open(self):
        """Build it in this process. This runs code of the bundle."""
        if wrong := missing(requirements(self.folder)):
            raise ValueError(
                f"{self.source} needs {', '.join(wrong)}. Install what "
                f"{self.folder / 'requirements.txt'} lists, or run it on other compute"
            )
        return open_task(self.folder, self.task, env=self.env)


def _variants(entries, env) -> dict[str, tuple[str, dict]]:
    """The named items of every ``env-set`` that ``env`` is in: an environment and a reset."""
    found = {}
    for entry in entries.values():
        items = entry.get("envs", []) if entry["kind"] == "env-set" else []
        if env is None or all(item["env"] != f"#{env}" for item in items):
            continue
        for item in items:
            if name := item.get("name"):
                found[name] = (
                    item["env"].removeprefix("#"),
                    dict(item.get("reset") or {}),
                )
    return found


class Policy:
    """What turns an observation into an action, at every step.

    It is a description: each trial starts the policy anew, in a process of its own.
    """

    def __init__(
        self, source: str, file: Path | None = None, inputs: Mapping | None = None
    ):
        self.source, self.file, self.inputs = source, file, dict(inputs or {})

    @classmethod
    def load(cls, source, name: str | None = None, *, inputs: Mapping | None = None):
        """``source`` is a policy file, a ``policy.pt``, a bundle with a ``policy`` entry, ``"nop"``,
        ``"oracle"``, or the ``ws://`` or ``wss://`` address of a policy that runs elsewhere.

        ``name`` is the entry, if the bundle has several. ``inputs`` are for the ``Policy``
        class in the file. A ``Path`` in them is a file or a folder that the policy gets.
        """
        if isinstance(source, cls):
            return source
        if is_agent(source) or str(source).startswith(("ws://", "wss://")):
            if name or (inputs and not is_agent(source)):
                raise ValueError(f"{source} takes no name and no inputs")
            return cls(str(source), inputs=inputs)
        path = Path(source).expanduser()
        if path.suffix in (".py", ".pt"):
            return cls(str(source), path.resolve(strict=True), inputs)
        bundle = Bundle(source)
        name = _select(bundle.entries, {}, "policy", name)
        folder, entry = bundle.files(name), bundle.entries[name]
        own = {
            key: _inside(folder, value)
            for key, value in entry.get("inputs", {}).items()
        }
        file = _policy_file(folder, name, entry)
        return cls(f"{bundle.name}#{name}", file, {**own, **(inputs or {})})

    def __repr__(self):
        return f"Policy.load({self.source!r})"

    def start(self) -> PolicyProcess | RemotePolicy:
        """A policy for ``run_seed``."""
        if self.source.startswith(("ws://", "wss://")):
            return RemotePolicy(self.source)
        return PolicyProcess(self.file or self.source, inputs=self.inputs)


def _policy_file(folder, name, entry) -> Path:
    """The Python file that the entry names, or the only one in the folders it uses."""
    if path := entry.get("path"):
        return _inside(folder, path)
    found = {
        file
        for use in entry.get("uses", ())
        if use.endswith("/")
        for file in (folder / use).glob("*.py")
    }
    if len(found) != 1:
        raise ValueError(f"Policy {name!r} must name its Python file as `path`")
    return found.pop()


def _inside(folder, name) -> Path:
    """A file or a folder of the bundle. A name that leads out of it is refused."""
    path = (folder / name).resolve(strict=True)
    if not path.is_relative_to(folder.resolve()):
        raise ValueError(f"{name} is outside the bundle")
    return path


def tools_file(env: Env) -> Path | None:
    """The ``tools.py`` of an environment: what an agent can do in it. See ``agentic``."""
    if env.env is None:
        return None
    root, _, entries = _read_bundle(env.folder)
    place = _folder(root, entries[env.env], "tools.py")
    return place and place / "tools.py"


def requirements(folder) -> dict[str, Requirement | None]:
    """The lines of ``requirements.txt`` in a bundle, without the ones for Vuer Lab itself.

    A line that is no requirement, such as an option for pip, has ``None``.
    """
    file = Path(folder) / "requirements.txt"
    if not file.is_file():
        return {}
    found = {}
    for line in file.read_text("utf-8").splitlines():
        line = re.sub(r"(^|\s)#.*", "", line).strip()
        try:
            need = Requirement(line) if line else None
        except InvalidRequirement:
            need = None
        if line and not (need and canonicalize_name(need.name) in OURS):
            found[line] = need
    return found


def missing(needs: Mapping[str, Requirement | None]) -> list[str]:
    """Which of these packages are not installed here in a version that is allowed."""
    wrong = []
    for need in needs.values():
        if need is None or (need.marker and not need.marker.evaluate()):
            continue
        try:
            here = version(need.name)
        except PackageNotFoundError:
            here = None
        if here is None or not need.specifier.contains(here, prereleases=True):
            wrong.append(f"{need} (here: {here or 'not installed'})")
    return wrong
