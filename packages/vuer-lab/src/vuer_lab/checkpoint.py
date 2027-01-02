"""The ``policy.pt`` of ``vuer-lab train`` as a policy. Use it wherever a policy file is accepted.

The file says itself what the policy sees and what it does. This reads it without PyTorch,
and runs nothing that is in it. ``checkpoint_policy`` runs the network, in the policy's own
process.
"""

import pickle
import zipfile
from collections import OrderedDict
from importlib.util import find_spec
from pathlib import Path

from .policy import space_signature

RUNS = Path(__file__).with_name("checkpoint_policy.py")
MOST = 1 << 24  # bytes of the part that describes the rest
HOW = (
    "Write a policy.py whose class Policy loads it, and give the file to that one: "
    "policy.py --input checkpoint={name}"
)


def is_checkpoint(policy) -> bool:
    """Whether this names a PyTorch file instead of a ``.py`` policy file or an agent."""
    return Path(str(policy)).suffix == ".pt"


def read(file) -> dict:
    """What a ``policy.pt`` says about its policy, without the numbers.

    Raises ``ValueError`` for every other file, and says what kind it is.
    """
    file = Path(file)
    if not file.is_file():
        raise FileNotFoundError(f"Expected a file at {file}")
    how = HOW.format(name=file.name)
    try:
        with zipfile.ZipFile(file) as archive:
            names = {name.partition("/")[2]: name for name in archive.namelist()}
            if "constants.pkl" in names:
                raise _Other(
                    f"{file.name} is a TorchScript file, such as Isaac Lab exports. It "
                    f"does not say which observations it expects. {how}"
                )
            if "data.pkl" not in names:
                raise _Other(f"{file.name} is not a PyTorch file")
            if broken := archive.testzip():
                raise _Other(f"{file.name} is damaged, at {broken}")
            with archive.open(names["data.pkl"]) as data:
                about = _Description(_Most(data)).load()
    except _Other:
        raise
    except (zipfile.BadZipFile, EOFError) as error:
        raise _Other(f"{file.name} is damaged, or not a PyTorch file") from error
    except Exception as error:  # a pickle can be wrong in many ways
        raise _Other(
            f"{file.name} is not a policy.pt of vuer-lab train: {error}. {how}"
        ) from error
    needs = {"policy", "action_space", "observation_space", "hidden_dims"}
    if not isinstance(about, dict) or not needs <= about.keys():
        raise _Other(
            f"{file.name} is not a policy.pt of vuer-lab train. It does not say what the "
            f"policy sees and does. {how}"
        )
    if about.get("format") != 2:
        raise _Other(f"{file.name} has a format that this vuer-lab does not know")
    return about


def refuse_other_spaces(env, policy) -> None:
    """Raise ``ValueError`` if ``policy`` is a ``policy.pt`` that cannot run in ``env``.

    Somebody chose the wrong file then, so this is no failed episode. A policy file or an
    agent passes.
    """
    file = getattr(policy, "file", policy)
    if not is_checkpoint(file):
        return
    if getattr(policy, "inputs", None):
        raise ValueError(f"{Path(file).name} takes no inputs")
    about = read(file)
    if wrong := [
        text
        for name in ("observation", "action")
        for text in _differ(
            about[f"{name}_space"], space_signature(getattr(env, f"{name}_space")), name
        )
    ]:
        more = f", and {len(wrong) - 3} more" if len(wrong) > 3 else ""
        raise ValueError(
            f"{Path(file).name} does not fit this task: {'; '.join(wrong[:3])}{more}"
        )
    try:
        here = find_spec("torch")
    except ModuleNotFoundError:
        here = None
    if here is None:
        from . import _torch  # noqa: F401 - it says what to install


def _differ(model, task, at) -> list[str]:
    """Where two descriptions of a space are not the same."""
    if model == task:
        return []
    if model.get("kind") == task.get("kind") == "dict":
        one, two = dict(model["items"]), dict(task["items"])
        found = [f"only the model has {at}.{name}" for name in one if name not in two]
        found += [f"only the task has {at}.{name}" for name in two if name not in one]
        for name in one.keys() & two.keys():
            found += _differ(one[name], two[name], f"{at}.{name}")
        return sorted(found) or [f"{at} has its parts in another order"]
    return [
        f"{at} has the {key} {_short(model.get(key))} in the model and "
        f"{_short(task.get(key))} in the task"
        for key in {**model, **task}
        if model.get(key) != task.get(key)
    ]


def _short(value):
    text = str(value)
    return text if len(text) <= 60 else f"{text[:57]}..."


class _Other(ValueError):
    """The file is something else."""


class _Most:
    """The beginning of a file. What is packed can be far larger than the file."""

    def __init__(self, file):
        self.file, self.left = file, MOST

    def read(self, size=-1):
        return self._count(self.file.read(self.left + 1 if size < 0 else size))

    def readline(self):
        return self._count(self.file.readline(self.left + 1))

    def _count(self, data):
        self.left -= len(data)
        if self.left < 0:
            raise ValueError("its description is too large")
        return data


class _Number:
    """In place of a tensor, and of everything else that PyTorch would make."""

    def __init__(self, *_, **__):
        pass

    def __setstate__(self, _):
        pass


class _Description(pickle.Unpickler):
    """Reads plain data. It looks nothing up, so no code of the file or of a package runs."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if module in ("torch", "torch._utils"):
            return _Number
        raise ValueError(f"it holds {module}.{name}")

    def persistent_load(self, _):
        return _Number()
