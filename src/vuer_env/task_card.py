"""The task card: what must be done and when it passes, as plain Markdown with variables.

A task card is two texts in the folder of a task: ``instruction.md`` for whoever does the task,
and ``verifier.md`` for whoever judges it. They need no headings or fields. A limit that the
judging code uses is a variable in them::

    instruction.md   Leave the box where it is: it may move by less than {{box_moved}}.
    verifier.md      It fails when the box is moved by {{box_moved}} or more.
    verifier.py      VARIABLES = {"box_moved": f"{100 * BOX_MOVED_M:g} cm"}

So the texts and the code cannot give different limits. ``instruction`` and ``read`` return the
texts with the values filled in. Code in a text stays as it is. ``verifier.py`` is Python that
they run: read only the folders of tasks that you trust.
"""

import importlib.util
import re
from pathlib import Path

INSTRUCTION, RULE, CODE = "instruction.md", "verifier.md", "verifier.py"
# A block of code, a piece of code, or a variable. Only a variable has a name.
_PARTS = re.compile(
    r"(?:```|~~~).*?(?:```|~~~)|`[^`\n]*`|{{\s*(?P<name>[A-Za-z_][\w.-]*)\s*}}",
    re.DOTALL,
)


def names(text):
    """The variables of a text, in order of first appearance."""
    return list(dict.fromkeys(m["name"] for m in _PARTS.finditer(text) if m["name"]))


def fill(text, values):
    """The text with the value of each variable in its place."""
    if missing := [name for name in names(text) if name not in values]:
        raise ValueError(f"No value for {', '.join(missing)}")
    return _PARTS.sub(lambda m: str(values[m["name"]]) if m["name"] else m[0], text)


def values(folder):
    """``VARIABLES`` of the task's ``verifier.py``; empty without that file or without the name."""
    path = Path(folder) / CODE
    if not path.is_file():
        return {}
    spec = importlib.util.spec_from_file_location("_task_card_verifier", path)
    module = importlib.util.module_from_spec(spec)
    # Not from __pycache__, which can be older than a file that just changed.
    code = compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
    exec(code, module.__dict__)
    return dict(getattr(module, "VARIABLES", {}))


def instruction(folder):
    """What the policy is told. The code runs only if the text has variables."""
    path = Path(folder) / INSTRUCTION
    text = path.read_text(encoding="utf-8")
    try:
        return fill(text, values(folder)) if names(text) else text
    except ValueError as error:
        raise ValueError(f"{path}: {error}. Set it in VARIABLES of {CODE}") from None


def read(folder):
    """``(instruction, rule)`` filled in. Fails if a value of ``VARIABLES`` is in neither."""
    texts = [
        (Path(folder) / file).read_text(encoding="utf-8")
        for file in (INSTRUCTION, RULE)
    ]
    known = values(folder)
    filled = tuple(fill(text, known) for text in texts)
    if unused := known.keys() - {name for text in texts for name in names(text)}:
        raise ValueError(
            f"The texts of {folder} do not mention {', '.join(sorted(unused))}"
        )
    return filled


def page(folder, title):
    """Both texts on one page, for people. It gives the rule away: save it under a name that starts
    with ``verifier``, as every file that a policy must not see."""
    told, rule = read(folder)
    rule = "\n".join(_lower_headings(rule.strip().splitlines()))
    return f"# {title}\n\n## What the policy is told\n\n{told.strip()}\n\n{rule}\n"


def _lower_headings(lines):
    """Headings one level down, but not a line that starts with # in a block of code."""
    code = False
    for line in lines:
        if line.lstrip().startswith(("```", "~~~")):
            code = not code
        yield f"#{line}" if line.startswith("#") and not code else line
