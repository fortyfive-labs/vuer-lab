"""The environment card: how to run, control and judge one environment ID, in fixed fields.

A card is JSON for programs, and a page with the same content for people. A field is on the card only
if someone needs it to run, control or judge the environment, and cannot get it from another field.
``LAYOUT`` lists the fields. A card has all of them and no others (``check``), so a field never names a
robot, an object or a task. What is special to one environment is a value: a row with a name, such as
a version, a setting or a task. An environment with nothing to say leaves the list empty, and
``known_gaps`` says in plain sentences what a reader would miss.

Let a script fill in a card from the environment itself, and save it with ``write``. ``task_card`` has
the other card: what must be done, and when it passes.
"""

import json
from pathlib import Path

FORMAT = "0.6.0"


class Null:
    """A value that may be null."""

    def __init__(self, of):
        self.of = of


ANY = object()  # a value in the environment's own terms: number, text, list or null
NUMBER = (int, float)
VALUE = dict(name=str, value=ANY)
ITEM = dict(name=str, meaning=str)
FIELD = dict(
    name=str,
    shape=[(int, str)],
    axis=[str],
    unit=str,
    frame=str,
    meaning=str,
    range=Null([NUMBER]),
)
LAYOUT = dict(
    format=str,
    id=str,
    title=str,
    code=dict(repository=str, commit=str, docs=str),
    run=dict(
        example=str, launch=str, needs=str
    ),  # example: Python that steps it; launch: the command of a full attempt
    versions=[dict(name=str, ref=str)],  # robot, scene, start states, simulator
    settings=[
        dict(name=str, value=ANY, meaning=str)
    ],  # what changes the behavior under the same ID
    aids=[ITEM],  # help that real physics would not give
    reset=dict(seed=str, options=[ITEM], robot_start=[VALUE]),
    step=dict(
        rate_hz=NUMBER,
        note=str,
        action=[dict(FIELD, command=str)],
        observation=[FIELD],
        signals=dict(requested=str, applied=str, measured=str),
    ),
    # What a robot can be asked to do here. The pass rule stays in the task's own folder (ref): a
    # policy, or an agent that writes one, may read the card and must not see the rule.
    tasks=[dict(name=str, instruction=str, ref=str, time_limit=str)],
    scoring=dict(entry=str, verdicts=[str], reward=str),
    # One attempt in this version, passed or not. settings and start: what make() and reset() got.
    demo=Null(
        dict(
            task=str,
            policy=str,
            repository=str,
            commit=str,
            settings=[VALUE],
            start=[VALUE],
            verdict=str,
            end=str,
            replay=Null(dict(uri=str, name=str)),
        )
    ),
    known_gaps=[str],
)


def problems(value, layout=None, path=""):
    """Where ``value`` leaves the layout: missing, extra or mistyped fields."""
    layout = LAYOUT if layout is None else layout
    if layout is ANY:
        return []
    if isinstance(layout, Null):
        return [] if value is None else problems(value, layout.of, path)
    if isinstance(layout, dict):
        if not isinstance(value, dict):
            return [f"{path}: expected fields"]
        found = [
            f"{path}/{k}: not a field of the card" for k in value.keys() - layout.keys()
        ]
        found += [f"{path}/{k}: missing" for k in layout.keys() - value.keys()]
        return sorted(found) + [
            p
            for k in layout
            if k in value
            for p in problems(value[k], layout[k], f"{path}/{k}")
        ]
    if isinstance(layout, list):
        if not isinstance(value, list):
            return [f"{path}: expected a list"]
        return [
            p
            for i, item in enumerate(value)
            for p in problems(item, layout[0], f"{path}/{i}")
        ]
    if not isinstance(value, layout) or isinstance(value, bool):
        return [f"{path}: unexpected {type(value).__name__}"]
    return []


def check(card):
    """Raise ValueError unless the card has exactly the layout."""
    found = problems(card)
    if not found and card["format"] != FORMAT:
        found = [f"/format: expected {FORMAT}"]
    if found:
        raise ValueError("Not an environment card:\n" + "\n".join(found))
    return card


def values(items):
    """A dict as rows."""
    return [dict(name=k, value=v) for k, v in items.items()]


# -- the readable page ---------------------------------------------------------------------------


def _table(head, rows):
    lines = [
        "| " + " | ".join(head) + " |",
        "| " + " | ".join("---" for _ in head) + " |",
    ]
    return "\n".join(
        lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    )


def _short(value):
    """Numbers with at most four decimals, also inside lists."""
    if isinstance(value, list):
        return [_short(v) for v in value]
    return round(value, 4) if isinstance(value, float) else value


def _fields(rows):
    """Actions or observations, one column for each field of a row."""
    head = [
        k
        for k in ("name", "shape", "axis", "unit", "frame", "command", "range")
        if k in rows[0]
    ]
    show = dict(
        name=lambda v: f"`{v}`",
        shape=lambda v: " × ".join(map(str, v)) or "one number",
        axis=", ".join,
        command=lambda v: f"`{v}`",
        range=lambda v: f"{v[0]:g} to {v[1]:g}" if v else "-",
    )
    return _table(
        [f"`{k}`" for k in (*head, "meaning")],
        [[show.get(k, str)(r[k]) for k in (*head, "meaning")] for r in rows],
    )


def _items(rows, *keys):
    """Rows of a list, one column for each key; a name, a value or a ref is code."""
    code = ("name", "value", "ref")
    if not rows:
        return "None."
    return _table(
        [f"`{k}`" for k in keys],
        [[f"`{_short(r[k])}`" if k in code else r[k] for k in keys] for r in rows],
    )


def _named(rows):
    return (
        ", ".join(f"{r['name']} `{r['value']}`" for r in rows if r["value"] is not None)
        or "none"
    )


def _demo(d):
    if d is None:
        return "None yet."
    code = f"[`{d['repository']}` at `{d['commit'][:7]}`](https://github.com/{d['repository']}/tree/{d['commit']})"
    replay = (
        f"[`{d['replay']['name']}`]({d['replay']['uri']})" if d["replay"] else "none"
    )
    rows = [
        ("`task`", f"`{d['task']}`"),
        ("`policy`", d["policy"]),
        ("`repository`, `commit`", code),
        ("`settings`", _named(d["settings"])),
        ("`start`", _named(d["start"])),
        ("`verdict`", f"**`{d['verdict']}`**"),
        ("`end`", d["end"]),
        ("`replay`", replay),
    ]
    return _table(["Field", "Value"], rows)


def markdown(card):
    """The card as a page: the fields of the JSON, in the same order and by the same names."""
    code, run, reset, step, scoring = (
        card[k] for k in ("code", "run", "reset", "step", "scoring")
    )
    github = f"https://github.com/{code['repository']}"
    at = f"{code['repository']}` at `{code['commit'][:7]}"
    tasks = [
        dict(t, name=f"[`{t['name']}`]({github}/tree/{code['commit']}/{t['ref']})")
        for t in card["tasks"]
    ]
    parts = [
        f"# {card['title']} · environment card",
        f"The same values as `{name(card)}.json`, by the same names. "
        "Long numbers are rounded here.",
        _table(
            ["Field", "Value"],
            [
                ("`format`", f"`{card['format']}`"),
                ("`id`", f"`{card['id']}`"),
                (
                    "`code`",
                    f"[`{at}`]({github}/tree/{code['commit']}), "
                    f"docs: [`{code['docs']}`]({github}/blob/{code['commit']}/{code['docs']})",
                ),
            ],
        ),
        "## `run`: how to run it",
        f"**`needs`:** {run['needs']}",
        "**`example`:** steps the environment",
        f"```python\n{run['example'].strip()}\n```",
        "**`launch`:** "
        + ("a full attempt" if tasks else "a scripted motion, since there is no task"),
        f"```bash\n{run['launch']}\n```",
        "## `versions`: what this ID fixes",
        _items(card["versions"], "name", "ref"),
        "## `settings`: what changes the behavior under the same ID",
        _items(card["settings"], "name", "value", "meaning"),
        "## `aids`: help that real physics would not give",
        _items(card["aids"], "name", "meaning"),
        "## `reset`: how an attempt starts",
        f"**`seed`:** {reset['seed']}.",
        "**`options`:**" + ("" if reset["options"] else " none"),
        *([_items(reset["options"], "name", "meaning")] if reset["options"] else []),
        "**`robot_start`:**" + ("" if reset["robot_start"] else " none"),
        *(
            [_items(reset["robot_start"], "name", "value")]
            if reset["robot_start"]
            else []
        ),
        "## `step`: how to control it",
        f"**`rate_hz`:** {step['rate_hz']}",
        f"**`note`:** {step['note']}",
        "### `step.action`: what you send",
        _fields(step["action"]),
        "### `step.observation`: what you get back",
        _fields(step["observation"]),
        "### `step.signals`: where to find what was requested, applied and measured",
        _table(["Field", "Value"], [(f"`{k}`", v) for k, v in step["signals"].items()]),
        "## `tasks`: what the robot can be asked to do",
        _table(
            ["`name`, links to `ref`", "`instruction`", "`time_limit`"],
            [(t["name"], t["instruction"], t["time_limit"]) for t in tasks],
        )
        if tasks
        else "None.",
        "## `scoring`: how to get the result",
        _table(
            ["Field", "Value"],
            [
                ("`entry`", f"`{scoring['entry']}`"),
                (
                    "`verdicts`",
                    ", ".join(f"`{v}`" for v in scoring["verdicts"]) or "none",
                ),
                ("`reward`", scoring["reward"]),
            ],
        ),
        *(
            ["The pass rule is not on the card, so that a policy cannot aim at it."]
            if tasks
            else []
        ),
        "## `demo`: one attempt in this version",
        _demo(card["demo"]),
        "## `known_gaps`: what is missing",
        "\n".join(f"- {gap}" for gap in card["known_gaps"]) or "None.",
    ]
    return "\n\n".join(parts) + "\n"


def name(card):
    """The file name of a card: its ID without the owner."""
    return card["id"].rpartition("/")[2]


def write(out, card):
    """Write ``NAME.json`` and ``NAME.md`` into the folder ``out``."""
    check(card)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name(card)}.json").write_text(
        json.dumps(card, indent=1, ensure_ascii=False) + "\n"
    )
    (out / f"{name(card)}.md").write_text(markdown(card))
