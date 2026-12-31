"""The card layout serves any environment: nothing in it names a robot, an object or a task."""

import ast
import copy

import pytest

from vuer_env import environment_card


def field(**more):
    return (
        dict(
            name="q",
            shape=[7],
            axis=["joint"],
            unit="rad",
            frame="joint",
            meaning="joint positions",
            range=[-1.0, 1.0],
        )
        | more
    )


@pytest.fixture
def card():
    """A rigid-object environment."""
    return dict(
        format=environment_card.FORMAT,
        id="lab/arm-lifts-cube-v0",
        title="Arm lifts cube v0",
        code=dict(repository="lab/arm", commit="0" * 40, docs="README.md"),
        run=dict(example="make()", launch="python run.py", needs="CPU"),
        versions=[
            dict(name="robot", ref="lab/arm@1"),
            dict(name="table", ref="lab/table@1"),
        ],
        settings=[],
        aids=[],
        reset=dict(
            seed="places the cube",
            options=[dict(name="cube_xy", meaning="where the cube starts")],
            robot_start=[],
        ),
        step=dict(
            rate_hz=50,
            note="Ten physics ticks a step.",
            action=[field(command="joint_position")],
            observation=[field()],
            signals=dict(requested="a", applied="b", measured="c"),
        ),
        tasks=[
            dict(name=name, instruction=text, ref=f"tasks/{name}", time_limit="10 s")
            for name, text in (
                ("lift", "Lift the cube."),
                ("stack", "Put the cube on the block."),
            )
        ],
        scoring=dict(
            entry="env.verdict()", verdicts=["passed", "failed"], reward="1 when done"
        ),
        demo=None,
        known_gaps=[],
    )


def test_another_environment_fills_the_same_card(card):
    page = environment_card.markdown(environment_card.check(card))
    assert (
        "# Arm lifts cube v0" in page
        and "| `cube_xy` | where the cube starts |" in page
    )
    folder = "https://github.com/lab/arm/tree/" + "0" * 40 + "/tasks/"
    assert (
        f"| [`lift`]({folder}lift) | Lift the cube. | 10 s |" in page
        and f"| [`stack`]({folder}stack) |" in page
    )


@pytest.mark.parametrize(
    "where,change,message",
    [
        ((), dict(grasp_assist={}), "/grasp_assist: not a field"),
        (("reset",), dict(piles=[]), "/reset/piles: not a field"),
        (("run",), dict(jaw_mode="limit"), "/run/jaw_mode: not a field"),
        (("step",), dict(rate_hz=None), "/step/rate_hz"),
        ((), dict(versions=[dict(name="robot")]), "/versions/0/ref: missing"),
        (
            (),
            dict(
                tasks=[
                    dict(
                        name="lift",
                        instruction="Lift.",
                        ref="t",
                        time_limit="10 s",
                        checks=[],
                    )
                ]
            ),
            "/tasks/0/checks: not a field",
        ),
        ((), dict(format="0.3.0"), "/format"),
    ],
)
def test_a_card_outside_the_layout_is_refused(card, where, change, message):
    bad = copy.deepcopy(card)
    part = bad
    for key in where:
        part = part[key]
    part.update(change)
    with pytest.raises(ValueError, match=message):
        environment_card.check(bad)


def test_a_missing_field_is_refused(card):
    del card["reset"]["options"]
    with pytest.raises(ValueError, match="/reset/options: missing"):
        environment_card.check(card)


def test_the_format_depends_on_no_environment():
    tree = ast.parse(open(environment_card.__file__).read())
    modules = {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
    }
    modules |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert modules == {"json", "pathlib"}
