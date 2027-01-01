import os

import pytest

from vuer_env import task_card

CODE = 'BOX_MOVED_M = 0.03\nVARIABLES = {"box_moved": f"{100 * BOX_MOVED_M:g} cm"}\n'


def task(folder, instruction, rule, code=CODE):
    (folder / "instruction.md").write_text(instruction)
    (folder / "verifier.md").write_text(rule)
    if code is not None:
        (folder / "verifier.py").write_text(code)
    return folder


def test_both_texts_get_the_limit_of_the_judging_code(tmp_path):
    task(
        tmp_path,
        "Keep it within {{box_moved}}.\n",
        "Fails at {{ box_moved }} or more.\n",
    )
    assert task_card.read(tmp_path) == (
        "Keep it within 3 cm.\n",
        "Fails at 3 cm or more.\n",
    )
    assert task_card.instruction(tmp_path) == "Keep it within 3 cm.\n"


def test_code_in_a_text_stays_as_it_is():
    text = "`{{a}}` {{a}}\n```\n{{b}}\n```\n"
    assert task_card.names(text) == ["a"]
    assert task_card.fill(text, {"a": 1}) == "`{{a}}` 1\n```\n{{b}}\n```\n"


def test_a_variable_without_a_value_and_a_value_without_a_variable_fail(tmp_path):
    task(tmp_path, "Keep it within {{moved}}.", "Fails.")
    with pytest.raises(ValueError, match="No value for moved"):
        task_card.instruction(tmp_path)
    with pytest.raises(ValueError, match="No value for moved"):
        task_card.read(tmp_path)
    task(tmp_path, "Go.", "Fails.")
    with pytest.raises(ValueError, match="do not mention box_moved"):
        task_card.read(tmp_path)


def test_a_text_without_variables_does_not_run_the_code(tmp_path):
    task(tmp_path, "Go.\n", "Fails.\n", code="raise RuntimeError")
    assert task_card.instruction(tmp_path) == "Go.\n"


def test_a_limit_that_changed_within_the_same_second_is_the_new_one(tmp_path):
    task(tmp_path, "Keep it within {{box_moved}}.", "Fails.")
    assert task_card.instruction(tmp_path) == "Keep it within 3 cm."
    code = tmp_path / "verifier.py"
    then = code.stat().st_mtime_ns
    code.write_text(CODE.replace("0.03", "0.05"))
    os.utime(code, ns=(then, then))
    assert task_card.instruction(tmp_path) == "Keep it within 5 cm."


def test_a_task_without_code_is_still_a_task_card(tmp_path):
    assert task_card.read(task(tmp_path, "Go.", "Fails.", code=None)) == (
        "Go.",
        "Fails.",
    )


def test_the_page_keeps_code_and_lowers_headings(tmp_path):
    task(tmp_path, "Go.", "# Rule\n\n```\n# {{x}}\n```\n{{box_moved}}")
    page = task_card.page(tmp_path, "Box")
    assert page.startswith("# Box\n\n## What the policy is told\n\nGo.\n\n## Rule\n")
    assert "\n# {{x}}\n" in page and page.endswith("3 cm\n")
