import json
import subprocess
import sys

import pytest
from conftest import SFT_SAMPLE, TRAINING, assistant, conversation, tool_call

from build_rs_dpo import action, branch_points, pick_branches, render_completion

KPI = tool_call("company_kpis", company="UBER", metric="gross_bookings")
CALC = tool_call("calculator", op="pct_change", inputs={"a": 1, "b": 2})
SEARCH = tool_call("search_filings", query="gross bookings")
RESULT = {"role": "tool", "content": "{\"value\": 1}"}


def runs(*outcomes: bool, convo: dict) -> list[tuple[dict, bool]]:
    return [(convo, p) for p in outcomes]


def test_action_ignores_wording_of_tool_call_turns():
    assert action(assistant("Let me check.", KPI)) == action(assistant("Checking KPIs", KPI))


def test_action_distinguishes_arguments_and_tools():
    other = tool_call("company_kpis", company="UBER", metric="trips")
    assert action(assistant("", KPI)) != action(assistant("", other))
    assert action(assistant("", KPI)) != action(assistant("", KPI, CALC))
    assert action(assistant("", KPI, CALC)) != action(assistant("", CALC, KPI))


def test_action_of_text_turns_and_tool_results_uses_content():
    assert action(assistant("answer A")) != action(assistant("answer B"))
    assert action(RESULT) == action(dict(RESULT))
    assert action({"role": "user", "content": "x"}) != action({"role": "tool", "content": "x"})


def test_branch_point_found_where_runs_share_a_prefix_then_differ():
    good = conversation(assistant("a", KPI), RESULT, assistant("", CALC))
    bad = conversation(assistant("b", KPI), RESULT, assistant("", SEARCH))
    points = branch_points(runs(True, True, convo=good) + runs(False, False, convo=bad))
    assert len(points) == 1
    branches = next(iter(points.values()))
    assert sorted(len(v) for v in branches.values()) == [2, 2]
    for entries in branches.values():
        assert all(i == 3 for _, _, i in entries)


def test_no_branch_point_when_all_runs_take_the_same_actions():
    convo = conversation(assistant("", KPI), RESULT, assistant("done"))
    assert branch_points(runs(True, False, True, convo=convo)) == {}


def test_runs_that_diverged_earlier_do_not_share_later_prefixes():
    a = conversation(assistant("", KPI), RESULT, assistant("", CALC))
    b = conversation(assistant("", SEARCH), RESULT, assistant("", CALC))
    points = branch_points(runs(True, convo=a) + runs(False, convo=b))
    assert len(points) == 1
    assert all(i == 1 for v in points.values() for entries in v.values() for _, _, i in entries)


def test_different_system_prompts_never_share_a_prefix():
    a = conversation(assistant("", KPI), system="one")
    b = conversation(assistant("", SEARCH), system="two")
    assert branch_points(runs(True, convo=a) + runs(False, convo=b)) == {}


def branches(*groups: list[bool]) -> dict:
    return {f"b{i}": [(p, None, 1) for p in g] for i, g in enumerate(groups)}


@pytest.mark.parametrize("groups,expected", [
    (([True, True, True], [False]), (1.0, 0.0)),
    (([True, True], [False, False]), (1.0, 0.0)),
    (([True, True, True, False], [False, False]), (0.75, 0.0)),
    (([True, True, True, True], [True, False, False, False], [False]), (1.0, 0.0)),
])
def test_pick_branches_accepts(groups, expected):
    better, worse, high, low = pick_branches(branches(*groups), min_runs=1, min_total=3, good=0.75, bad=0.25)
    assert (high, low) == expected
    assert all(p for p, _, _ in better) or high < 1
    assert not any(p for p, _, _ in worse) or low > 0


@pytest.mark.parametrize("groups,reason", [
    (([True], [False]), "too few runs on the two branches"),
    (([True, True],), "fewer than 2 branches with enough runs"),
    (([True, False], [False, False]), "branches too close in pass rate"),
    (([True, True, True], [True, False, False]), "branches too close in pass rate"),
])
def test_pick_branches_rejects(groups, reason):
    assert pick_branches(branches(*groups), min_runs=1, min_total=3, good=0.75, bad=0.25) == reason


def test_pick_branches_min_runs_per_branch():
    assert pick_branches(branches([True, True, True], [False]), min_runs=2, min_total=3, good=0.75, bad=0.25) == \
        "fewer than 2 branches with enough runs"


def test_render_completion_gives_exactly_the_new_step(tokenizer):
    context = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Q"},
               assistant("", KPI), RESULT]
    prompt = tokenizer.apply_chat_template(context, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    chosen = render_completion(tokenizer, context, None, prompt, assistant("", CALC))
    assert chosen.endswith("<|im_end|>")
    assert chosen.count("<|im_end|>") == 1
    assert "calculator" in chosen and "company_kpis" not in chosen
    assert render_completion(tokenizer, context, None, prompt + "X", assistant("", CALC)) is None


@pytest.mark.skipif(not (SFT_SAMPLE / "scores.jsonl").exists(), reason="SFT k=8 sample not present")
def test_end_to_end_on_two_sample_runs(tmp_path, tokenizer):
    out = tmp_path / "pairs.jsonl"
    result = subprocess.run([sys.executable, str(TRAINING / "build_rs_dpo.py"), str(SFT_SAMPLE), str(SFT_SAMPLE),
                             "--out", str(out)], capture_output=True, text=True, timeout=1800)
    assert result.returncode == 0, result.stderr[-2000:]
    pairs = [json.loads(line) for line in out.open()]
    assert len(pairs) >= 23, "merging a run with itself doubles the runs per branch, so pairs cannot drop"
    for p in pairs:
        assert {"prompt", "chosen", "rejected"} <= set(p)
        assert p["chosen"] != p["rejected"]
        assert p["chosen"].endswith("<|im_end|>") and p["rejected"].endswith("<|im_end|>")
        assert p["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        assert p["chosen_pass_rate"] >= 0.75 and p["rejected_pass_rate"] <= 0.25
        assert p["chosen_runs"] + p["rejected_runs"] >= 3
        assert len(tokenizer(p["prompt"]).input_ids) <= 12000
    assert max(sum(1 for q in pairs if q["task_id"] == t) for t in {p["task_id"] for p in pairs}) <= 8
    assert "prompt is not a prefix" not in result.stdout
