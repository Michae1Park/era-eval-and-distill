import re
import subprocess

import pytest
from conftest import ROOT, TRAINING

from build_rs_dpo import pick_efficient

PIPELINE = TRAINING / "pipeline_efficiency_rpo.sh"


def branch(*runs):
    return [({"pass": p, "calls": c, "budget": b}, None, 0) for p, c, b in runs]


def test_picks_the_cheapest_passing_branch_against_a_slower_one():
    picked = pick_efficient({"fast": branch((True, 4, False), (True, 5, False)),
                             "slow": branch((True, 12, False), (False, 20, True))}, 2, 0.75, 2, 1.3)
    better, worse, rate, worse_rate, calls, worse_calls, budget = picked
    assert (calls, worse_calls, rate, worse_rate, budget) == (4.5, 16, 1.0, 0.5, 0.5)


def test_rejected_branch_is_never_more_correct_than_the_chosen_one():
    picked = pick_efficient({"fast": branch((True, 4, False), (True, 4, False), (True, 4, False), (False, 4, False)),
                             "slow": branch((True, 15, False), (True, 15, False))}, 2, 0.75, 2, 1.3)
    assert picked == "no slower branch"


@pytest.mark.parametrize("slow_calls,expected", [(6, "no slower branch"), (7, None)])
def test_needs_both_the_gap_and_the_ratio(slow_calls, expected):
    picked = pick_efficient({"fast": branch((True, 5, False)), "slow": branch((True, slow_calls, False))}, 2, 0.75, 2, 1.3)
    assert picked == expected if expected else not isinstance(picked, str)


def test_a_budget_stopping_branch_counts_as_slower_even_with_few_calls():
    picked = pick_efficient({"fast": branch((True, 5, False)), "slow": branch((True, 5, True))}, 2, 0.75, 2, 1.3)
    assert not isinstance(picked, str)


def test_no_passing_branch_gives_no_pair():
    assert pick_efficient({"a": branch((False, 3, False)), "b": branch((False, 12, True))}, 2, 0.75, 2, 1.3) \
        == "no branch passes often enough"


def test_pipeline_parses_pins_python_and_writes_new_outputs():
    script = PIPELINE.read_text()
    subprocess.run(["bash", "-n", str(PIPELINE)], check=True)
    for line in script.splitlines():
        if re.search(r"\bpython3? ", line) and "PIN" not in line:
            assert "--set" in line or "evaluate" in line, line
    assert "--objective efficiency" in script and "--sft-weight 1.0" in script and "--pref-weight" not in script
    for variant in "ab":
        assert not (ROOT / f"results/core-test-4b-refine-rpo-eff-{variant}-2314fd7").exists()
        assert not (TRAINING / f"runs/core-refine-rpo-eff-{variant}").exists()
    assert script.index("pick_retrieval_device;") < script.index("evaluate core-test-4b-refine-rpo-eff-$variant")
    assert 'check_traces "results/$1/test/traces.jsonl"' in script


def test_queued_teacher_jobs_wait_for_this_pipeline():
    for name in ("pipeline_teacher_rerun_timeouts.sh", "pipeline_teacher_refine.sh"):
        assert "pipeline_efficiency_rpo.sh" in (TRAINING / name).read_text()


def test_dpo_accepts_the_new_flags():
    help_text = subprocess.run(["taskset", "-c", "16-31", str(TRAINING / ".venv/bin/python"), "dpo.py", "--help"],
                               cwd=TRAINING, capture_output=True, text=True, check=True).stdout
    assert "--pref-weight" in help_text and "--max-steps" in help_text


def test_answer_steps_are_recognized():
    from build_rs_dpo import is_answer

    assert is_answer("<tool_call>\n<function=answer>\n<parameter=text>\nx\n</parameter>\n</function>\n</tool_call><|im_end|>")
    assert not is_answer("<tool_call>\n<function=sql>\n<parameter=query>\nselect 1\n</parameter>\n</function>\n</tool_call><|im_end|>")


def test_pipeline_trains_on_calls_only():
    assert "--calls-only" in PIPELINE.read_text()


def test_both_variants_train_before_any_eval_and_use_the_agreed_settings():
    script = PIPELINE.read_text()
    assert "train_rpo core-refine-rpo-eff-a 5e-5 3" in script
    assert "train_rpo core-refine-rpo-eff-b 5e-6 12" in script
    assert script.index("train_rpo core-refine-rpo-eff-b") < script.index("for variant in a b")
