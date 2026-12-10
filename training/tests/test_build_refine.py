import json
import subprocess
import sys
from collections import Counter, defaultdict

import pytest
from conftest import TRAINING

from build_refine import kind

FIXES = TRAINING / "data" / "dpo-core-k8-filtered.jsonl"
REPLAY = TRAINING / "data" / "sft-core.jsonl"
REFINE = TRAINING / "data" / "refine-core-k8.jsonl"
GENERATION_PROMPT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def call(name: str) -> str:
    return f"<tool_call>\n<function={name}>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call><|im_end|>"


def pair(task: str, chosen: str, rejected: str, reason: str = "r") -> dict:
    return {"prompt": f"P-{task}", "chosen": chosen, "rejected": rejected, "task_id": task, "sample": 0,
            "mode": "ask", "reason": reason}


def run_builder(tmp_path, pairs: list[dict], *extra: str) -> list[dict]:
    src = tmp_path / "fixes.jsonl"
    src.write_text("".join(json.dumps(p) + "\n" for p in pairs))
    out = tmp_path / "out.jsonl"
    subprocess.run([sys.executable, str(TRAINING / "build_refine.py"), str(src), "--out", str(out), *extra],
                   check=True, capture_output=True)
    return [json.loads(line) for line in out.open()]


def test_kind():
    assert kind(call("answer")) == "answer"
    assert kind(call("financials")) == "call"
    assert kind(call("financials") + call("answer")) == "answer"
    assert kind("plain text<|im_end|>") == "text"


def test_drops_fixes_that_replace_an_answer_with_a_call(tmp_path):
    rows = run_builder(tmp_path, [pair("a", call("search_filings"), call("answer")),
                                  pair("b", call("answer"), call("answer")),
                                  pair("c", call("calculator"), call("calculator")),
                                  pair("d", call("answer"), call("financials"))])
    assert sorted(r["task_id"] for r in rows) == ["b", "c", "d"]
    for r in rows:
        assert set(r) >= {"prompt", "completion", "task_id", "kind", "source"}
        assert r["source"] == "teacher_fix"
        assert r["prompt"] == f"P-{r['task_id']}"


def test_completion_is_the_chosen_step(tmp_path):
    rows = run_builder(tmp_path, [pair("b", call("answer") + "X", call("answer"))])
    assert rows[0]["completion"] == call("answer") + "X"


def test_per_task_cap(tmp_path):
    rows = run_builder(tmp_path, [pair("a", call("calculator"), call("calculator")) for _ in range(5)]
                       + [pair("b", call("calculator"), call("calculator"))], "--per-task", "2")
    assert Counter(r["task_id"] for r in rows) == {"a": 2, "b": 1}


def test_replay_rows_pass_through(tmp_path):
    replay = tmp_path / "replay.jsonl"
    replay.write_text(json.dumps({"task_id": "z", "messages": [{"role": "user", "content": "q"}], "tools": []}) + "\n")
    rows = run_builder(tmp_path, [pair("a", call("calculator"), call("calculator"))], "--replay", str(replay))
    sources = Counter(r["source"] for r in rows)
    assert sources == {"teacher_fix": 1, "replay": 1}
    assert next(r for r in rows if r["source"] == "replay")["messages"][0]["content"] == "q"


@pytest.mark.skipif(not REFINE.exists(), reason="refinement data not built")
def test_built_refinement_data_invariants():
    rows = [json.loads(line) for line in REFINE.open()]
    fixes = [r for r in rows if r["source"] == "teacher_fix"]
    replay = [r for r in rows if r["source"] == "replay"]
    assert len(replay) == sum(1 for _ in REPLAY.open())
    assert max(Counter(r["task_id"] for r in fixes).values()) <= 16
    for r in fixes:
        assert r["prompt"].endswith(GENERATION_PROMPT)
        assert r["completion"].endswith("<|im_end|>")
        assert r["completion"].count("<|im_end|>") == 1
        assert "<think>" not in r["completion"]
    for r in replay:
        assert "messages" in r and "completion" not in r


@pytest.mark.skipif(not (FIXES.exists() and REPLAY.exists() and REFINE.exists()), reason="inputs missing")
def test_rebuild_is_deterministic(tmp_path):
    out = tmp_path / "refine.jsonl"
    subprocess.run([sys.executable, str(TRAINING / "build_refine.py"), str(FIXES), "--replay", str(REPLAY),
                    "--out", str(out)], check=True, capture_output=True)
    assert out.read_text() == REFINE.read_text()


@pytest.mark.skipif(not (FIXES.exists() and REFINE.exists()), reason="inputs missing")
def test_no_answer_replaced_by_call_in_built_data():
    fixes = defaultdict(list)
    for p in map(json.loads, FIXES.open()):
        fixes[(p["task_id"], p["prompt"], p["chosen"])].append(p)
    for r in map(json.loads, REFINE.open()):
        if r["source"] != "teacher_fix":
            continue
        sources = fixes[(r["task_id"], r["prompt"], r["completion"])]
        assert sources
        assert any(not (kind(s["rejected"]) == "answer" and kind(s["chosen"]) != "answer") for s in sources)
