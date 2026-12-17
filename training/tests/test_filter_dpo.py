import json
import subprocess
import sys

from conftest import TRAINING

from filter_dpo import calls, drops_arguments


def step(name: str, **params) -> str:
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call><|im_end|>"


def test_calls_parses_name_and_parameters():
    assert calls(step("company_kpis", company="BKNG", metric="room_nights")) == [
        ("company_kpis", {"company": "BKNG", "metric": "room_nights"})]
    assert calls("no call<|im_end|>") == []


def test_dropping_an_argument_is_flagged():
    assert drops_arguments({"chosen": step("company_kpis", company="BKNG"),
                            "rejected": step("company_kpis", company="BKNG", metric="room_nights")})


def test_real_fixes_are_kept():
    keep = [
        ({"chosen": step("company_kpis", company="BKNG", metric="gross_bookings"),
          "rejected": step("company_kpis", company="BKNG", metric="room_nights")}),
        ({"chosen": step("calculator", op="ratio"), "rejected": step("company_kpis", company="BKNG")}),
        ({"chosen": step("company_kpis", company="BKNG", metric="m", periods="[1]"),
          "rejected": step("company_kpis", company="BKNG", metric="m")}),
        ({"chosen": "text answer<|im_end|>", "rejected": step("company_kpis", company="BKNG")}),
        ({"chosen": step("a", x="1") + step("b", y="2"), "rejected": step("a", x="1", z="3")}),
    ]
    for p in keep:
        assert not drops_arguments(p)


def test_identical_call_is_not_flagged_as_dropping():
    same = step("company_kpis", company="BKNG")
    assert not drops_arguments({"chosen": same, "rejected": same})


def test_cli_writes_only_kept_pairs(tmp_path):
    pairs = [{"task_id": "t1", "chosen": step("k", a="1"), "rejected": step("k", a="1", b="2")},
             {"task_id": "t2", "chosen": step("k", a="2"), "rejected": step("k", a="1")}]
    src, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    src.write_text("".join(json.dumps(p) + "\n" for p in pairs))
    subprocess.run([sys.executable, str(TRAINING / "filter_dpo.py"), str(src), "--out", str(out)],
                   check=True, capture_output=True)
    assert [json.loads(line)["task_id"] for line in out.open()] == ["t2"]
