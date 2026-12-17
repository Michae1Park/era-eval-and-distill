import json
import os
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TASKS = ROOT / "eval" / "bench" / "testcases" / "tasks" / "test.jsonl"
sys.path.insert(0, str(ROOT / "eval" / "scoring"))


def decimals(value) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(str(value).replace(",", "").replace("$", "").replace("%", ""))
    except ValueError:
        return None
    shown = repr(number).rstrip("0").rstrip(".")
    places = len(shown.split(".")[1]) if "." in shown else 0
    return max(places, 1) if isinstance(value, float) or "." in str(value) else places


def accepting_rounded(original, is_percent):
    def matches(expected: dict, claim_value, claim_unit) -> bool:
        if original(expected, claim_value, claim_unit):
            return True
        places = decimals(claim_value)
        if places is None or not is_percent(expected.get("unit")):
            return False
        number = float(str(claim_value).replace(",", "").replace("$", "").replace("%", ""))
        return abs(abs(number) - abs(float(expected["value"]))) <= 0.5 * 10 ** -places + 1e-9
    return matches


@lru_cache(maxsize=None)
def tolerant_passes(label: str) -> dict[tuple[str, int], bool | None]:
    run = RESULTS / label / "test"
    config = json.loads((run / "run.json").read_text())["config"]
    os.environ.setdefault("ERA_COMPANIES", str((ROOT / config["agent_repo"]).resolve() / config["companies"]))
    import rules

    tasks = {t["id"]: t for t in map(json.loads, TASKS.open())}
    original = rules.matches
    rules.matches = accepting_rounded(original, rules._is_percent)
    try:
        passes = {}
        for line in (run / "traces.jsonl").open():
            record = json.loads(line)
            passes[(record["task_id"], record["sample"])] = rules.score(tasks[record["task_id"]], record)["pass"]
    finally:
        rules.matches = original
    return passes


def rounding_only_failures(label: str) -> set[tuple[str, int]]:
    run = RESULTS / label / "test"
    failed = {(r["task_id"], r["sample"]) for r in map(json.loads, (run / "failures.jsonl").open())}
    passes = tolerant_passes(label)
    return {key for key in failed if passes.get(key)}


def tolerant_pass_rate(label: str) -> float:
    scored = [v for v in tolerant_passes(label).values() if v is not None]
    return sum(bool(v) for v in scored) / len(scored)
