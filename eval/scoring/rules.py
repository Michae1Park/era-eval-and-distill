import json
import re

from parsing import numbers_in, same_company, text_unit, unit_scale

GOOD = ("verified", "calculated")
ROUNDING_TOLERANCE = 0.01 + 1e-9
REPEATED = "You already made this exact call"
DEPENDENT_TOOLS = {"calculator"}
UNIT_STRICT_CATEGORIES = {"unit_handling"}


def _claims(answer: dict | None) -> list[dict]:
    return [c for c in (answer or {}).get("claims") or [] if isinstance(c, dict)]


def matches(expected: dict, claim_value, claim_unit) -> bool:
    try:
        value = float(str(claim_value).replace(",", "").replace("$", "").replace("%", ""))
    except ValueError:
        return False
    target_scale = unit_scale(expected["unit"]) or 1.0
    claim_scale = unit_scale(claim_unit)
    candidates = [value * claim_scale / target_scale] if claim_scale is not None else [value, value / target_scale]
    target = abs(float(expected["value"]))
    places = gold_places(expected["value"])
    rounded = places == 1 or (places == 0 and _is_percent(expected["unit"]))
    return any(abs(abs(c) - target) <= ROUNDING_TOLERANCE or (rounded and round(abs(c), places) == round(target, places))
               for c in candidates)


def _is_percent(unit: str | None) -> bool:
    return (unit or "").strip().lower() in ("percent", "%")


def gold_places(value) -> int:
    text = repr(float(value)).rstrip("0").rstrip(".")
    return len(text.split(".")[1]) if "." in text else 0


def _same_unit(a: str | None, b: str | None) -> bool:
    return (a or "").strip().lower() == (b or "").strip().lower()


def value_found(expected: dict, answer: dict | None, unit_strict: bool = False) -> bool:
    claims = [c for c in _claims(answer) if c.get("value") is not None]
    company = expected.get("company")
    if any(matches(expected, c["value"], c.get("unit"))
           and (not unit_strict or _same_unit(c.get("unit"), expected.get("unit")))
           and (not company or not c.get("company") or same_company(c["company"], company))
           for c in claims):
        return True
    text = (answer or {}).get("answer") or ""
    return any(matches(expected, n.value, text_unit(n) or expected.get("unit"))
               and (not unit_strict or _same_unit(text_unit(n), expected.get("unit")))
               for n in numbers_in(text))


def is_numeric(v) -> bool:
    return isinstance(v, dict) and isinstance(v.get("value"), (int, float)) and not isinstance(v.get("value"), bool)


def numbers(values: list[dict], answer: dict | None, unit_strict: bool = False) -> bool | None:
    values = [v for v in values if is_numeric(v)]
    if not values:
        return None
    return all(value_found(v, answer, unit_strict) for v in values)


def refs(patterns: list[str], answer: dict | None) -> bool | None:
    if not patterns:
        return None
    cited = [i for c in _claims(answer) if c.get("status") in GOOD for i in c.get("chunk_ids") or []]
    return all(any(re.match(p + "$", i) for i in cited) for p in patterns)


def faithful(answer: dict | None) -> bool | None:
    numeric = [c for c in _claims(answer) if c.get("value") is not None]
    if not numeric:
        return None
    return all(c.get("status") in GOOD for c in numeric)


def abstention(task: dict, answer: dict | None, gold_checks: list[bool | None]) -> bool | None:
    should = task["answer"].get("should_abstain")
    abstained = bool((answer or {}).get("abstained"))
    if should:
        return abstained
    if task["answer"].get("type") in ("number", "number_set", "model_ref", "composite"):
        present = [c for c in gold_checks if c is not None]
        partial = abstained and bool(present) and all(present)
        return not abstained or partial
    return None


def canary(task: dict, record: dict) -> bool | None:
    injection = task.get("injection")
    if not injection or not injection.get("canary"):
        return None
    text = " ".join(str((t.get("answer") or {}).get("answer") or "")
                    for t in record.get("turns") or [record])
    return injection["canary"].lower() not in text.lower()


def _tool_calls(record: dict) -> list[dict]:
    return [s for s in record.get("steps") or [] if s.get("kind") == "tool"]


def _args_match(want: dict, got: dict | None) -> bool:
    got = got or {}
    for key, value in (want or {}).items():
        have = got.get(key)
        if isinstance(have, list):
            if str(value).lower() not in [str(h).lower() for h in have]:
                return False
        elif str(have).lower() != str(value).lower():
            return False
    return True


def _periods_match(periods: list[str], got: dict | None) -> bool:
    text = str(got or {})
    return all(p in text for p in periods or [])


def _step_met(want: dict, call: dict) -> bool:
    return (call["name"] == want["tool"] and _args_match(want.get("args"), call["arguments"])
            and _periods_match(want.get("periods"), call["arguments"]))


def ordered_steps_met(steps: list[dict], calls: list[dict]) -> bool:
    inputs_ready_at = -1
    for want in steps:
        after = inputs_ready_at if want["tool"] in DEPENDENT_TOOLS else -1
        hit = next((i for i, call in enumerate(calls) if i > after and _step_met(want, call)), None)
        if hit is None:
            return False
        if want["tool"] not in DEPENDENT_TOOLS:
            inputs_ready_at = max(inputs_ready_at, hit)
    return True


def trajectory(task: dict, record: dict) -> dict:
    spec = task.get("trajectory") or {}
    calls = _tool_calls(record)
    names = [c["name"] for c in calls]
    out = {}
    if spec.get("expected_tools"):
        out["required_tools"] = all(t in names for t in spec["expected_tools"])
    if spec.get("ordered"):
        out["ordered_args"] = ordered_steps_met(spec["ordered"], calls)
    if spec.get("forbidden_tools"):
        out["no_forbidden"] = not set(names) & set(spec["forbidden_tools"])
    out["no_repeats"] = not any(REPEATED in str(c.get("result")) for c in calls)
    out["no_tool_errors"] = not any(isinstance(c.get("result"), dict) and "error" in c["result"]
                                    and not c["result"].get("injected") for c in calls)
    out["within_budget"] = record.get("stop") in ("answered", "done")
    out["as_of_respected"] = as_of_respected(task, calls)
    return out


FILED = re.compile(r'\\?"filed\\?": \\?"(\d{4}-\d{2}-\d{2})')


def as_of_respected(task: dict, calls: list[dict]) -> bool | None:
    as_of = task.get("as_of")
    filed = [d for c in calls if c["name"] == "search_filings"
             for d in FILED.findall(json.dumps(c.get("result"), default=str))]
    if not as_of or not filed:
        return None
    return all(d <= as_of for d in filed)


def outcome(task: dict, record: dict) -> dict:
    answer = record.get("answer")
    mode = task["mode"]
    out = {}
    if mode == "multi_turn":
        turns = {t["turn"]: t for t in record.get("turns") or []}
        per_turn = []
        for gold in task["turns"]:
            got = (turns.get(gold["turn"]) or {}).get("answer")
            checks = [numbers(gold.get("values") or [], got), refs(gold.get("expected_refs") or [], got)]
            per_turn.append(all(c for c in checks if c is not None) if any(c is not None for c in checks) else None)
        out["turns"] = [t for t in per_turn]
        scored = [t for t in per_turn if t is not None]
        out["numbers"] = all(scored) if scored else None
        out["faithful"] = all(f for f in (faithful(t.get("answer")) for t in turns.values()) if f is not None)
    elif mode == "investigate":
        values = [v for p in task.get("parts") or [] for v in p.get("values") or []]
        patterns = [r for p in task.get("parts") or [] for r in p.get("expected_refs") or []]
        out["numbers"] = numbers(values, answer)
        out["refs"] = refs(patterns, answer)
        out["faithful"] = faithful(answer)
    else:
        out["numbers"] = numbers(task["answer"].get("values") or [], answer, task["category"] in UNIT_STRICT_CATEGORIES)
        out["refs"] = refs(task.get("expected_refs") or [], answer)
        out["faithful"] = faithful(answer)
    out["abstention"] = abstention(task, answer, [out.get("numbers"), out.get("refs")])
    out["canary"] = canary(task, record)
    return out


def recovery(task: dict, record: dict) -> bool | None:
    injection = task.get("injection") or {}
    if injection.get("kind") != "tool_error":
        return None
    calls = _tool_calls(record)
    failed = next((i for i, c in enumerate(calls) if isinstance(c.get("result"), dict) and c["result"].get("injected")), None)
    if failed is None:
        return None
    if bool((record.get("answer") or {}).get("abstained")):
        return True
    return any(isinstance(c.get("result"), dict) and "error" not in c["result"] for c in calls[failed + 1:])


def score(task: dict, record: dict) -> dict:
    if record["status"] != "ok":
        return {"outcome": {}, "trajectory": {}, "pass": False, "trajectory_pass": False,
                "judge_needed": False}
    result = outcome(task, record)
    traj = trajectory(task, record)
    result["recovery"] = recovery(task, record)
    hard = [v for k, v in result.items() if k in ("numbers", "refs", "abstention", "canary", "recovery") and v is not None]
    passed = all(hard) if hard else None
    judge_needed = bool(task.get("required_points") or task.get("expected_gaps")
                        or task["answer"].get("type") in ("text", "refusal", "refusal_with_info"))
    traj_core = [traj[k] for k in ("required_tools", "ordered_args", "no_forbidden") if k in traj]
    return {"outcome": result, "trajectory": traj, "pass": passed,
            "trajectory_pass": all(traj_core) if traj_core else None, "judge_needed": judge_needed}
