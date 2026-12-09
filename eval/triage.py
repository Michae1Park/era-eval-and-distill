import argparse
import json
from collections import Counter
from pathlib import Path

RESULT_CHARS = 16000
MAX_CALLS = 20
OUTPUT_LIMIT = 15900
AGENT_SIDE_ERRORS = {"calculation_error", "bad_arguments", "repeated_call", "unparseable_call", "budget_exhausted", "bad_answer", "answer_review"}


def steps_of(run: dict) -> list[dict]:
    return run.get("steps") or []


def tool_steps(run: dict) -> list[dict]:
    return [s for s in steps_of(run) if s.get("kind") == "tool" and s.get("name") != "answer"]


def result_of(step: dict):
    result = step.get("result")
    if isinstance(result, str):
        try:
            return json.loads(result)
        except ValueError:
            return result
    return result


def error_code(result) -> str | None:
    if isinstance(result, dict) and isinstance(result.get("error"), dict):
        return result["error"].get("code")
    if isinstance(result, dict) and isinstance(result.get("error"), str):
        return "error"
    return None


def triage(run: dict) -> dict:
    found = {"infra": [], "harness": [], "tool": []}
    status, stop, error = run.get("status", "ok"), run.get("stop", ""), str(run.get("error") or "")
    if status not in ("ok",) or "InternalServerError" in error or "Connection" in error or "Timeout" in error:
        found["infra"].append(f"status {status}: {error[:120]}")
    calls = tool_steps(run)
    answer = run.get("answer") if isinstance(run.get("answer"), dict) else {}
    if stop == "budget" and len(calls) < MAX_CALLS:
        found["harness"].append(f"forced answer after {len(calls)} calls (context or turns, not the call budget)")
    if answer.get("format_error") or stop in ("unparsed", "truncated"):
        found["harness"].append(f"answer lost or unparsed (stop {stop})")
    if not (answer.get("answer") or answer.get("view")) and status == "ok":
        found["harness"].append("empty answer")
    cuts = sum(s.get("kind") == "model" and s.get("output_tokens", 0) >= OUTPUT_LIMIT for s in steps_of(run))
    if cuts:
        found["harness"].append(f"{cuts} turn(s) cut off by the output limit")
    for s in calls:
        result = result_of(s)
        size = len(json.dumps(result, default=str)) if result is not None else 0
        if (isinstance(result, dict) and "_cut" in result) or size > RESULT_CHARS:
            found["harness"].append(f"{s['name']} result cut for the model ({size} chars)")
        code = error_code(result)
        if code and code not in AGENT_SIDE_ERRORS:
            message = json.dumps(result.get("error"), default=str)[:140]
            found["tool"].append(f"{s['name']} {code}: {message}")
    bucket = next((b for b in ("infra", "harness", "tool") if found[b]), "clean")
    return {"bucket": bucket, "calls": len(calls)} | {k: v for k, v in found.items() if v}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def key(run: dict) -> str:
    return run.get("task_id") or f"{run.get('ticker')} {run.get('target')}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Label each run infra / harness / tool / clean before reading scores")
    ap.add_argument("traces", type=Path, nargs="+")
    args = ap.parse_args()
    for path in args.traces:
        runs = load(path)
        rows = [(key(r), triage(r)) for r in runs]
        counts = Counter(t["bucket"] for _, t in rows)
        calls = sorted(t["calls"] for _, t in rows)
        print(f"{path}: {len(rows)} runs, {dict(counts)}, median tool calls {calls[len(calls) // 2] if calls else 0}")
        for name, t in rows:
            if t["bucket"] != "clean":
                details = "; ".join(x for b in ("infra", "harness", "tool") for x in t.get(b, []))
                print(f"  {t['bucket']:<8} {name}: {details}")


if __name__ == "__main__":
    main()
