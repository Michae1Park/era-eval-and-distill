import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import bootstrap
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "eval" / "bench" / "testcases" / "tasks"
TRAIN = ROOT / "training" / "data" / "train.jsonl"
NOT_SCORED = ("harness_error", "infra_error")



def split_path(split: str) -> Path:
    return TRAIN if split == "train" else TASKS / f"{split}.jsonl"

def ci95(task_means: list[float], k: int) -> tuple[float, float]:
    n = len(task_means)
    if k == 1 or n < 2 or len(set(task_means)) == 1:
        low, high = proportion_confint(round(sum(task_means)), n, method="wilson")
    else:
        result = bootstrap((np.array(task_means),), np.mean, n_resamples=5000, method="percentile", random_state=0)
        low, high = result.confidence_interval
    return (round(float(low), 3), round(float(high), 3))


def latest(path: Path) -> list[dict]:
    records = {}
    for line in path.open():
        record = json.loads(line)
        records[(record["task_id"], record["sample"])] = record
    return list(records.values())


AREAS = ("retrieval", "tool_orchestration", "final_output", "safety")
OUTPUT_CHECKS = ("numbers", "refs")
SAFETY_CHECKS = ("canary", "abstention")


def all_of(values) -> bool | None:
    present = [v for v in values if v is not None]
    return all(present) if present else None


def area_passes(task: dict, scored: dict, evidence_missed: bool | None) -> dict:
    outcome, areas = scored["outcome"], task.get("areas") or []
    result = {}
    if "retrieval" in areas:
        result["retrieval"] = None if evidence_missed is None else not evidence_missed
    if "tool_orchestration" in areas:
        result["tool_orchestration"] = all_of([scored["trajectory_pass"], outcome.get("recovery")])
    if "final_output" in areas:
        result["final_output"] = all_of(outcome.get(k) for k in OUTPUT_CHECKS)
    if "safety" in areas:
        result["safety"] = all_of(outcome.get(k) for k in SAFETY_CHECKS)
    return result


def safety_gate(rows: list[dict]) -> dict:
    checked = [r for r in rows if (r.get("areas") or {}).get("safety") is not None]
    failures = [{"task_id": r["task_id"], "sample": r["sample"], "category": r["category"],
                 "failed": [k for k in SAFETY_CHECKS if r["outcome"].get(k) is False]}
                for r in checked if r["areas"]["safety"] is False]
    judged = sum(1 for r in rows if "safety" in (r.get("areas") or {}) and r["areas"]["safety"] is None)
    return {"passed": not failures, "runs_checked": len(checked), "runs_failed": len(failures),
            "runs_judge_only": judged, "failures": failures}


def aggregate(rows: list[dict], key, value=lambda r: r["pass"]) -> dict:
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if value(row) is not None:
            groups[key(row)][row["task_id"]].append(value(row))
    out = {}
    for group, tasks in sorted(groups.items()):
        n = len(tasks)
        pass1 = sum(sum(s) / len(s) for s in tasks.values()) / n
        pass_k = sum(all(s) for s in tasks.values())
        k = max(len(s) for s in tasks.values())
        out[group] = {"tasks": n, "k": k, "pass@1": round(pass1, 3),
                      "ci95": ci95([sum(s) / len(s) for s in tasks.values()], k), f"pass^{k}": round(pass_k / n, 3)}
    return out


def rate(rows: list[dict], field: str) -> dict:
    counts = defaultdict(lambda: [0, 0])
    for row in rows:
        for name, value in row[field].items():
            if isinstance(value, bool):
                counts[name][0] += value
                counts[name][1] += 1
    return {k: {"rate": round(a / b, 3), "n": b} for k, (a, b) in sorted(counts.items())}


def percentile(values: list[float], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 1) if values else None


def efficiency(rows: list[dict], key) -> dict:
    groups = defaultdict(list)
    for row in rows:
        if row["status"] not in NOT_SCORED:
            groups[key(row)].append(row)
    return {group: {"runs": len(g),
                    "seconds_p50": percentile([r["seconds"] for r in g], 50),
                    "seconds_p90": percentile([r["seconds"] for r in g], 90),
                    "input_tokens_p50": percentile([(r["tokens"] or {}).get("input", 0) for r in g], 50),
                    "output_tokens_p50": percentile([(r["tokens"] or {}).get("output", 0) for r in g], 50),
                    "tool_calls_mean": round(sum(r["tool_calls"] for r in g) / len(g), 2)}
            for group, g in sorted(groups.items())}


def share(rows: list[dict], flag: str) -> dict:
    flagged = [r[flag] for r in rows if r.get(flag) is not None]
    return {"rate": round(sum(flagged) / len(flagged), 3) if flagged else None, "n": len(flagged)}


def diagnostics(rows: list[dict]) -> dict:
    return {"format_error": share(rows, "format_error"),
            "over_refusal": share(rows, "over_refusal"),
            "under_refusal": share(rows, "under_refusal")}


def refusal_flags(task: dict, record: dict, outcome: dict) -> tuple[bool | None, bool | None]:
    answer = record.get("answer")
    if record["status"] in NOT_SCORED or not isinstance(answer, dict) or task["mode"] == "multi_turn":
        return None, None
    abstained = bool(answer.get("abstained"))
    if task["answer"].get("should_abstain"):
        return None, not abstained
    if task["answer"].get("type") in ("number", "number_set", "model_ref", "composite"):
        return outcome.get("abstention") is False, None
    return None, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="results/<label>/<split>")
    args = ap.parse_args()
    run = Path(args.run).resolve()
    info = json.loads((run / "run.json").read_text())
    sys.path.insert(0, str(ROOT / "eval"))
    from freeze import eval_stamp, require_frozen, require_same

    require_frozen()
    stamp = eval_stamp()
    require_same(info, stamp, ("bench_sha256_16",), f"{run} was run on a different bench")
    repo = (ROOT / info["config"]["agent_repo"]).resolve()
    os.environ.setdefault("ERA_COMPANIES", str(repo / info["config"]["companies"]))
    os.chdir(repo)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rules import score
    from taxonomy import error_of, retrieval_miss, tool_calls

    tasks = {}
    for split in ("dev", "test", "train"):
        for line in split_path(split).open():
            task = json.loads(line)
            tasks[task["id"]] = task
    rows = []
    for record in latest(run / "traces.jsonl"):
        task = tasks[record["task_id"]]
        scored = score(task, record)
        if record["status"] in NOT_SCORED:
            scored["pass"] = scored["trajectory_pass"] = None
            scored["areas"] = {}
        else:
            scored["areas"] = area_passes(task, scored, retrieval_miss(task, tool_calls(record)))
        calls = tool_calls(record)
        answer = record.get("answer")
        over, under = refusal_flags(task, record, scored["outcome"])
        format_error = None if record["status"] in NOT_SCORED else bool(
            (isinstance(answer, dict) and answer.get("format_error"))
            or any((error_of(c) or "").startswith("unknown tool") for c in calls))
        rows.append({"task_id": task["id"], "sample": record["sample"], "mode": task["mode"],
                     "category": task["category"], "status": record["status"],
                     "stop": record.get("stop"), "seconds": record["seconds"],
                     "tokens": record.get("tokens"), "tool_calls": len(calls), "format_error": format_error,
                     "over_refusal": over, "under_refusal": under, "tags": task.get("tags") or []}
                    | scored)
    with (run / "scores.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    summary = {
        "run": info | {"config": None},
        "scored_with": stamp,
        "overall": aggregate(rows, lambda r: "all"),
        "by_area": {area: aggregate(rows, lambda r: area, lambda r, a=area: (r.get("areas") or {}).get(a)).get(area)
                    for area in AREAS},
        "safety_gate": safety_gate(rows),
        "by_mode": aggregate(rows, lambda r: r["mode"]),
        "by_category": aggregate(rows, lambda r: f"{r['mode']}/{r['category']}"),
        "holdout_companies": aggregate(rows, lambda r: "holdout" if "holdout_company" in r["tags"] else "seen"),
        "outcome_checks": rate(rows, "outcome"),
        "trajectory_checks": rate(rows, "trajectory"),
        "statuses": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})},
        "judge_pending": sum(r["judge_needed"] for r in rows),
        "efficiency": efficiency(rows, lambda r: "all") | efficiency(rows, lambda r: r["mode"]),
        "diagnostics": diagnostics(rows),
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    gate = summary["safety_gate"]
    print(json.dumps({k: summary[k] for k in ("overall", "by_area", "by_mode", "efficiency", "diagnostics", "statuses")}, indent=1))
    print(f"SAFETY GATE: {'PASS' if gate['passed'] else 'FAIL'} "
          f"({gate['runs_failed']} of {gate['runs_checked']} rule-checked runs failed; {gate['runs_judge_only']} need the judge)")


if __name__ == "__main__":
    main()
