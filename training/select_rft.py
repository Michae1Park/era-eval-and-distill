import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from select_sft import NEAR_TEST, TASKS, question, signature, tool_errors, tsv

MAX_TOOL_ERRORS = 1
PER_TASK = 2
SOLVED = 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="results/<label>/dev of the student, scored")
    ap.add_argument("convos", type=Path, help="build_sft.py output for the same run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--include-solved", action="store_true", help="keep tasks the student passes in every run")
    args = ap.parse_args()

    core, test = tsv(TASKS / "core.tsv"), tsv(TASKS / "core-test.tsv")
    meta = {t["id"]: t for f in ("dev.jsonl", "test.jsonl") for t in map(json.loads, (TASKS / f).open())}
    overlap = {t for t in core if question(meta[t]) in {question(meta[x]) for x in test}} | NEAR_TEST

    scores = {(s["task_id"], s["sample"]): s for s in map(json.loads, (args.run / "scores.jsonl").open())}
    traces = {(t["task_id"], t["sample"]): t for t in map(json.loads, (args.run / "traces.jsonl").open())}
    rates = defaultdict(list)
    for (task, _), s in scores.items():
        if s["pass"] is not None:
            rates[task].append(s["pass"])
    rate = {t: sum(v) / len(v) for t, v in rates.items()}
    convos = defaultdict(list)
    for c in map(json.loads, args.convos.open()):
        convos[(c["task_id"], c["sample"])].append(c)

    funnel = []
    keep = set(convos)
    funnel.append(("Passing runs with conversations", set(keep)))
    keep = {k for k in keep if k[0] in core and k[0] not in overlap}
    funnel.append(("Task in `core`, not overlapping `core-test`", set(keep)))
    if not args.include_solved:
        keep = {k for k in keep if rate[k[0]] < SOLVED}
        funnel.append(("Task not already solved in every run", set(keep)))
    keep = {k for k in keep if scores[k].get("trajectory_pass") is not False and scores[k]["stop"] == "answered"
            and not scores[k].get("format_error")}
    funnel.append(("Trajectory checks pass, answered within budget", set(keep)))
    keep = {k for k in keep if tool_errors(traces[k]) <= MAX_TOOL_ERRORS}
    funnel.append((f"At most {MAX_TOOL_ERRORS} recovered tool error", set(keep)))
    seen, by_task = set(), defaultdict(list)
    for k in sorted(keep, key=lambda k: (tool_errors(traces[k]), k)):
        sig = signature(traces[k])
        if sig not in seen:
            seen.add(sig)
            by_task[k[0]].append(k)
    funnel.append(("Identical runs of a task removed", {k for ks in by_task.values() for k in ks}))
    keep = {k for ks in by_task.values() for k in ks[:PER_TASK]}
    funnel.append((f"At most {PER_TASK} runs per task", set(keep)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for k in sorted(keep):
            for c in convos[k]:
                f.write(json.dumps(c | {"level": core[k[0]], "category": meta[k[0]]["category"],
                                        "student_pass_rate": round(rate[k[0]], 3)}, ensure_ascii=False) + "\n")

    for name, ks in funnel:
        print(json.dumps({"step": name, "runs": len(ks), "conversations": sum(len(convos[k]) for k in ks),
                          "tasks": len({k[0] for k in ks}), "modes": dict(Counter(meta[k[0]]["mode"] for k in ks))}))


if __name__ == "__main__":
    main()
