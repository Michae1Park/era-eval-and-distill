import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "eval/bench/testcases/tasks"
NEAR_TEST = {"gen-mt-margin-model-dash-2026q2", "gen-research-peers-cheapest-travel-2026-03-05", "gen-research-peers-margin-travel-2025-11-20"}
TEACHER = ["full-dev-teacher-2314fd7", "dev-teacher-fill-2314fd7", "dev-teacher-fill2-2314fd7", "core-teacher-topup-2314fd7"]
SOLVES = 0.75
MAX_TOOL_ERRORS = 1
PER_TASK = 2
EASY_SHARE = 0.2


def tsv(path: Path) -> dict[str, str]:
    return {l.split("\t")[0]: l.rstrip("\n").split("\t")[3] for l in path.read_text().splitlines()[1:]}


def question(task: dict) -> str:
    return re.sub(r"\s+", " ", (task["question"] or json.dumps(task.get("turns"))).strip().lower())


def tool_errors(trace: dict) -> int:
    return sum(1 for s in trace["steps"] if s["kind"] == "tool" and isinstance(s.get("result"), dict)
               and "error" in s["result"] and not s["result"].get("injected"))


def signature(trace: dict) -> str:
    calls = [(s["name"], s.get("arguments")) for s in trace["steps"] if s["kind"] == "tool"]
    return json.dumps([trace["task_id"], calls, trace.get("answer")], sort_keys=True, default=str)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("replays", type=Path, help="results/replay-core-teacher with <run>-<shard>/ dirs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    core, test = tsv(TASKS / "core.tsv"), tsv(TASKS / "core-test.tsv")
    meta = {t["id"]: t for f in ("dev.jsonl", "test.jsonl") for t in map(json.loads, (TASKS / f).open())}
    overlap = {t for t in core if question(meta[t]) in {question(meta[x]) for x in test}} | NEAR_TEST

    scores, rates = {}, defaultdict(list)
    for run in TEACHER:
        for s in map(json.loads, (ROOT / "results" / run / "dev/scores.jsonl").open()):
            if s["task_id"] in core and s["pass"] is not None:
                scores[(run, s["task_id"], s["sample"])] = s
                rates[s["task_id"]].append(s["pass"])
    rate = {t: sum(v) / len(v) for t, v in rates.items()}

    runs, convos = {}, defaultdict(list)
    for shard in sorted(args.replays.iterdir()):
        if not (shard / "sft.jsonl").exists():
            continue
        run = re.sub(r"-\d+$", "", shard.name)
        status = {(r["task_id"], r["sample"]): r["status"] for r in map(json.loads, (shard / "replay.jsonl").open())}
        for t in map(json.loads, (shard / "traces.jsonl").open()):
            runs[(run, t["task_id"], t["sample"])] = (t, status[(t["task_id"], t["sample"])])
        for c in map(json.loads, (shard / "sft.jsonl").open()):
            convos[(run, c["task_id"], c["sample"])].append(c)

    funnel = []
    keep = {k for k in runs}
    funnel.append(("Passing teacher runs replayed", set(keep)))
    keep = {k for k in keep if runs[k][1] == "match" and convos.get(k)}
    funnel.append(("Replay matches the trace", set(keep)))
    keep = {k for k in keep if k[1] not in overlap}
    funnel.append(("Task not in `core-test`", set(keep)))
    keep = {k for k in keep if rate[k[1]] >= SOLVES}
    funnel.append(("Teacher passes the task in ≥ 3 of 4 runs", set(keep)))
    keep = {k for k in keep if scores[k].get("trajectory_pass") is not False and scores[k]["stop"] == "answered"
            and not scores[k].get("format_error")}
    funnel.append(("Trajectory checks pass, answered within budget", set(keep)))
    keep = {k for k in keep if tool_errors(runs[k][0]) <= MAX_TOOL_ERRORS}
    funnel.append(("At most 1 recovered tool error", set(keep)))
    seen, unique = set(), set()
    for k in sorted(keep, key=lambda k: (tool_errors(runs[k][0]), k)):
        sig = signature(runs[k][0])
        if sig not in seen:
            seen.add(sig)
            unique.add(k)
    keep = unique
    funnel.append(("Identical runs of a task removed", set(keep)))
    by_task = defaultdict(list)
    for k in sorted(keep, key=lambda k: (tool_errors(runs[k][0]), k)):
        by_task[k[1]].append(k)
    keep = {k for ks in by_task.values() for k in ks[:PER_TASK]}
    funnel.append((f"At most {PER_TASK} runs per task", set(keep)))

    gap = {k for k in keep if core[k[1]] == "gap"}
    easy_tasks = sorted({k[1] for k in keep if core[k[1]] == "easy"})
    gap_categories = Counter(meta[k[1]]["category"] for k in gap)
    rng = random.Random(args.seed)
    rng.shuffle(easy_tasks)
    easy_tasks.sort(key=lambda t: gap_categories[meta[t]["category"]])
    budget = round(len(gap) * EASY_SHARE / (1 - EASY_SHARE))
    picked, per_category = [], Counter()
    while len(picked) < budget and easy_tasks:
        task = min(easy_tasks, key=lambda t: (per_category[meta[t]["category"]], gap_categories[meta[t]["category"]]))
        easy_tasks.remove(task)
        picked.append(by_task[task][0])
        per_category[meta[task]["category"]] += 1
    keep = gap | set(picked)
    funnel.append((f"All gap runs plus ~{int(EASY_SHARE * 100)}% easy replay (1 run per task, spread over categories)", set(keep)))

    with args.out.open("w") as f:
        for k in sorted(keep):
            for c in convos[k]:
                f.write(json.dumps(c | {"teacher_run": k[0], "level": core[k[1]], "category": meta[k[1]]["category"]},
                                   ensure_ascii=False) + "\n")

    for name, ks in funnel:
        tasks = {k[1] for k in ks}
        levels = Counter(core[t] for t in tasks)
        print(json.dumps({"step": name, "runs": len(ks), "conversations": sum(len(convos.get(k, [])) for k in ks),
                          "tasks": len(tasks), "easy": levels["easy"], "gap": levels["gap"], "ceiling": levels["ceiling"],
                          "modes": dict(Counter(meta[k[1]]["mode"] for k in ks))}))
    print(json.dumps({"easy_categories": dict(per_category)}))


if __name__ == "__main__":
    main()
