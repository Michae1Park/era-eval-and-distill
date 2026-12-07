import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TASKS = ROOT / "eval/bench/testcases/tasks"
WORKERS = 4
DIFFICULTIES = ("hard", "medium", "easy")


def teacher_runs(run: Path) -> dict[str, list[dict]]:
    by = defaultdict(list)
    for row in map(json.loads, (run / "scores.jsonl").open()):
        if row["pass"] is not None:
            by[row["task_id"]].append(row)
    return by


def difficulty(rows: list[dict], typical_calls: float) -> str:
    rate = sum(r["pass"] for r in rows) / len(rows)
    if rate < 0.5:
        return "hard"
    calls = statistics.mean(r["tool_calls"] for r in rows)
    return "medium" if rate < 1 or calls > typical_calls else "easy"


def spread(pool: list[dict], minutes: float, rng: random.Random, first: list[dict] = ()) -> list[dict]:
    cells = defaultdict(lambda: defaultdict(list))
    for t in sorted(pool, key=lambda t: t["id"]):
        cells[(t["mode"], t["category"])][t["difficulty"]].append(t)
    for by_level in cells.values():
        for queue in by_level.values():
            rng.shuffle(queue)
    picked = list(first)
    taken = {t["id"] for t in picked}
    budget = minutes * 60 * WORKERS - sum(t["seconds"] for t in picked)
    turn = 0
    by_mode = defaultdict(list)
    for key in sorted(cells):
        by_mode[key[0]].append(key)
    order = [key for rank in range(max(map(len, by_mode.values()))) for keys in by_mode.values() if rank < len(keys)
             for key in [keys[rank]]]
    while budget > 0 and any(q for c in cells.values() for q in c.values()):
        for key in order:
            level = next((DIFFICULTIES[(turn + i) % 3] for i in range(3) if cells[key][DIFFICULTIES[(turn + i) % 3]]), None)
            if level is None:
                continue
            t = cells[key][level].pop()
            if t["id"] in taken or t["seconds"] > budget:
                continue
            picked.append(t)
            taken.add(t["id"])
            budget -= t["seconds"]
        turn += 1
    return picked


def write(path: Path, tasks: list[dict]) -> None:
    with path.open("w") as f:
        f.write("id\tmode\tcategory\tdifficulty\tteacher_pass\tseconds\n")
        for t in sorted(tasks, key=lambda t: (t["mode"], t["category"], t["id"])):
            f.write(f"{t['id']}\t{t['mode']}\t{t['category']}\t{t['difficulty']}\t{t['teacher_pass']}\t{round(t['seconds'])}\n")
    minutes = sum(t["seconds"] for t in tasks) / WORKERS / 60
    print(f"{len(tasks)} tasks, ~{minutes:.0f} min at k=1 with {WORKERS} workers -> {path.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="scored teacher run on full dev, results/<label>/dev")
    ap.add_argument("--iteration-minutes", type=float, default=60)
    ap.add_argument("--quick-minutes", type=float, default=15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs = teacher_runs(Path(args.run))
    dev = [t for t in map(json.loads, (TASKS / "dev.jsonl").open()) if t["id"] in runs]
    typical = {m: statistics.median(r["tool_calls"] for t in dev if t["mode"] == m for r in runs[t["id"]])
               for m in {t["mode"] for t in dev}}
    pool = [{"id": t["id"], "mode": t["mode"], "category": t["category"],
             "difficulty": difficulty(runs[t["id"]], typical[t["mode"]]),
             "teacher_pass": f"{sum(r['pass'] for r in runs[t['id']])}/{len(runs[t['id']])}",
             "seconds": statistics.mean(r["seconds"] for r in runs[t["id"]])} for t in dev]

    quick = spread(pool, args.quick_minutes, random.Random(args.seed))
    iteration = spread(pool, args.iteration_minutes, random.Random(args.seed), quick)
    write(TASKS / "quick.tsv", quick)
    write(TASKS / "iteration.tsv", iteration)


if __name__ == "__main__":
    main()
