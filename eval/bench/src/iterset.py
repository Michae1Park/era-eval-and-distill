import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TASKS = ROOT / "eval/bench/testcases/tasks"
WORKERS = 4
HARD_LEVELS = ("hard", "medium")
EASY_SHARE = 0.3
MODE_SHARE = {"investigate": 0.25}
RULE_SCORED_TYPES = ("number", "number_set", "model_ref", "composite")


def rule_scored(t: dict) -> bool:
    injection = t.get("injection") or {}
    values = list(t["answer"].get("values") or []) + [v for p in t.get("parts") or [] for v in p.get("values") or []]
    values += [v for turn in t.get("turns") or [] for v in turn.get("values") or []]
    refs = list(t.get("expected_refs") or []) + [r for turn in t.get("turns") or [] for r in turn.get("expected_refs") or []]
    return bool(any(isinstance(v, dict) and isinstance(v.get("value"), (int, float)) for v in values) or refs
                or t["answer"].get("should_abstain") or injection.get("canary") or injection.get("kind") == "tool_error"
                or t["answer"].get("type") in RULE_SCORED_TYPES)


def seconds_by_task(run: Path) -> dict[str, float]:
    by = defaultdict(list)
    for r in map(json.loads, (run / "traces.jsonl").open()):
        if r["status"] == "ok":
            by[r["task_id"]].append(r["seconds"])
    return {k: statistics.mean(v) for k, v in by.items()}


def estimate_seconds(dev: list[dict], current: Path, reference: Path) -> dict[str, float]:
    now, ref = seconds_by_task(current), seconds_by_task(reference)
    shared = [k for k in now if k in ref]
    slowdown = statistics.median(now[k] / ref[k] for k in shared) if shared else 1.0
    scaled = {k: v * slowdown for k, v in ref.items()} | now
    by_mode = defaultdict(list)
    for t in dev:
        if t["id"] in scaled:
            by_mode[t["mode"]].append(scaled[t["id"]])
    return {t["id"]: scaled.get(t["id"], statistics.median(by_mode[t["mode"]])) for t in dev}


def outcomes(run: Path) -> dict[str, list[bool]]:
    by = defaultdict(list)
    for r in map(json.loads, (run / "scores.jsonl").open()):
        if r["pass"] is not None:
            by[r["task_id"]].append(r["pass"])
    return by


def difficulty_by_task(reference: Path, current: list[Path]) -> dict[str, str]:
    by = outcomes(reference)
    recent = defaultdict(list)
    for run in current:
        for task, passes in outcomes(run).items():
            recent[task] += passes
    by |= recent
    return {k: "easy" if all(v) else "hard" if not any(v) else "medium" for k, v in by.items()}


def pick(pool: list[dict], minutes: float, rng: random.Random) -> list[dict]:
    cells = defaultdict(lambda: defaultdict(list))
    for t in sorted(pool, key=lambda t: t["id"]):
        cells[(t["mode"], t["category"])][t["difficulty"]].append(t)
    for by_level in cells.values():
        typical = statistics.median(t["seconds"] for q in by_level.values() for t in q)
        for level in list(by_level):
            cap = max(typical * (1 if level == "easy" else 2), min(x["seconds"] for q in by_level.values() for x in q))
            by_level[level] = [t for t in by_level[level] if t["seconds"] <= cap]
            rng.shuffle(by_level[level])
    by_mode = defaultdict(list)
    for key in sorted(cells, key=lambda k: min(t["seconds"] for q in cells[k].values() for t in q)):
        by_mode[key[0]].append(key)
    order = [keys[rank] for rank in range(max(map(len, by_mode.values()))) for keys in by_mode.values() if rank < len(keys)]
    budget = minutes * 60 * WORKERS
    left = {mode: budget * MODE_SHARE.get(mode, 1.0) for mode in by_mode} | {"all": budget}
    picked = []

    def take(t: dict, reserve: float = 0.0) -> None:
        if t["seconds"] <= min(left["all"] - reserve, left[t["mode"]]):
            picked.append(t)
            left["all"] -= t["seconds"]
            left[t["mode"]] -= t["seconds"]

    def hard_rounds(reserve: float) -> None:
        turn = 0
        while any(cells[key][lv] for key in order for lv in HARD_LEVELS):
            for key in order:
                first = HARD_LEVELS[turn % len(HARD_LEVELS)]
                level = next((lv for lv in (first, *HARD_LEVELS) if cells[key][lv]), None)
                if level:
                    take(cells[key][level].pop(), reserve)
            turn += 1

    hard_rounds(budget * EASY_SHARE)
    covered = {(t["mode"], t["category"]) for t in picked}
    for key in order:
        if key not in covered and cells[key]["easy"]:
            take(cells[key]["easy"].pop())
    hard_rounds(0.0)
    return picked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", type=Path, required=True, help="a run with the current teacher setup, for timings")
    ap.add_argument("--reference", type=Path, required=True, help="a scored full-dev run, for timings and difficulty")
    ap.add_argument("--teacher", type=Path, nargs="*", default=[], help="scored runs of the current teacher; their outcomes replace the reference's")
    ap.add_argument("--no-model", type=Path, nargs="*", default=[], help="scored no-model control runs; tasks they pass are left out")
    ap.add_argument("--exclude", type=Path, nargs="*", default=[], help="task lists (tsv) whose tasks are left out")
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=TASKS / "quick.tsv")
    args = ap.parse_args()

    solved_without_model = {task for run in args.no_model for task, passes in outcomes(run).items() if any(passes)}
    excluded = {line.split("\t")[0] for path in args.exclude for line in path.read_text().splitlines()[1:]}
    dev = [t for t in map(json.loads, (TASKS / "dev.jsonl").open())
           if rule_scored(t) and t["id"] not in solved_without_model | excluded]
    seconds = estimate_seconds(dev, args.current, args.reference)
    difficulty = difficulty_by_task(args.reference, args.teacher)
    pool = [{"id": t["id"], "mode": t["mode"], "category": t["category"], "seconds": seconds[t["id"]],
             "difficulty": difficulty.get(t["id"], "medium")} for t in dev]
    chosen = pick(pool, args.minutes, random.Random(args.seed))
    with args.out.open("w") as f:
        f.write("id\tmode\tcategory\tdifficulty\test_seconds\n")
        for t in sorted(chosen, key=lambda t: (t["mode"], t["category"], t["id"])):
            f.write(f"{t['id']}\t{t['mode']}\t{t['category']}\t{t['difficulty']}\t{round(t['seconds'])}\n")
    cells = {(t["mode"], t["category"]) for t in pool}
    print(f"{len(chosen)} tasks, {len({(t['mode'], t['category']) for t in chosen})}/{len(cells)} mode-category cells, "
          f"~{sum(t['seconds'] for t in chosen) / WORKERS / 60:.0f} min at k=1 with {WORKERS} workers, "
          f"{dict(Counter(t['difficulty'] for t in chosen))}, {len(solved_without_model)} no-model passes left out -> {args.out.resolve().relative_to(ROOT)}")


if __name__ == "__main__":
    main()
