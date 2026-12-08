import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from iterset import ROOT, TASKS, outcomes, rule_scored

QUICK_SETS = (TASKS / "quick.tsv", TASKS / "quick2.tsv")
TEACHER_SOLVES = 0.75
PRIORITY = ("gap", "pending", "ceiling", "easy")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def ids_in(paths) -> set[str]:
    return {line.split("\t")[0] for path in paths for line in path.read_text().splitlines()[1:]}


def pass_rates(runs: list[Path]) -> dict[str, float]:
    by = defaultdict(list)
    for run in runs:
        for task, passes in outcomes(run).items():
            by[task] += passes
    return {k: sum(v) / len(v) for k, v in by.items()}


def level(task_id: str, teacher: dict, student: dict) -> str:
    if teacher.get(task_id, 1.0) < TEACHER_SOLVES:
        return "ceiling"
    if task_id not in student:
        return "pending"
    return "easy" if student[task_id] == 1 else "gap"


def by_priority(pool: list[dict], size: int, rng: random.Random) -> list[dict]:
    tiers = defaultdict(lambda: defaultdict(list))
    for t in sorted(pool, key=lambda t: t["id"]):
        tiers[t["level"]][(t["mode"], t["category"])].append(t)
    for cells in tiers.values():
        for queue in cells.values():
            rng.shuffle(queue)
    picked, covered = [], Counter()
    for tier in PRIORITY:
        cells = tiers[tier]
        while len(picked) < size and any(cells.values()):
            key = min((k for k in cells if cells[k]), key=lambda k: (covered[k], rng.random()))
            picked.append(cells[key].pop())
            covered[key] += 1
    return picked


def mirror(pool: list[dict], like: list[dict], size: int, rng: random.Random) -> list[dict]:
    cells = defaultdict(list)
    for t in sorted(pool, key=lambda t: t["id"]):
        cells[(t["mode"], t["category"])].append(t)
    for queue in cells.values():
        rng.shuffle(queue)
    want = Counter((t["mode"], t["category"]) for t in like)
    scale = size / len(like)
    quota = {key: min(len(cells[key]), max(1, round(n * scale))) for key, n in want.items() if key in cells}
    order = sorted(quota, key=lambda k: -want[k])
    while sum(quota.values()) > size:
        quota[max(order, key=lambda k: quota[k])] -= 1
    while sum(quota.values()) < size:
        key = next((k for k in order if quota[k] < len(cells[k])), None)
        if key is None:
            break
        quota[key] += 1
        order.append(order.pop(order.index(key)))
    return [t for key, n in quota.items() for t in cells[key][:n]]


def write(tasks: list[dict], path: Path) -> None:
    with path.open("w") as f:
        f.write("id\tmode\tcategory\tlevel\n")
        for t in sorted(tasks, key=lambda t: (t["mode"], t["category"], t["id"])):
            f.write(f"{t['id']}\t{t['mode']}\t{t['category']}\t{t.get('level', '')}\n")
    cells = {(t["mode"], t["category"]) for t in tasks}
    print(f"{path.relative_to(ROOT)}: {len(tasks)} tasks, {len(cells)} cells, {dict(Counter(t['mode'] for t in tasks))}, "
          f"levels {dict(Counter(t.get('level') for t in tasks))}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=Path, nargs="+", required=True, help="scored teacher runs on dev")
    ap.add_argument("--student", type=Path, nargs="+", required=True, help="scored base-student runs on dev")
    ap.add_argument("--core", type=int, default=300)
    ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    teacher, student = pass_rates(args.teacher), pass_rates(args.student)
    quick = ids_in(QUICK_SETS)
    dev_pool = [t | {"level": level(t["id"], teacher, student)} for t in load(TASKS / "dev.jsonl")
                if t["id"] not in quick and rule_scored(t)]
    core = by_priority(dev_pool, args.core, random.Random(f"{args.seed}-core"))
    test_pool = [t for t in load(TASKS / "test.jsonl") if rule_scored(t)]
    write(core, TASKS / "core.tsv")
    write(mirror(test_pool, core, args.test, random.Random(f"{args.seed}-test")), TASKS / "core-test.tsv")


if __name__ == "__main__":
    main()
