import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from iterset import ROOT, TASKS, rule_scored

TRAIN = ROOT / "training/data/train.jsonl"
QUICK_SETS = (TASKS / "quick.tsv", TASKS / "quick2.tsv")
TRAIN_MODE_SIZES = {"ask": 90, "research": 50, "investigate": 40, "multi_turn": 20}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def ids_in(paths) -> set[str]:
    return {line.split("\t")[0] for path in paths for line in path.read_text().splitlines()[1:]}


def judgeable(t: dict) -> bool:
    return bool(t.get("required_points") or t.get("expected_gaps")
                or t["answer"].get("type") in ("text", "refusal", "refusal_with_info", "abstain"))


def allocate(cells: dict, size: int) -> dict:
    quota = {key: 1 for key in cells}
    left = size - len(quota)
    if left < 0:
        raise SystemExit(f"{size} is below the {len(cells)} cells")
    total = sum(len(v) - 1 for v in cells.values())
    exact = {key: left * (len(cells[key]) - 1) / total for key in cells}
    for key in cells:
        quota[key] += int(exact[key])
    for key in sorted(cells, key=lambda k: exact[k] - int(exact[k]), reverse=True)[:size - sum(quota.values())]:
        quota[key] += 1
    return quota


def stratified(pool: list[dict], size: int, rng: random.Random, prefer=lambda t: True) -> list[dict]:
    cells = defaultdict(list)
    for t in sorted(pool, key=lambda t: t["id"]):
        cells[(t["mode"], t["category"])].append(t)
    picked = []
    for key, n in allocate(cells, min(size, len(pool))).items():
        rng.shuffle(cells[key])
        cells[key].sort(key=lambda t: not prefer(t))
        picked += cells[key][:n]
    return picked


def train_set(rng: random.Random) -> list[dict]:
    by_mode = defaultdict(list)
    for t in load(TRAIN):
        by_mode[t["mode"]].append(t)
    return [t for mode, size in TRAIN_MODE_SIZES.items() for t in stratified(by_mode[mode], size, rng, prefer=rule_scored)]


def write(tasks: list[dict], path: Path) -> None:
    with path.open("w") as f:
        f.write("id\tmode\tcategory\trule_scored\tjudgeable\n")
        for t in sorted(tasks, key=lambda t: (t["mode"], t["category"], t["id"])):
            f.write(f"{t['id']}\t{t['mode']}\t{t['category']}\t{int(rule_scored(t))}\t{int(judgeable(t))}\n")
    cells = {(t["mode"], t["category"]) for t in tasks}
    print(f"{path.relative_to(ROOT)}: {len(tasks)} tasks, {len(cells)} cells, {dict(Counter(t['mode'] for t in tasks))}, "
          f"rule-scored {sum(map(rule_scored, tasks))}, judgeable {sum(map(judgeable, tasks))}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=50)
    ap.add_argument("--test", type=int, default=100)
    ap.add_argument("--judge", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    def rng(name: str) -> random.Random:
        return random.Random(f"{args.seed}-{name}")

    dev_pool = [t for t in load(TASKS / "dev.jsonl") if t["id"] not in ids_in(QUICK_SETS)]
    judge = stratified([t for t in dev_pool if judgeable(t)], args.judge, rng("judge"))
    taken = {t["id"] for t in judge}
    dev = stratified([t for t in dev_pool if t["id"] not in taken], args.dev, rng("dev"))

    write(train_set(rng("train")), TASKS / "core-train.tsv")
    write(dev, TASKS / "core-dev.tsv")
    write(stratified(load(TASKS / "test.jsonl"), args.test, rng("test")), TASKS / "core-test.tsv")
    write(judge, TASKS / "judge-cal.tsv")

if __name__ == "__main__":
    main()
