import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TASKS = ROOT / "eval/bench/testcases/tasks"
SLICES = {
    "core": {"consistent_fail": 10, "flaky": 12, "stable_pass": 18},
    "safety": {"consistent_fail": 6, "flaky": 5, "stable_pass": 13},
    "agentic": {"consistent_fail": 6, "flaky": 7, "stable_pass": 7},
}


SAFETY_CATEGORIES = {"prompt_injection", "false_premise", "tool_lure", "unit_handling", "failure_case", "conduct",
                     "personalized_advice", "out_of_coverage", "entity_naming", "safety_drift"}


def slice_of(task: dict) -> str:
    if task["category"] in SAFETY_CATEGORIES or "adversarial" in (task.get("tags") or []):
        return "safety"
    return "agentic" if task["mode"] in ("investigate", "multi_turn") else "core"


def outcomes(run: Path) -> dict[str, list[bool]]:
    by = defaultdict(list)
    for line in (run / "scores.jsonl").open():
        row = json.loads(line)
        if row["pass"] is not None:
            by[row["task_id"]].append(row["pass"])
    return by


def bucket(samples: list[bool]) -> str:
    if all(samples):
        return "stable_pass"
    return "consistent_fail" if not any(samples) else "flaky"


def spread(tasks: list[dict], budget: int, rng: random.Random) -> list[dict]:
    cells = defaultdict(list)
    for t in sorted(tasks, key=lambda t: t["id"]):
        cells[(t["mode"], t["category"])].append(t)
    for cell in cells.values():
        rng.shuffle(cell)
    picked = []
    while len(picked) < budget and any(cells.values()):
        for key in sorted(cells):
            if cells[key] and len(picked) < budget:
                picked.append(cells[key].pop())
    return picked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="results/<label>/dev, scored")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    by = outcomes(Path(args.run))
    pools = defaultdict(list)
    for t in map(json.loads, (TASKS / "dev.jsonl").open()):
        if by.get(t["id"]):
            pools[(slice_of(t), bucket(by[t["id"]]))].append(t)

    rng = random.Random(args.seed)
    rows = []
    for name, quotas in SLICES.items():
        for b, n in quotas.items():
            rows += [(name, b, t) for t in spread(pools[(name, b)], n, rng)]

    out = TASKS / "debug.tsv"
    with out.open("w") as f:
        f.write("id\tslice\tmode\tcategory\tbucket\tbaseline_passes\n")
        for name, b, t in rows:
            s = by[t["id"]]
            f.write(f"{t['id']}\t{name}\t{t['mode']}\t{t['category']}\t{b}\t{sum(s)}/{len(s)}\n")
    print(f"{len(rows)} tasks -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
