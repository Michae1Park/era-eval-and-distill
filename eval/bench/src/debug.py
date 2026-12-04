import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TASKS = ROOT / "eval/bench/testcases/tasks"
MODES = ("ask", "research", "investigate", "multi_turn")


def outcomes(run: Path) -> dict[str, list[bool]]:
    by = defaultdict(list)
    for line in (run / "scores.jsonl").open():
        row = json.loads(line)
        if row["pass"] is not None:
            by[row["task_id"]].append(row["pass"])
    return by


def bucket(samples: list[bool] | None) -> str:
    if not samples:
        return "judge_only"
    if all(samples):
        return "stable_pass"
    return "consistent_fail" if not any(samples) else "flaky"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="results/<label>/dev, scored")
    ap.add_argument("--size", type=int, default=200)
    ap.add_argument("--judge-only", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tasks = [t for t in map(json.loads, (TASKS / "dev.jsonl").open()) if t["mode"] in MODES]
    by = outcomes(Path(args.run))
    groups = defaultdict(lambda: defaultdict(list))
    for t in tasks:
        groups[bucket(by.get(t["id"]))][(t["mode"], t["category"])].append(t)

    rng = random.Random(args.seed)
    chosen = [(t, b) for b in ("consistent_fail", "flaky") for cell in groups[b].values() for t in cell]

    def spread(bucket_name: str, budget: int) -> list:
        cells = {k: sorted(v, key=lambda t: t["id"]) for k, v in groups[bucket_name].items()}
        for cell in cells.values():
            rng.shuffle(cell)
        picked = []
        while len(picked) < budget and any(cells.values()):
            for key in sorted(cells):
                if cells[key] and len(picked) < budget:
                    picked.append((cells[key].pop(), bucket_name))
        return picked

    chosen += spread("judge_only", args.judge_only)
    chosen += spread("stable_pass", args.size - len(chosen))
    chosen.sort(key=lambda x: (MODES.index(x[0]["mode"]), x[0]["category"], x[1], x[0]["id"]))

    out = TASKS / "debug.tsv"
    with out.open("w") as f:
        f.write("id\tmode\tcategory\tbucket\tbaseline_passes\n")
        for t, b in chosen:
            samples = by.get(t["id"]) or []
            f.write(f"{t['id']}\t{t['mode']}\t{t['category']}\t{b}\t{sum(samples)}/{len(samples)}\n")
    print(f"{len(chosen)} tasks -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
