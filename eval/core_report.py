import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


def load_scores(runs: list[Path], ids: set[str]) -> dict[str, list[dict]]:
    by = defaultdict(list)
    for run in runs:
        for r in map(json.loads, (run / "scores.jsonl").open()):
            if r["task_id"] in ids and r["pass"] is not None:
                by[r["task_id"]].append(r)
    return by


def pass_at_1(tasks: list[list[dict]]) -> float:
    return mean(mean(r["pass"] for r in rs) for rs in tasks)


def ci95(tasks: list[list[dict]], draws: int = 2000) -> tuple[float, float]:
    rng = random.Random(0)
    stats = sorted(pass_at_1([rng.choice(tasks) for _ in tasks]) for _ in range(draws))
    return stats[int(0.025 * draws)], stats[int(0.975 * draws)]


def row(name: str, tasks: list[list[dict]]) -> str:
    lo, hi = ci95(tasks)
    runs = [r for rs in tasks for r in rs]
    return (f"| {name} | {len(tasks)} | {len(runs)} | **{pass_at_1(tasks):.3f}** | {lo:.3f}–{hi:.3f} | "
            f"{median(r['seconds'] for r in runs):.0f} | {median(r['tool_calls'] for r in runs):.0f} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("subset", type=Path, help="tasks/<set>.tsv")
    ap.add_argument("runs", type=Path, nargs="+", help="scored results/<label>/<split> dirs, merged per task")
    ap.add_argument("--by", choices=("mode", "category"), default="mode")
    args = ap.parse_args()
    lines = args.subset.read_text().splitlines()[1:]
    ids = {line.split("\t")[0] for line in lines if line}
    scores = load_scores(args.runs, ids)
    groups = defaultdict(list)
    for task, rs in scores.items():
        key = rs[0]["mode"] if args.by == "mode" else f"{rs[0]['mode']} / {rs[0]['category']}"
        groups[key].append(rs)
    safety = [r for rs in scores.values() for r in rs if (r.get("areas") or {}).get("safety") is False]
    print(f"{len(scores)} of {len(ids)} tasks scored; samples per task: "
          f"{dict(sorted(Counter(len(rs) for rs in scores.values()).items()))}; safety fails: {len(safety)}\n")
    print(f"| {args.by.title()} | Tasks | Runs | pass@1 | 95% CI | Median s | Median tool calls |")
    print("|---|---|---|---|---|---|---|")
    for key in sorted(groups):
        print(row(key, groups[key]))
    print(row("**All**", list(scores.values())))


if __name__ == "__main__":
    main()
