import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

Z_ALPHA, Z_POWER = 1.96, 0.84


def per_task(run: Path, ids: set[str] | None = None) -> dict[str, list[bool]]:
    out = defaultdict(list)
    for s in map(json.loads, (run / "scores.jsonl").open()):
        if s["pass"] is not None and (ids is None or s["task_id"] in ids):
            out[s["task_id"]].append(bool(s["pass"]))
    return out


def cluster_ci(runs: dict[str, list[bool]], reps: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    tasks = sorted(runs)
    means = np.array([np.mean(runs[t]) for t in tasks])
    rng = np.random.default_rng(seed)
    boot = means[rng.integers(0, len(tasks), (reps, len(tasks)))].mean(1)
    return float(means.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def paired_bootstrap(a: dict[str, list[bool]], b: dict[str, list[bool]], reps: int = 10000, seed: int = 0) -> dict:
    tasks = sorted(set(a) & set(b))
    diff = np.array([np.mean(b[t]) - np.mean(a[t]) for t in tasks])
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(tasks), (reps, len(tasks)))].mean(1)
    return {"tasks": len(tasks), "diff": float(diff.mean()), "ci": (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))),
            "p_no_gain": float((boot <= 0).mean()), "better": int((diff > 0).sum()), "worse": int((diff < 0).sum())}


def detectable_gain(runs: dict[str, list[bool]], n_tasks: int, k: int) -> float:
    rates = np.array([np.mean(v) for v in runs.values()])
    within = np.mean(rates * (1 - rates))
    sd_diff = np.sqrt(2 * within / k / n_tasks)
    return float((Z_ALPHA + Z_POWER) * sd_diff)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", type=Path, help="results/<label>/<split>")
    ap.add_argument("candidate", type=Path, nargs="?", help="results/<label>/<split> to compare on the same tasks")
    ap.add_argument("--subset", type=Path, help="tsv whose first column lists the task ids")
    args = ap.parse_args()
    ids = None
    if args.subset:
        ids = {line.split("\t")[0] for line in args.subset.read_text().splitlines()[1:]}
    a = per_task(args.baseline, ids)
    mean, lo, hi = cluster_ci(a)
    print(f"baseline {mean:.3f} [{lo:.3f}, {hi:.3f}] on {len(a)} tasks")
    if args.candidate:
        b = per_task(args.candidate, ids)
        mean, lo, hi = cluster_ci(b)
        print(f"candidate {mean:.3f} [{lo:.3f}, {hi:.3f}] on {len(b)} tasks")
        print(paired_bootstrap(a, b))


if __name__ == "__main__":
    main()
