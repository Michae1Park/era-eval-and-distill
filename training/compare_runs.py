import argparse
import json
from collections import defaultdict
from pathlib import Path

from stats import cluster_ci, paired_bootstrap, per_task

TASKS = Path(__file__).resolve().parents[1] / "eval/bench/testcases/tasks"


def fmt(mean, lo, hi):
    return f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("subset", help="tsv name under eval/bench/testcases/tasks, e.g. core-test.tsv")
    ap.add_argument("baseline", type=Path, help="scored results/<label>/<split>")
    ap.add_argument("candidate", type=Path, help="scored results/<label>/<split>")
    ap.add_argument("--names", nargs=2, default=("Baseline", "Candidate"))
    args = ap.parse_args()

    meta = {t["id"]: t for f in ("dev.jsonl", "test.jsonl") for t in map(json.loads, (TASKS / f).open())}
    ids = {l.split("\t")[0] for l in (TASKS / args.subset).read_text().splitlines()[1:]}
    a, b = per_task(args.baseline, ids), per_task(args.candidate, ids)
    shared = sorted(set(a) & set(b))

    groups = defaultdict(list)
    for t in shared:
        groups[("All", "")].append(t)
        groups[("Mode", meta[t]["mode"])].append(t)
        for c in meta[t]["companies"]:
            groups[("Company", c)].append(t)

    print(f"| Group | Tasks | {args.names[0]} | {args.names[1]} | Gain [95% CI] | Better / worse |")
    print("|---|---|---|---|---|---|")
    for (kind, name), ts in sorted(groups.items(), key=lambda kv: (["All", "Mode", "Company"].index(kv[0][0]), kv[0][1])):
        x, y = {t: a[t] for t in ts}, {t: b[t] for t in ts}
        pb = paired_bootstrap(x, y)
        label = f"**{kind}**" if kind == "All" else name
        print(f"| {label} | {len(ts)} | {fmt(*cluster_ci(x))} | {fmt(*cluster_ci(y))} | "
              f"{pb['diff']:+.3f} [{pb['ci'][0]:+.3f}, {pb['ci'][1]:+.3f}] | {pb['better']} / {pb['worse']} |")


if __name__ == "__main__":
    main()
