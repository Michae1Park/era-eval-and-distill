import json
import random
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from stats import cluster_ci, per_task

MODELS = [
    ("4B base", "core-test-4b-base-2314fd7", "4b-base", 4),
    ("4B SFT", "core-test-4b-sft-core-2314fd7", "4b-sft", 4),
    ("4B refined", "core-test-4b-refine-2314fd7", "4b-refined", 4),
    ("+ RPO A", "core-test-4b-refine-rpo-eff-a-2314fd7", None, 4),
    ("4B DPO+NLL", "core-test-4b-refine-rpo-eff-b-2314fd7", "4b-rpo-b", 4),
    ("27B base", "core-test-teacher-2314fd7", "teacher", 27),
    ("27B refined", "core-test-teacher-refine-2314fd7", "teacher-refined", 27),
]
GLANCE = ["4B base", "4B SFT", "4B refined", "27B base", "27B refined"]
MODES = ["ask", "research", "investigate", "multi_turn"]
COST_ROOT = Path("results/cost-latency")
HIDDEN = {"+ RPO A"}
GROUPS = {"overall": ["pass@1", "↳ 95% CI", "pass^4 (all 4 runs pass)", "↳ 95% CI ", "pass@4 (any of 4 runs passes)"],
          "modes": ["Ask", "Research", "Investigate", "Multi-turn"],
          "efficiency": ["Tool calls / run", "Tokens / run"],
          "reliability": ["Budget stops (of 800 runs)", "Adversarial fails (of 164 runs)"]}


def load(label: str) -> list[dict]:
    return [json.loads(line) for line in (Path("results") / label / "test" / "scores.jsonl").open()]


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def mean_tokens(label: str) -> float:
    return st.mean(r["tokens"]["input"] + r["tokens"]["output"] for r in load(label))


def median_latency(key: str) -> float:
    return st.median(r["seconds"] for r in load(f"cost-{key}-2314fd7"))


def latency_ci(key: str, resamples: int = 10_000, seed: int = 0) -> tuple[float, float]:
    by_task = defaultdict(list)
    for r in load(f"cost-{key}-2314fd7"):
        by_task[r["task_id"]].append(r["seconds"])
    tasks = sorted(by_task)
    rng = random.Random(seed)
    medians = sorted(st.median(s for t in rng.choices(tasks, k=len(tasks)) for s in by_task[t])
                     for _ in range(resamples))
    return medians[int(0.025 * resamples)], medians[int(0.975 * resamples)]


def quality(label: str) -> dict[str, str]:
    rows = load(label)
    mean, lo, hi = cluster_ci(per_task(Path("results") / label / "test"))
    adversarial = [r for r in rows if "adv-" in r["task_id"]]
    runs = per_task(Path("results") / label / "test")
    all_pass = {task: [all(v)] for task, v in runs.items()}
    any_pass = st.mean(any(v) for v in runs.values())
    reliable, reliable_lo, reliable_hi = cluster_ci(all_pass)
    out = {"pass@1": f"{mean:.3f}", "↳ 95% CI": f"*{lo:.3f}–{hi:.3f}*",
           "pass^4 (all 4 runs pass)": f"{reliable:.3f}", "↳ 95% CI ": f"*{reliable_lo:.3f}–{reliable_hi:.3f}*",
           "pass@4 (any of 4 runs passes)": f"{any_pass:.3f}"}
    for mode, name in zip(MODES, ["Ask", "Research", "Investigate", "Multi-turn"]):
        scored = [r for r in rows if r["mode"] == mode and r["pass"] is not None]
        out[name] = f"{sum(bool(r['pass']) for r in scored) / len(scored):.3f}"
    out["Tool calls / run"] = f"{st.mean(r['tool_calls'] for r in rows):.2f}"
    out["Tokens / run"] = f"{mean_tokens(label) / 1000:.1f}k"
    out["Budget stops (of 800 runs)"] = str(sum(r["stop"] == "budget" for r in rows))
    out["Adversarial fails (of 164 runs)"] = str(sum(not r["pass"] for r in adversarial))
    return out


def speed(key: str) -> dict[str, str]:
    bench = load(f"cost-{key}-2314fd7")
    wall = int((COST_ROOT / f"{key}.wall").read_text())
    log = Path(f"results/logs/serve-{key}-8007.log").read_text()
    weights = float(re.search(r"Model loading took ([\d.]+) GiB", log).group(1))
    return {"Runs / hour (L40S)": f"{len(bench) / wall * 3600:.0f}",
            "Median latency (L40S)": f"{st.median(r['seconds'] for r in bench):.0f} s",
            "Weights in GPU memory": f"{weights:.1f} GB"}


def full_table(group: str = "") -> str:
    shown = [m for m in MODELS if m[0] not in HIDDEN]
    cells = {name: quality(label) for name, label, _, _ in shown}
    metrics = GROUPS.get(group) or list(cells[shown[0][0]])
    rows = [[metric] + [cells[name][metric] for name, *_ in shown] for metric in metrics]
    if rows[0][0] == "pass@1":
        rows[0] = [rows[0][0]] + [f"**{c}**" if n == "27B refined" else c for c, (n, *_) in zip(rows[0][1:], shown)]
    return table(["Metric"] + [name for name, *_ in shown], rows)


def cost_table() -> str:
    chosen = [m for m in MODELS if m[2]]
    cells = {}
    for name, label, key, billions in chosen:
        q = quality(label)
        cells[name] = {"Parameters": f"{billions}B", **speed(key)} | {
            "Tool calls / run": q["Tool calls / run"], "Tokens / run": q["Tokens / run"]}
    metrics = ["Parameters", "Weights in GPU memory", "Tool calls / run", "Tokens / run",
               "Runs / hour (L40S)", "Median latency (L40S)"]
    return table(["Metric"] + [m[0] for m in chosen], [[k] + [cells[m[0]][k] for m in chosen] for k in metrics])


def latency_table() -> str:
    chosen = [m for m in MODELS if m[2]]
    rows = []
    for name, _, key, _ in chosen:
        low, high = latency_ci(key)
        rows.append([name, f"{median_latency(key):.0f} s", f"{low:.0f}–{high:.0f} s"])
    return table(["Model", "Median latency", "95% CI"], rows)


def glance_table() -> str:
    chosen = [m for m in MODELS if m[0] in GLANCE]
    cells = {}
    for name, label, key, billions in chosen:
        q = quality(label)
        cells[name] = {"pass@1 on core-test": q["pass@1"],
                       "pass^4 (all 4 runs pass)": q["pass^4 (all 4 runs pass)"],
                       "Tool calls per run": q["Tool calls / run"],
                       "Runs per hour (one L40S)": speed(key)["Runs / hour (L40S)"],
                       "Median latency per run (one L40S)": speed(key)["Median latency (L40S)"],
                       "Weights in GPU memory": speed(key)["Weights in GPU memory"]}
    rows = [[k] + [cells[m[0]][k] for m in chosen] for k in cells[chosen[0][0]]]
    rows[0] = [rows[0][0]] + [f"**{c}**" if n == "27B refined" else c for c, (n, *_) in zip(rows[0][1:], chosen)]
    return table(["Metric"] + [m[0] for m in chosen], rows)


if __name__ == "__main__":
    flag = sys.argv[-1]
    if flag in ("--glance", "--cost", "--latency"):
        print({"--glance": glance_table, "--cost": cost_table, "--latency": latency_table}[flag]())
    else:
        print(full_table(flag.lstrip("-") if flag.startswith("--") else ""))
