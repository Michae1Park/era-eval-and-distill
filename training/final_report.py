import json
import re
import statistics as st
import sys
from pathlib import Path

from stats import cluster_ci, per_task

MODELS = [
    ("4B base", "core-test-4b-base-2314fd7"),
    ("4B SFT", "core-test-4b-sft-core-2314fd7"),
    ("4B refined", "core-test-4b-refine-2314fd7"),
    ("4B refined + RPO A", "core-test-4b-refine-rpo-eff-a-2314fd7"),
    ("4B refined + RPO B", "core-test-4b-refine-rpo-eff-b-2314fd7"),
    ("27B teacher", "core-test-teacher-2314fd7"),
    ("27B teacher refined", "core-test-teacher-refine-2314fd7"),
]
MODES = ["ask", "research", "investigate", "multi_turn"]


def load(label: str, root: str = "results") -> list[dict]:
    return [json.loads(line) for line in (Path(root) / label / "test" / "scores.jsonl").open()]


def quality_table() -> str:
    lines = ["| Model | pass@1 (95% CI) | ask | research | investigate | multi-turn | Tool calls | Tokens | Budget stops | Adversarial fails |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, label in MODELS:
        rows = load(label)
        mean, lo, hi = cluster_ci(per_task(Path("results") / label / "test"))
        by_mode = {m: [r for r in rows if r["mode"] == m and r["pass"] is not None] for m in MODES}
        adversarial = [r for r in rows if "adv-" in r["task_id"]]
        tokens = st.mean(r["tokens"]["input"] + r["tokens"]["output"] for r in rows) / 1000
        lines.append(
            f"| {name} | **{mean:.3f}** ({lo:.3f}–{hi:.3f}) | "
            + " | ".join(f"{sum(bool(r['pass']) for r in v) / len(v):.3f}" for v in by_mode.values())
            + f" | {st.mean(r['tool_calls'] for r in rows):.2f} | {tokens:.1f}k | {sum(r['stop'] == 'budget' for r in rows)}"
            f" | {sum(not r['pass'] for r in adversarial)} / {len(adversarial)} |")
    return "\n".join(lines)


COST_MODELS = [
    ("4B base", "4b-base"),
    ("4B SFT", "4b-sft"),
    ("4B refined", "4b-refined"),
    ("4B refined + RPO B", "4b-rpo-b"),
    ("27B teacher", "teacher"),
    ("27B teacher refined", "teacher-refined"),
]


def gpu_energy_wh(samples: Path, start: int, end: int) -> tuple[float, float]:
    from datetime import datetime

    points = []
    for line in samples.open():
        stamp, power, memory = (part.strip() for part in line.split(","))
        points.append((datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").timestamp(), float(power), float(memory)))
    window = [p for p in points if start <= p[0] <= end]
    joules = sum(b[1] * (b[0] - a[0]) for a, b in zip(window, window[1:]))
    return joules / 3600, max(p[2] for p in window)


def cost_rows(root: str = "results/cost-latency") -> dict[str, float]:
    energy = {}
    for _, key in COST_MODELS:
        wh, _ = gpu_energy_wh(Path(root) / f"{key}.gpu", int((Path(root) / f"{key}.start").read_text()),
                              int((Path(root) / f"{key}.end").read_text()))
        energy[key] = wh / len(load(f"cost-{key}-2314fd7")) * 100
    return energy


def cost_table(root: str = "results/cost-latency") -> str:
    lines = ["| Model | Weights in GPU memory | Runs / hour | Median latency per run | GPU energy per 100 runs | Tokens / run | pass@1 (24 tasks) |",
             "|---|---|---|---|---|---|---|"]
    for name, key in COST_MODELS:
        rows = load(f"cost-{key}-2314fd7")
        wall = int((Path(root) / f"{key}.wall").read_text())
        energy, _ = gpu_energy_wh(Path(root) / f"{key}.gpu", int((Path(root) / f"{key}.start").read_text()),
                                  int((Path(root) / f"{key}.end").read_text()))
        weights = float(re.search(r"Model loading took ([\d.]+) GiB", Path(f"results/logs/serve-{key}-8007.log").read_text()).group(1))
        tokens = st.mean(r["tokens"]["input"] + r["tokens"]["output"] for r in rows) / 1000
        passed = [bool(r["pass"]) for r in rows if r["pass"] is not None]
        lines.append(f"| {name} | {weights:.1f} GB | {len(rows) / wall * 3600:.0f} | {st.median(r['seconds'] for r in rows):.0f} s"
                     f" | {energy / len(rows) * 100:.0f} Wh | {tokens:.1f}k | {sum(passed) / len(passed):.3f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(cost_table() if "--cost" in sys.argv else quality_table())
