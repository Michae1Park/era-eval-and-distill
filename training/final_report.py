import json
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


if __name__ == "__main__":
    print(quality_table())
