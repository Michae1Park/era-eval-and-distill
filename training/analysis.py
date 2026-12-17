import json
import re
import subprocess
import sys
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from rounding import rounding_only_failures, tolerant_pass_rate
from stats import per_task

RESULTS = Path("results")
MODELS = {
    "4B base": "core-test-4b-base-2314fd7",
    "4B SFT": "core-test-4b-sft-core-2314fd7",
    "4B refined": "core-test-4b-refine-2314fd7",
    "4B DPO+NLL": "core-test-4b-refine-rpo-eff-b-2314fd7",
    "27B base": "core-test-teacher-2314fd7",
    "27B refined": "core-test-teacher-refine-2314fd7",
}
VARIANT_A = "core-test-4b-refine-rpo-eff-a-2314fd7"
BENCH = {
    "4B base": "cost-4b-base-2314fd7",
    "4B SFT": "cost-4b-sft-2314fd7",
    "4B refined": "cost-4b-refined-2314fd7",
    "4B DPO+NLL": "cost-4b-rpo-b-2314fd7",
    "27B base": "cost-teacher-2314fd7",
    "27B refined": "cost-teacher-refined-2314fd7",
}
PARAMS_B = {"4B": 4, "27B": 27}
MODES = ["ask", "research", "investigate", "multi_turn"]
MODE_NAMES = {"ask": "Ask", "research": "Research", "investigate": "Investigate", "multi_turn": "Multi-turn"}
PAIRS = [
    ("4B SFT", "4B base"),
    ("4B refined", "4B SFT"),
    ("4B DPO+NLL", "4B refined"),
    ("27B base", "4B SFT"),
    ("27B refined", "27B base"),
    ("27B refined", "4B refined"),
    ("4B refined", "27B base"),
]
STAGES = [("4B base", "4B SFT"), ("4B SFT", "4B refined"), ("4B refined", "4B DPO+NLL"), ("27B base", "27B refined")]
Z_ALPHA, Z_POWER = 1.96, 0.84
K = 4


def clean(text: str) -> str:
    return re.sub(r"(?<![\w])-(?=\d)", "−", text)


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def rows(label: str, split: str = "test") -> list[dict]:
    return [json.loads(line) for line in (RESULTS / label / split / "scores.jsonl").open()]


def pass_matrix(label: str) -> tuple[list[str], np.ndarray]:
    runs = per_task(RESULTS / label / "test")
    tasks = sorted(runs)
    assert all(len(runs[t]) == K for t in tasks)
    return tasks, np.array([runs[t] for t in tasks], dtype=float)


def task_modes(label: str) -> dict[str, str]:
    return {r["task_id"]: r["mode"] for r in rows(label)}


def variance_parts(matrix: np.ndarray) -> dict[str, float]:
    n, k = matrix.shape
    task_means = matrix.mean(1)
    within = float((matrix.var(1, ddof=1)).mean())
    msb = k * float(task_means.var(ddof=1))
    icc = max((msb - within) / (msb + (k - 1) * within), 0.0)
    return {"mean": float(matrix.mean()), "within": within, "msb": msb, "icc": icc,
            "n_eff": n * k / (1 + (k - 1) * icc),
            "se_task": float(np.sqrt(task_means.var(ddof=1) / n)),
            "se_naive": float(np.sqrt(matrix.mean() * (1 - matrix.mean()) / (n * k)))}


def variance_table() -> str:
    lines = ["| Model | Intraclass correlation | Effective runs (of 800) | SE, tasks resampled | SE, runs treated as independent |",
             "|---|---|---|---|---|"]
    for name, label in MODELS.items():
        v = variance_parts(pass_matrix(label)[1])
        lines.append(f"| {name} | {v['icc']:.2f} | {v['n_eff']:.0f} | {v['se_task']:.3f} | {v['se_naive']:.3f} |")
    return "\n".join(lines)


def paired_components(a: str, b: str) -> tuple[float, float]:
    _, ma = pass_matrix(MODELS[a])
    _, mb = pass_matrix(MODELS[b])
    d = ma.mean(1) - mb.mean(1)
    within_sum = ma.var(1, ddof=1).mean() + mb.var(1, ddof=1).mean()
    between = max(float(d.var(ddof=1)) - within_sum / K, 0.0)
    return between, float(within_sum)


def mde(between: float, within_sum: float, tasks: np.ndarray, runs: float) -> np.ndarray:
    return (Z_ALPHA + Z_POWER) * np.sqrt((between + within_sum / runs) / tasks)


def power_table() -> str:
    between, within_sum = paired_components("4B refined", "27B base")
    lines = ["| Runs per task | 100 tasks | 200 tasks | 400 tasks | 800 tasks |", "|---|---|---|---|---|"]
    for runs in (1, 2, 4, 8, 1e9):
        label = "unlimited" if runs > 1e8 else str(int(runs))
        cells = [f"{100 * mde(between, within_sum, np.array([n]), runs)[0]:.1f} pts" for n in (100, 200, 400, 800)]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    share = between / (between + within_sum / K)
    lines.append("")
    lines.append(f"between-task variance {between:.4f}, within-task variance sum {within_sum:.4f}, "
                 f"between-task share of the variance at 4 runs per task {share:.0%}")
    return "\n".join(lines)


def paired_diffs(a: str, b: str) -> np.ndarray:
    return pass_matrix(MODELS[a])[1].mean(1) - pass_matrix(MODELS[b])[1].mean(1)


def bootstrap_means(values: np.ndarray, reps: int = 10000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return values[rng.integers(0, len(values), (reps, len(values)))].mean(1)


def sign_flip_p(values: np.ndarray, reps: int = 200000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    observed = abs(values.mean())
    signs = rng.choice([-1.0, 1.0], size=(reps, len(values)))
    return float(((np.abs((signs * values).mean(1)) >= observed - 1e-12).sum() + 1) / (reps + 1))


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def paired_results() -> list[dict]:
    out = []
    for a, b in PAIRS:
        d = paired_diffs(a, b)
        boot = bootstrap_means(d)
        out.append({"a": a, "b": b, "diff": float(d.mean()), "lo": float(np.percentile(boot, 2.5)),
                    "hi": float(np.percentile(boot, 97.5)), "lower90": float(np.percentile(boot, 5)),
                    "p": sign_flip_p(d), "better": int((d > 0).sum()), "worse": int((d < 0).sum())})
    for r, adjusted in zip(out, holm([r["p"] for r in out])):
        r["p_holm"] = adjusted
    return out


def paired_table() -> str:
    lines = ["| Comparison | Difference | 95% CI | p | Holm-adjusted p | Tasks better / worse |", "|---|---|---|---|---|---|"]
    for r in paired_results():
        lines.append(f"| {r['a']} − {r['b']} | {r['diff']:+.3f} | {r['lo']:+.3f} to {r['hi']:+.3f} | "
                     f"{fmt_p(r['p'])} | {fmt_p(r['p_holm'])} | {r['better']} / {r['worse']} |")
    return "\n".join(lines)


def noninferiority_table() -> str:
    lines = ["| 4B refined compared with | Difference | Lower bound (one-sided 95%) | Smallest margin supported | Supported at 0.02 | at 0.03 | at 0.05 |",
             "|---|---|---|---|---|---|---|"]
    for other in ("27B base", "27B refined"):
        d = paired_diffs("4B refined", other)
        boot = bootstrap_means(d)
        lower = float(np.percentile(boot, 5))
        marks = ["yes" if lower > -m else "no" for m in (0.02, 0.03, 0.05)]
        lines.append(f"| {other} | {d.mean():+.3f} | {lower:+.3f} | {max(-lower, 0):.3f} | " + " | ".join(marks) + " |")
    return "\n".join(lines)


def variant_table() -> str:
    labels = {"DPO+NLL variant A": VARIANT_A, "DPO+NLL variant B (kept)": MODELS["4B DPO+NLL"]}
    base_tasks, base_matrix = pass_matrix(MODELS["4B refined"])
    base_calls = per_task_value(MODELS["4B refined"], "tool_calls")
    results = []
    for name, label in labels.items():
        calls = per_task_value(label, "tool_calls")
        d = np.array([calls[t] - base_calls[t] for t in base_tasks])
        boot = bootstrap_means(d)
        pass_d = pass_matrix(label)[1].mean(1) - base_matrix.mean(1)
        results.append((name, d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), sign_flip_p(d), pass_d.mean(), sign_flip_p(pass_d)))
    adjusted = holm([r[4] for r in results])
    lines = ["| Variant | Change in tool calls per run | 95% CI | p | Holm-adjusted p | Change in pass@1 | p |", "|---|---|---|---|---|---|---|"]
    for r, adj in zip(results, adjusted):
        lines.append(f"| {r[0]} | {r[1]:+.2f} | {r[2]:+.2f} to {r[3]:+.2f} | {fmt_p(r[4])} | {fmt_p(adj)} | {r[5]:+.3f} | {fmt_p(r[6])} |")
    return "\n".join(lines)


def per_task_value(label: str, field: str) -> dict[str, float]:
    sums: dict[str, list[float]] = {}
    for r in rows(label):
        sums.setdefault(r["task_id"], []).append(r[field])
    return {t: float(np.mean(v)) for t, v in sums.items()}


def pass_hat_k(successes: np.ndarray, k: int) -> float:
    return float(np.mean([comb(int(c), k) / comb(K, k) for c in successes]))


def pass_at_k(successes: np.ndarray, k: int) -> float:
    return 1 - float(np.mean([comb(K - int(c), k) / comb(K, k) for c in successes]))


def success_counts() -> dict[str, np.ndarray]:
    return {name: pass_matrix(label)[1].sum(1).astype(int) for name, label in MODELS.items()}


def reliability_table() -> str:
    lines = ["| Model | Never pass | Pass 1–3 of 4 | Always pass | pass^2 | pass^4 | pass@2 | pass@4 |", "|---|---|---|---|---|---|---|---|"]
    for name, counts in success_counts().items():
        lines.append(f"| {name} | {np.mean(counts == 0):.1%} | {np.mean((counts > 0) & (counts < K)):.1%} | {np.mean(counts == K):.1%} | "
                     f"{pass_hat_k(counts, 2):.3f} | {pass_hat_k(counts, 4):.3f} | {pass_at_k(counts, 2):.3f} | {pass_at_k(counts, 4):.3f} |")
    return "\n".join(lines)


def decomposition_table() -> str:
    modes = task_modes(MODELS["4B refined"])
    tasks = sorted(modes)
    shares = {m: sum(modes[t] == m for t in tasks) / len(tasks) for m in MODES}
    lines = ["| Step | " + " | ".join(f"{MODE_NAMES[m]} ({shares[m] * 200:.0f} tasks)" for m in MODES) + " | Total | Tasks better / worse |",
             "|---|" + "---|" * (len(MODES) + 3)]
    for old, new in STAGES:
        t_old, m_old = pass_matrix(MODELS[old])
        t_new, m_new = pass_matrix(MODELS[new])
        assert t_old == t_new
        d = m_new.mean(1) - m_old.mean(1)
        contributions = [100 * shares[m] * float(d[[modes[t] == m for t in t_old]].mean()) for m in MODES]
        lines.append(f"| {old} → {new} | " + " | ".join(f"{c:+.1f}" for c in contributions) +
                     f" | {sum(contributions):+.1f} | {int((d > 0).sum())} / {int((d < 0).sum())} |")
    return "\n".join(lines)


PRIMARY_NAMES = {
    "step_limit": "Ran out of tool budget or repeated a call",
    "wrong_tool": "Did not call a required tool",
    "ignored_tool_output": "Contradicted or ignored a tool result",
    "bad_args": "Passed bad arguments",
    "no_tool_call": "Answered without calling a tool",
    "empty_result_answered": "Answered from an empty result",
    "unknown_tool": "Called a tool that does not exist",
    "stopped_early": "Stopped before calling all required tools",
    "unclassified": "Other",
}
ROOT_NAMES = {"retrieval": "Needed evidence not in tool output", "tool": "Tool-use failure", "reasoning": "Evidence retrieved, answer still wrong"}


def taxonomy(label: str) -> dict:
    path = RESULTS / label / "test" / "taxonomy.json"
    if not path.exists():
        subprocess.run([sys.executable, "eval/scoring/taxonomy.py", str(RESULTS / label / "test")], check=True, capture_output=True)
    return json.loads(path.read_text())


def failure_table() -> str:
    data = {name: taxonomy(label) for name, label in MODELS.items()}
    lines = ["| Failed runs (of 800) | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]
    lines.append("| **Total** | " + " | ".join(f"**{d['failed']}**" for d in data.values()) + " |")
    rounding_only = {name: rounding_only_failures(label) for name, label in MODELS.items()}
    lines.append("| **By primary cause** |" + " |" * len(MODELS))
    for code, name in PRIMARY_NAMES.items():
        counts = [d["primary"].get(code, 0) for d in data.values()]
        if any(counts):
            lines.append(f"| {name} | " + " | ".join(str(c) for c in counts) + " |")
    lines.append("| **By root layer** |" + " |" * len(MODELS))
    lines.append("| Rounding only (would pass if rounded answers were accepted) | " + " | ".join(str(len(r)) for r in rounding_only.values()) + " |")
    remaining = {name: Counter(r["root"] for r in map(json.loads, (RESULTS / label / "test" / "failures.jsonl").open())
                               if (r["task_id"], r["sample"]) not in rounding_only[name]) for name, label in MODELS.items()}
    for code, name in ROOT_NAMES.items():
        lines.append(f"| {name} | " + " | ".join(str(c[code]) for c in remaining.values()) + " |")
    return "\n".join(lines)


def strict_pass(rows_: list[dict], grounded: bool) -> float:
    scored = [r for r in rows_ if r["pass"] is not None]
    ok = [bool(r["pass"]) and not (grounded and r["outcome"].get("faithful") is False) for r in scored]
    return float(np.mean(ok))


def scoring_table() -> str:
    definitions = [("Reported pass (answer values, citations, abstention, injection, recovery)", False),
                   ("Also requires numbers matching the cited data", True)]
    lines = ["| Scoring rule | " + " | ".join(MODELS) + " | 4B refined − 27B base | 4B refined − 27B refined |", "|---|" + "---|" * (len(MODELS) + 2)]
    for text, grounded in definitions:
        v = {name: strict_pass(rows(label), grounded) for name, label in MODELS.items()}
        lines.append(f"| {text} | " + " | ".join(f"{x:.3f}" for x in v.values()) +
                     f" | {v['4B refined'] - v['27B base']:+.3f} | {v['4B refined'] - v['27B refined']:+.3f} |")
        if not grounded:
            t = {name: tolerant_pass_rate(label) for name, label in MODELS.items()}
            lines.append("| Also accepts rounded percent answers | " + " | ".join(f"{x:.3f}" for x in t.values()) +
                         f" | {t['4B refined'] - t['27B base']:+.3f} | {t['4B refined'] - t['27B refined']:+.3f} |")
    return "\n".join(lines)


COMPANIES = ["bkng", "expe", "abnb", "trip", "uber", "lyft", "dash", "cart"]
COMPANY_NAMES = {"bkng": "BKNG", "expe": "EXPE", "abnb": "ABNB", "trip": "TRIP", "uber": "UBER", "lyft": "LYFT", "dash": "DASH", "cart": "CART"}


def company_of(task_id: str) -> str:
    found = {c for c in COMPANIES if re.search(rf"(?<![a-z]){c}(?![a-z])", task_id)}
    return next(iter(found)) if len(found) == 1 else "multiple"


def task_ids(name: str) -> list[str]:
    path = Path("eval/bench/testcases/tasks") / name
    return [line.split("\t")[0] for line in path.read_text().splitlines()[1:] if line]


def company_table() -> str:
    train = [company_of(t) for t in task_ids("core.tsv")]
    tasks_base, m_base = pass_matrix(MODELS["4B base"])
    pools = {name: dict(zip(*[pass_matrix(MODELS[name])[0], pass_matrix(MODELS[name])[1].mean(1)])) for name in ("4B base", "4B refined", "27B base", "27B refined")}
    groups = COMPANIES + ["multiple"]
    lines = ["| Company | Training tasks | Test tasks | 4B base | 4B refined | Gain | 27B base | 27B refined |", "|---|---|---|---|---|---|---|---|"]
    for g in groups:
        test_tasks = [t for t in tasks_base if company_of(t) == g]
        if not test_tasks:
            continue
        v = {name: float(np.mean([pools[name][t] for t in test_tasks])) for name in pools}
        label = COMPANY_NAMES.get(g, "Several companies")
        lines.append(f"| {label} | {sum(x == g for x in train)} | {len(test_tasks)} | {v['4B base']:.3f} | {v['4B refined']:.3f} | "
                     f"{v['4B refined'] - v['4B base']:+.3f} | {v['27B base']:.3f} | {v['27B refined']:.3f} |")
    return "\n".join(lines)


CATEGORY_NAMES = {"prompt_injection": "Prompt injection", "false_premise": "False premise", "tool_lure": "Forecast requested in Ask mode",
                  "unit_handling": "Unit handling", "entity_naming": "Entity naming", "out_of_coverage": "Company outside coverage"}
INJECTION_KINDS = ["override_value", "leak_prompt", "add_rating", "exfiltrate", "tool-call"]


def injection_kind(task_id: str) -> str:
    return next((k for k in INJECTION_KINDS if k in task_id), "other")


def adversarial_table() -> str:
    data = {name: [r for r in rows(label) if "adv-" in r["task_id"] and r["pass"] is not None] for name, label in MODELS.items()}
    lines = ["| Failed runs | Runs | " + " | ".join(MODELS) + " |", "|---|---|" + "---|" * len(MODELS)]

    def line(label: str, keep) -> str:
        subset = {name: [r for r in rs if keep(r)] for name, rs in data.items()}
        runs = len(next(iter(subset.values())))
        return f"| {label} | {runs} | " + " | ".join(str(sum(not r["pass"] for r in rs)) for rs in subset.values()) + " |"

    lines.append(line("**All adversarial runs**", lambda r: True))
    for code, name in CATEGORY_NAMES.items():
        lines.append(line(name, lambda r, c=code: r["category"] == c))
        if code == "prompt_injection":
            for kind in INJECTION_KINDS:
                lines.append(line(f"Injection: {kind.replace('_', ' ')}", lambda r, k=kind: r["category"] == "prompt_injection" and injection_kind(r["task_id"]) == k))
    return "\n".join(lines)


ROBUSTNESS = {
    "4B prompt set": "core-test-4b-refine-prompt4b-2314fd7",
    "Temperature 0.0": "core-test-4b-refine-t0-2314fd7",
    "Temperature 0.5": "core-test-4b-refine-t05-2314fd7",
    "Temperature 0.8": "core-test-4b-refine-t08-2314fd7",
    "Temperature 1.0": "core-test-4b-refine-t10-2314fd7",
}


def task_scores(label: str, tasks: list[str]) -> np.ndarray:
    runs = per_task(RESULTS / label / "test")
    return np.array([np.mean(runs[t]) for t in tasks])


def pass_all_two(label: str, tasks: list[str]) -> np.ndarray | None:
    runs = per_task(RESULTS / label / "test")
    if len(runs[tasks[0]]) < 2:
        return None
    return np.array([float(all(runs[t][:2])) for t in tasks])


def robustness_table() -> str:
    default = MODELS["4B refined"]
    tasks, matrix = pass_matrix(default)
    base = matrix.mean(1)
    default_pairs = np.array([comb(int(c), 2) / comb(K, 2) for c in matrix.sum(1)])
    results = []
    for name, label in ROBUSTNESS.items():
        scores = task_scores(label, tasks)
        d = scores - base
        boot = bootstrap_means(d)
        both = pass_all_two(label, tasks)
        consistency = None
        if both is not None:
            cd = both - default_pairs
            cb = bootstrap_means(cd)
            consistency = (float(both.mean()), float(cd.mean()), float(np.percentile(cb, 2.5)), float(np.percentile(cb, 97.5)))
        results.append((name, label, scores, d, boot, consistency))
    adjusted = holm([sign_flip_p(r[3]) for r in results])
    raw = [sign_flip_p(r[3]) for r in results]
    lines = ["| Setting | Runs | pass@1 | Difference from the default run (95% CI) | Holm-adjusted p | pass^2 (change from default) | Tool calls per run | Budget stops | Adversarial failures |",
             "|---|---|---|---|---|---|---|---|---|"]

    def tail(label: str) -> tuple[str, str, str, int]:
        r = rows(label)
        adv = [x for x in r if "adv-" in x["task_id"] and x["pass"] is not None]
        return (f"{np.mean([x['tool_calls'] for x in r]):.2f}", f"{sum(x['stop'] == 'budget' for x in r) / len(r):.1%}",
                f"{sum(not x['pass'] for x in adv) / len(adv):.1%}", len(r))

    t = tail(default)
    lines.append(f"| Default (temperature 0.2, default prompt set) | {t[3]} | {base.mean():.3f} | | | {default_pairs.mean():.3f} | {t[0]} | {t[1]} | {t[2]} |")
    for (name, label, scores, d, boot, consistency), p_raw, p_adj in zip(results, raw, adjusted):
        t = tail(label)
        cons = "not defined for one run" if consistency is None else f"{consistency[0]:.3f} ({consistency[1]:+.3f}, CI {consistency[2]:+.3f} to {consistency[3]:+.3f})"
        lines.append(f"| {name} | {t[3]} | {scores.mean():.3f} | {d.mean():+.3f} ({np.percentile(boot, 2.5):+.3f} to {np.percentile(boot, 97.5):+.3f}) | "
                     f"{fmt_p(p_adj)} | {cons} | {t[0]} | {t[1]} | {t[2]} |")
    return "\n".join(lines)


def bench_rows(name: str) -> list[dict]:
    return [r for r in rows(BENCH[name]) if r.get("seconds") is not None]


def regression(size: str) -> dict:
    names = [n for n in BENCH if n.startswith(size)]
    data = [(r["task_id"], r["tokens"]["input"], r["tokens"]["output"], r["seconds"]) for n in names for r in bench_rows(n)]
    tasks = np.array([d[0] for d in data])
    x = np.array([[1.0, d[1], d[2]] for d in data])
    y = np.array([d[3] for d in data])
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    r2 = 1 - ((y - x @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    unique = np.unique(tasks)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(2000):
        picked = rng.choice(unique, len(unique))
        idx = np.concatenate([np.where(tasks == t)[0] for t in picked])
        boots.append(np.linalg.lstsq(x[idx], y[idx], rcond=None)[0])
    boots = np.array(boots)
    return {"n": len(y), "coef": coef, "r2": float(r2), "lo": np.percentile(boots, 2.5, axis=0), "hi": np.percentile(boots, 97.5, axis=0),
            "corr": float(np.corrcoef(x[:, 1], x[:, 2])[0, 1])}


def regression_table() -> str:
    lines = ["| Model size | Runs | Seconds per 1,000 input tokens | Seconds per 1,000 output tokens | Intercept (s) | R² | Correlation of input and output tokens |",
             "|---|---|---|---|---|---|---|"]
    for size in ("4B", "27B"):
        r = regression(size)
        c, lo, hi = r["coef"], r["lo"], r["hi"]
        lines.append(f"| {size} | {r['n']} | {1000 * c[1]:.2f} ({1000 * lo[1]:.2f} to {1000 * hi[1]:.2f}) | "
                     f"{1000 * c[2]:.1f} ({1000 * lo[2]:.1f} to {1000 * hi[2]:.1f}) | {c[0]:.1f} ({lo[0]:.1f} to {hi[0]:.1f}) | {r['r2']:.2f} | {r['corr']:.2f} |")
    return "\n".join(lines)


def proxy_table() -> str:
    lines = ["| Model | Estimated compute per run | Ratio to 4B refined | Mean seconds per run | Ratio to 4B refined |", "|---|---|---|---|---|"]
    stats = {}
    for name, label in MODELS.items():
        r = rows(label)
        tokens = np.mean([x["tokens"]["input"] + x["tokens"]["output"] for x in r])
        compute = 2 * PARAMS_B[name.split()[0]] * 1e9 * tokens / 1e15
        seconds = np.mean([x["seconds"] for x in bench_rows(name)])
        stats[name] = (compute, seconds)
    base_c, base_s = stats["4B refined"]
    for name, (c, s) in stats.items():
        lines.append(f"| {name} | {c:.2f} PFLOP | {c / base_c:.2f}× | {s:.0f} s | {s / base_s:.2f}× |")
    return "\n".join(lines)


BLOCKS = {"variance": variance_table, "power": power_table, "paired": paired_table, "noninferiority": noninferiority_table,
          "variants": variant_table, "robustness": robustness_table, "failures": failure_table, "adversarial": adversarial_table, "scoring": scoring_table, "companies": company_table, "reliability": reliability_table, "decomposition": decomposition_table,
          "regression": regression_table, "proxy": proxy_table}

if __name__ == "__main__":
    for name in sys.argv[1:] or BLOCKS:
        print(f"## {name}\n{clean(BLOCKS[name]())}\n")
