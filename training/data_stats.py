import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from stats import cluster_ci, paired_bootstrap, per_task

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "eval/bench/testcases/tasks"
TEACHER = ["full-dev-teacher-2314fd7", "dev-teacher-fill-2314fd7", "dev-teacher-fill2-2314fd7", "core-teacher-topup-2314fd7"]
STUDENT = ROOT / "results/dev-4b-base-2314fd7/dev"
SFT = ROOT / "training/data/sft-core.jsonl"


def ids(name):
    return {l.split("\t")[0] for l in (TASKS / name).read_text().splitlines()[1:]}


def assistant_text(msg):
    calls = [json.dumps(c["function"]) for c in msg.get("tool_calls") or []]
    return (msg.get("content") or "") + "".join(calls)


def token_weighting(rows, tok):
    per_conv = []
    for r in rows:
        turns = [len(tok(assistant_text(m)).input_ids) for m in r["messages"] if m["role"] == "assistant"]
        per_conv.append((r["mode"], r["level"], sum(turns), len(turns)))
    total = sum(n for _, _, n, _ in per_conv)
    schemes = {
        "per token": lambda n, k: n,
        "per assistant turn": lambda n, k: k,
        "per conversation": lambda n, k: 1,
        "sqrt(tokens)": lambda n, k: n ** 0.5,
    }
    out = {"total_loss_tokens": total, "conversations": len(per_conv)}
    for group_ix, group in ((0, "mode"), (1, "level")):
        table = {}
        for name, w in schemes.items():
            agg = defaultdict(float)
            for c in per_conv:
                agg[c[group_ix]] += w(c[2], c[3])
            s = sum(agg.values())
            table[name] = {k: round(v / s, 3) for k, v in sorted(agg.items())}
        out[f"share_by_{group}"] = table
    lens = np.array([n for _, _, n, _ in per_conv])
    out["tokens_per_conversation"] = {p: int(np.percentile(lens, p)) for p in (50, 90, 99, 100)}
    out["top10pct_share"] = round(float(np.sort(lens)[::-1][: len(lens) // 10].sum() / total), 3)
    return out


def pooled(run_dirs, core):
    out = defaultdict(list)
    for d in run_dirs:
        for t, v in per_task(d, core).items():
            out[t] += v
    return out


def by_group(teacher, student, key, meta):
    groups = defaultdict(set)
    for t in teacher:
        for g in key(meta[t]):
            groups[g].add(t)
    rows = {}
    for g, ts in sorted(groups.items()):
        a = {t: teacher[t] for t in ts if t in student}
        b = {t: student[t] for t in ts if t in student}
        tm, tlo, thi = cluster_ci(a)
        sm, slo, shi = cluster_ci(b)
        pb = paired_bootstrap(b, a)
        rows[g] = {"tasks": len(a), "teacher": [round(tm, 3), round(tlo, 3), round(thi, 3)],
                   "student": [round(sm, 3), round(slo, 3), round(shi, 3)],
                   "gap": round(pb["diff"], 3), "gap_ci": [round(x, 3) for x in pb["ci"]]}
    return rows


def mode_company_test(student, meta):
    from scipy.stats import chi2_contingency
    out = {}
    for name, key in (("mode", lambda m: [m["mode"]]), ("company", lambda m: m["companies"][:1] if len(m["companies"]) == 1 else [])):
        cats = sorted({g for t in student for g in key(meta[t])})
        table = np.array([[sum(sum(v) for t, v in student.items() if key(meta[t]) == [c]),
                           sum(len(v) - sum(v) for t, v in student.items() if key(meta[t]) == [c])] for c in cats])
        chi2, p, dof, _ = chi2_contingency(table)
        out[f"student pass rate differs by {name} (chi2, single-company tasks for company)"] = {"chi2": round(chi2, 1), "dof": dof, "p": float(f"{p:.2g}")}
    return out


def main():
    meta = {t["id"]: t for f in ("dev.jsonl", "test.jsonl") for t in map(json.loads, (TASKS / f).open())}
    core = ids("core.tsv")
    teacher = pooled([ROOT / "results" / r / "dev" for r in TEACHER], core)
    student = per_task(STUDENT, core)
    report = {"overall": {"teacher": cluster_ci(teacher), "student": cluster_ci(student), "teacher_minus_student": paired_bootstrap(student, teacher)}}
    report["by_mode"] = by_group(teacher, student, lambda m: [m["mode"]], meta)
    report["by_company"] = by_group(teacher, student, lambda m: m["companies"], meta)
    report["tests"] = mode_company_test(student, meta)
    rows = [json.loads(l) for l in SFT.open()]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    report["token_weighting"] = token_weighting(rows, tok)
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
