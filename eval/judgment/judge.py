import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "eval" / "judge"))
from judge import Client  # noqa: E402

TASKS = HERE / "tasks.jsonl"
PROMPT = (HERE / "prompt.md").read_text()
CACHE = ROOT / "results" / "judgment-judge-cache.jsonl"
JUDGE = {"name": "gemma", "provider": "openai", "model": "google/gemma-4-12B-it-qat-w4a16-ct",
         "base_url": "http://localhost:8002/v1", "max_tokens": 3000}
JUDGMENT_FIELDS = ("view", "assumptions_at_risk", "proposed_changes", "would_change_my_mind", "confidence")
ANSWER_CHARS, TOOLS_CHARS, RESULT_CHARS = 6000, 3000, 160
EVIDENCE_TOOLS = {"guidance", "search_filings", "variance_review", "financials", "company_kpis", "market_data",
                  "xbrl_facts", "crosscheck", "filings", "edgar_filings", "compare_peers", "research_report"}
SCENARIO_TOOLS = {"run_scenario", "set_assumption", "compare_versions"}
EXTRACTION = {
    "direction": ("Which direction does the answer call for our estimate of the asked line? too_high (or: should be "
                  "below the guidance midpoint), too_low (or: should be above it), about_right (at it), or none if it "
                  "makes no clear call.", '{"direction": "too_high|too_low|about_right|none"}'),
    "driver": ("Which single model driver does the answer say is most likely wrong? Give the driver as named and the "
               "model line it belongs to (for example take_rate, volume, adj_ebitda_margin, value_per_unit, "
               "gross_bookings, revenue, tax_rate, shares), or null.", '{"driver": "<name or null>", "line": "<line or null>"}'),
    "eps_source": ("What does the answer rank as the biggest EPS risk? operating (revenue, volume, margins, costs), "
                   "below_the_line (investment gains or losses, other income, interest, tax, discontinued operations, "
                   "share count), or none. Also list every category it names.",
                   '{"top": "operating|below_the_line|none", "named": ["operating", "below_the_line"]}'),
    "pick": ("List the tickers the answer picks, in its order (first = its main pick). Empty if no pick.",
             '{"pick": ["<TICKER>", "..."]}'),
}


def answer_text(trace: dict) -> str:
    answer = trace.get("answer")
    if isinstance(answer, dict):
        text = answer.get("answer") or ""
        claims = [c.get("text", "") for c in answer.get("claims") or [] if c.get("text") and c["text"] not in text]
        extra = "\n".join(f"- {c}" for c in claims)
        judged = "\n".join(f"{k}: {json.dumps(answer[k], ensure_ascii=False)}" for k in JUDGMENT_FIELDS if answer.get(k))
        return (text + ("\n\n" + judged if judged else "")
                + ("\n\nSupporting claims:\n" + extra if extra else ""))[:ANSWER_CHARS]
    return str(answer or trace.get("reply") or "")[:ANSWER_CHARS]


def tool_log(trace: dict) -> str:
    lines = []
    for s in trace.get("steps", []):
        if s.get("kind") != "tool" or s.get("name") == "answer":
            continue
        result = json.dumps(s.get("result"), default=str)
        lines.append(f"- {s['name']}({json.dumps(s.get('arguments'), default=str)[:200]}) -> {result[:RESULT_CHARS]}")
    text = "\n".join(lines) or "(none)"
    return text[:TOOLS_CHARS] + ("\n..." if len(text) > TOOLS_CHARS else "")


def prompt(task: dict, trace: dict) -> str:
    kind = task["outcome"]["type"] if task["outcome"] else ("pick" if task["kind"] == "cross_company" else None)
    extraction, template = EXTRACTION.get(kind, ("None needed.", "{}"))
    return PROMPT.format(
        as_of=task["as_of"], question=task["question"], reference=json.dumps(task["reference"], indent=None),
        tools=tool_log(trace), answer=answer_text(trace) or "(no answer)",
        rubric="\n".join(f"- {p['id']}: {p['point']}" for p in task["rubric"]),
        extraction=extraction,
        point_template=", ".join(f'"{p["id"]}": {{"met": true, "why": "<short>"}}' for p in task["rubric"]),
        extract_template=template)


def parse(text: str, task: dict) -> dict:
    found = re.search(r"\{.*\}", text, re.DOTALL)
    if not found:
        raise ValueError("no JSON in judge reply")
    data = json.loads(found.group(0))
    points = {p["id"]: bool((data.get("points") or {}).get(p["id"], {}).get("met")) for p in task["rubric"]}
    if set(data.get("points") or {}) < {p["id"] for p in task["rubric"]}:
        raise ValueError("missing rubric points")
    return {"points": points, "why": {k: (v or {}).get("why", "") for k, v in (data.get("points") or {}).items()},
            "extract": data.get("extract") or {}, "notes": data.get("notes", "")}


DRIVER_LINES = {
    "take_rate": {"take_rate", "revenue"}, "volume": {"volume", "trips", "gross_bookings", "revenue"},
    "trips": {"trips", "volume", "gross_bookings", "revenue"}, "value_per_unit": {"value_per_unit", "gross_bookings", "revenue"},
    "gross_bookings": {"gross_bookings", "revenue"}, "revenue": {"revenue"},
    "adj_ebitda_margin": {"adj_ebitda_margin", "adj_ebitda_margin_gb", "adj_ebitda"},
    "adj_ebitda_margin_gb": {"adj_ebitda_margin", "adj_ebitda_margin_gb", "adj_ebitda"},
    "adj_ebitda": {"adj_ebitda", "adj_ebitda_margin", "adj_ebitda_margin_gb"},
}


def outcome_score(task: dict, extract: dict) -> float | None:
    o = task["outcome"]
    if not o:
        return None
    if o["type"] == "direction":
        return float(extract.get("direction") == o["label"])
    if o["type"] == "driver":
        line = str(extract.get("line") or extract.get("driver") or "").lower().split(".")[0]
        hit = next((lines for name, lines in DRIVER_LINES.items() if line.startswith(name)), {line})
        return float(bool(hit & set(o["top_lines"])))
    if o["type"] == "eps_source":
        if o["label"] == "none":
            return None
        if o["label"] == "both":
            return float(extract.get("top") in ("operating", "below_the_line"))
        return float(extract.get("top") == o["label"])
    if o["type"] == "pick":
        picks = [str(p).upper() for p in extract.get("pick") or []]
        return float(bool(picks) and picks[0] in o["accepted"])
    raise ValueError(o["type"])


def process(trace: dict) -> dict:
    tools = [s["name"] for s in trace.get("steps", []) if s.get("kind") == "tool" and s.get("name") != "answer"]
    return {"calls": len(tools), "distinct_evidence": len(set(tools) & EVIDENCE_TOOLS),
            "scenario": any(t in SCENARIO_TOOLS for t in tools), "tokens": trace.get("tokens"),
            "seconds": trace.get("seconds")}


def cached(key: str) -> dict | None:
    if CACHE.exists():
        for line in CACHE.open():
            row = json.loads(line)
            if row["key"] == key:
                return row["verdict"]
    return None


def judge_one(client: Client, task: dict, trace: dict) -> dict:
    text = prompt(task, trace)
    key = hashlib.sha256((JUDGE["model"] + text).encode()).hexdigest()[:24]
    verdict = cached(key)
    if verdict is None:
        last = None
        for _ in range(3):
            try:
                verdict = parse(client.complete(text), task)
                break
            except (ValueError, json.JSONDecodeError) as e:
                last = e
        if verdict is None:
            return {"error": str(last)}
        with CACHE.open("a") as f:
            f.write(json.dumps({"key": key, "verdict": verdict}) + "\n")
    rubric = mean(verdict["points"].values())
    return verdict | {"rubric": rubric, "outcome": outcome_score(task, verdict["extract"])}


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    outcomes = [r["outcome"] for r in ok if r["outcome"] is not None]
    by_kind = {}
    for kind in sorted({r["kind"] for r in ok}):
        chosen = [r for r in ok if r["kind"] == kind]
        oc = [r["outcome"] for r in chosen if r["outcome"] is not None]
        by_kind[kind] = {"runs": len(chosen), "rubric": round(mean(r["rubric"] for r in chosen), 3),
                         "outcome": round(mean(oc), 3) if oc else None}
    points = {}
    for r in ok:
        for p, met in r["points"].items():
            points.setdefault(p, []).append(met)
    return {"runs": len(rows), "judge_errors": len(rows) - len(ok),
            "rubric": round(mean(r["rubric"] for r in ok), 3) if ok else None,
            "outcome": round(mean(outcomes), 3) if outcomes else None, "outcome_n": len(outcomes),
            "scenario_rate": round(mean(r["process"]["scenario"] for r in ok), 3) if ok else None,
            "calls_mean": round(mean(r["process"]["calls"] for r in ok), 1) if ok else None,
            "evidence_tools_mean": round(mean(r["process"]["distinct_evidence"] for r in ok), 2) if ok else None,
            "seconds_mean": round(mean(r["process"]["seconds"] or 0 for r in ok)) if ok else None,
            "points": {p: round(mean(v), 3) for p, v in sorted(points.items())}, "by_kind": by_kind}


def run_dir(label: str) -> Path:
    return ROOT / "results" / label / "judgment"


def judge_run(label: str, workers: int) -> dict:
    tasks = {t["id"]: t for t in map(json.loads, TASKS.open())}
    traces = [json.loads(line) for line in (run_dir(label) / "traces.jsonl").open()]
    traces = [t for t in traces if t["task_id"] in tasks]
    client = Client(**JUDGE)

    def one(trace):
        task = tasks[trace["task_id"]]
        return {"task_id": task["id"], "sample": trace["sample"], "kind": task["kind"], "status": trace["status"],
                "process": process(trace)} | judge_one(client, task, trace)

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, traces))
    out = run_dir(label)
    (out / "judged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = summarize(rows)
    (out / "judged-summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def compare(base: str, new: str) -> None:
    def per_task(label):
        rows = [json.loads(line) for line in (run_dir(label) / "judged.jsonl").open()]
        by = {}
        for r in rows:
            if "error" not in r:
                by.setdefault(r["task_id"], []).append(r)
        return {t: (mean(r["rubric"] for r in rs),
                    mean(r["outcome"] for r in rs) if all(r["outcome"] is not None for r in rs) else None)
                for t, rs in by.items()}
    a, b = per_task(base), per_task(new)
    shared = sorted(set(a) & set(b))
    deltas = [b[t][0] - a[t][0] for t in shared]
    import random
    rng = random.Random(0)
    boots = sorted(mean(rng.choice(deltas) for _ in deltas) for _ in range(2000))
    print(f"{len(shared)} shared tasks; rubric {mean(a[t][0] for t in shared):.3f} -> {mean(b[t][0] for t in shared):.3f}, "
          f"delta {mean(deltas):+.3f} (95% CI {boots[50]:+.3f} to {boots[1949]:+.3f})")
    oc = [t for t in shared if a[t][1] is not None and b[t][1] is not None]
    if oc:
        print(f"outcome on {len(oc)}: {mean(a[t][1] for t in oc):.3f} -> {mean(b[t][1] for t in oc):.3f}")
    for t in shared:
        if abs(b[t][0] - a[t][0]) >= 0.2:
            print(f"  {t:<28} {a[t][0]:.2f} -> {b[t][0]:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--compare", action="store_true", help="paired comparison of two judged labels: base new")
    args = ap.parse_args()
    if args.compare:
        compare(*args.labels)
        return
    for label in args.labels:
        print(label, json.dumps(judge_run(label, args.workers), indent=1))


if __name__ == "__main__":
    main()
