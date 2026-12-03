import argparse
import json
import os
import re
import sys
from pathlib import Path

from verify import AGENT_REPO, REVIEW_DIR, load_cases


sys.path.insert(0, str(AGENT_REPO / "src"))
os.environ.setdefault("ERA_COMPANIES", str(AGENT_REPO / "companies.yaml"))
os.environ.setdefault("ERA_TELEMETRY", "0")

from era_agent.agent.tools import Toolbox  # noqa: E402
from era_agent.asof import AsOf  # noqa: E402
from era_agent.research.book import Book  # noqa: E402
from era_agent.store import Store  # noqa: E402

from data import DEFAULT_AS_OF, AgentData  # noqa: E402

REPLAYABLE = {"financials", "company_kpis", "guidance", "model_view", "compare_peers", "variance_review"}
MAX_OUTPUT_CHARS = 6000
REL_TOL = 0.005


class Replayer:
    def __init__(self, data: AgentData):
        self.data = data
        self.db = Path(data.db.execute("pragma database_list").fetchone()[2])
        self.books: dict[str, Book] = {}

    def toolbox(self, as_of: str) -> Toolbox:
        store = Store(self.db, AsOf.of(as_of))
        book = self.books.setdefault(as_of, Book(store))
        return Toolbox(store, None, None, "research", book)

    def steps(self, case: dict) -> list[dict]:
        steps = list(case.get("trajectory", {}).get("ordered") or [])
        for turn in case.get("turns") or []:
            steps += [{"tool": tool} for tool in turn.get("expected_tools", [])]
        steps = [s for s in steps if s["tool"] in REPLAYABLE]
        if not any(s["tool"] == "variance_review" for s in steps) and any(as_of(case).replace("-", "\\-") not in p for p in ref_patterns(case)):
            steps.append({"tool": "variance_review", "probe": True})
        if not any(s["tool"] == "compare_peers" for s in steps):
            steps.append({"tool": "compare_peers", "probe": True})
        return [filled | {"probe": s.get("probe", False)} for s in steps for filled in self.fill(case, s)]

    def fill(self, case: dict, step: dict) -> list[dict]:
        args = dict(step.get("args") or {})
        if step.get("periods") and step["tool"] in ("financials", "company_kpis"):
            args["periods"] = step["periods"]
        patterns = ref_patterns(case)
        if step["tool"] == "compare_peers" and "metric" not in args:
            metrics = {m for p in patterns for m in re.findall(r"val-base:(\w+)", p)}
            return [{"tool": "compare_peers", "args": args | {"metric": m}} for m in sorted(metrics)]
        if step["tool"] == "compare_peers":
            return [{"tool": step["tool"], "args": args}]
        if step["tool"] == "financials" and "metric" not in args:
            args["metric"] = "revenue"
        if step["tool"] == "variance_review" and "period" not in args:
            periods = re.findall(r"20\d\dQ[1-4]", " ".join(patterns) + " " + case.get("question", ""))
            args["period"] = periods[0] if periods else None
        companies = [args["company"]] if "company" in args else case.get("companies") or []
        if step["tool"] == "variance_review" and not args["period"]:
            return [{"tool": "variance_review", "args": args | {"company": c, "period": self.last_reported(c, as_of(case))}}
                    for c in companies]
        return [{"tool": step["tool"], "args": args | {"company": c}} for c in companies]

    def last_reported(self, ticker: str, as_of: str) -> str | None:
        quarters = [f"{y}Q{q}" for y in range(2024, 2028) for q in range(1, 5)]
        released = [p for p in quarters if (self.data.release_date(ticker, p) or "9999") <= as_of]
        return released[-1] if released else None

    def run(self, case: dict) -> list[dict]:
        box = self.toolbox(as_of(case))
        outputs = []
        for step in self.steps(case):
            try:
                result = box.call(step["tool"], step["args"])
            except Exception as error:
                result = {"error": repr(error)}
            outputs.append({"tool": step["tool"], "args": step["args"], "result": result, "probe": step["probe"]})
        return outputs

    def model_refs(self, case: dict, outputs: list[dict]) -> set[str]:
        refs = set(re.findall(r"(?:model|kpi|var|guide):[\w:.\-]+", json.dumps([o["result"] for o in outputs], default=str)))
        box = self.toolbox(as_of(case))
        for ticker in case.get("companies") or self.data.tickers:
            try:
                model = box.book.base(ticker).model
                valuation = box.book.valuation(ticker)
            except Exception:
                continue
            refs |= {f"model:{ticker}:{box.book.as_of}:base:{line.name}.{col}" for line in model.lines for col in model.columns}
            fields = [valuation, valuation.get("multiples") or valuation.get("multiples_2027e") or {},
                      (valuation.get("scenarios") or {}).get("base") or {}]
            refs |= {f"model:{ticker}:{box.book.as_of}:val-base:{key}" for where in fields for key in where}
            refs |= set(re.findall(r"(?:model|kpi|var|guide):[\w:.\-]+", json.dumps(valuation.get("refs"), default=str)))
        return refs

def as_of(case: dict) -> str:
    return case.get("as_of") or DEFAULT_AS_OF


def numbers(obj) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, str):
        return [float(m.replace(",", "")) for m in re.findall(r"-?\d[\d,]*\.?\d*", obj)]
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in numbers(v)]
    if isinstance(obj, list):
        return [n for v in obj for n in numbers(v)]
    return []


def close(a: float, b: float) -> bool:
    return abs(a - b) <= max(abs(b) * REL_TOL, 0.011)


def fact_problems(data: AgentData, case: dict) -> list[str]:
    ids = (case.get("evidence") or {}).get("fact_ids") or []
    if not ids:
        return []
    problems = []
    rows = {}
    for fid in ids:
        row = data.db.execute("select value, unit, filed from facts where id=?", (fid,)).fetchone()
        if not row:
            problems.append(f"fact {fid} missing")
            continue
        value, unit, filed = row
        rows[fid] = value if unit == "USD/shares" else value / 1e6
        if filed > as_of(case):
            problems.append(f"fact {fid} filed {filed} after as-of {as_of(case)}")
    facts = list(rows.values())
    derived = {"growth": lambda f: (f[1] / f[0] - 1) * 100, "operating margin": lambda f: f[1] / f[0] * 100,
               "Q4 = FY - 9M": lambda f: f[0] - f[1]}
    if len(facts) == 4:
        derived["revenue growth y/y"] = lambda f: ((f[2] - f[3]) / (f[0] - f[1]) - 1) * 100
    else:
        derived["revenue growth y/y"] = derived["growth"]
    for v in case["answer"].get("values") or []:
        if not isinstance(v.get("value"), (int, float)):
            continue
        rule = derived.get(v.get("label"))
        expected = [rule(facts)] if rule and len(facts) in (2, 4) else facts
        if not any(close(v["value"], e) for e in expected):
            problems.append(f"gold {v.get('label') or ''} {v['value']} != facts {[round(e, 2) for e in expected]}")
    return problems


def value_problems(case: dict, outputs: list[dict]) -> list[str]:
    seen = numbers([o["result"] for o in outputs])
    problems = []
    for v in case["answer"].get("values") or []:
        if not isinstance(v.get("value"), (int, float)) or v.get("unit") == "percent":
            continue
        if not any(close(v["value"], n) or close(v["value"], n / 1e6) for n in seen):
            problems.append(f"gold {v['value']} {v.get('unit')} not in replayed tool output")
    return problems


def ref_patterns(case: dict) -> list[str]:
    patterns = list(case.get("expected_refs") or [])
    patterns += [r for p in case.get("parts") or [] for r in p.get("expected_refs") or []]
    patterns += [r for t in case.get("turns") or [] for r in t.get("expected_refs") or []]
    return patterns


def ref_problems(case: dict, available: set[str]) -> list[str]:
    def resolvable(pattern: str) -> bool:
        base = re.sub(r"(val-)?scratch-\\d\+", lambda m: f"{m.group(1) or ''}base", pattern)
        return any(re.fullmatch(base, r) for r in available)
    return [f"ref {p} matches nothing the tools can cite at as-of {as_of(case)}" for p in ref_patterns(case) if not resolvable(p)]


def check(replayer: Replayer, case: dict) -> dict:
    outputs = replayer.run(case)
    errors = [f"{o['tool']} error: {o['result']['error']}" for o in outputs if not o["probe"] and isinstance(o["result"], dict) and "error" in o["result"]]
    problems = fact_problems(replayer.data, case)
    if not case.get("evidence", {}).get("fact_ids") and outputs and not errors:
        problems += value_problems(case, outputs)
    has_refs = bool(ref_patterns(case))
    if has_refs:
        problems += ref_problems(case, replayer.model_refs(case, outputs))
    checked = bool(case.get("evidence", {}).get("fact_ids") or has_refs
                   or (outputs and not errors and case["answer"].get("values")))
    status = "fail" if problems or errors else "pass" if checked else "evidence_only"
    evidence = json.dumps(outputs, ensure_ascii=False, default=str)[:MAX_OUTPUT_CHARS]
    return {"id": case["id"], "status": status, "problems": problems + errors, "tool_evidence": evidence}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", type=Path, help="file with one case id per line")
    parser.add_argument("--out", default="replay.jsonl")
    args = parser.parse_args()
    cases = load_cases(["dev", "test"])
    if args.ids:
        wanted = {line.split("\t")[0].strip() for line in args.ids.open() if line.strip() and not line.startswith("#")}
        cases = [c for c in cases if c["id"] in wanted]
    replayer = Replayer(AgentData(AGENT_REPO))
    with (REVIEW_DIR / args.out).open("w") as sink:
        for i, case in enumerate(cases, 1):
            result = check(replayer, case)
            sink.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(cases)}] {case['id']} {result['status']} {'; '.join(result['problems'])[:160]}", flush=True)


if __name__ == "__main__":
    main()
