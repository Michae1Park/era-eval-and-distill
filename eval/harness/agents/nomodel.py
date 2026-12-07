import json
import re

from agents.era import EraAgent

FINANCIALS = {"revenue": "revenue", "net income": "net_income", "operating income": "operating_income",
              "eps": "eps_diluted", "earnings per share": "eps_diluted", "free cash flow": "free_cash_flow",
              "sales and marketing": "sales_and_marketing_expense", "operating cash flow": "operating_cash_flow"}
KPIS = {"gross bookings": "gross_bookings", "adjusted ebitda": "adj_ebitda", "ebitda": "adj_ebitda", "gtv": "gtv",
        "gross transaction value": "gtv", "rides": "rides", "trips": "trips", "room nights": "room_nights",
        "nights": "nights", "orders": "orders", "active riders": "active_riders", "free cash flow": "free_cash_flow"}
PERIOD_PATTERNS = ((re.compile(r"\bQ([1-4])\s*(?:of\s*)?(?:fiscal\s*)?(20\d\d)\b", re.I), lambda m: f"{m[2]}Q{m[1]}"),
                   (re.compile(r"\b(?:fiscal|FY)\s*(20\d\d)\b", re.I), lambda m: f"FY{m[1]}"))
MAX_CLAIMS = 40


class ScriptedModel:
    name = "no-model"

    def complete(self, messages, tools=None, system=None, max_tokens=None, tool_choice=None):
        from era_agent.models import Response, ToolCall

        if not tools:
            return Response("{}", [], 0, 0, 0.0, self.name, "stop")
        start = max(i for i, m in enumerate(messages) if m["role"] == "user" and "content" in m
                    and str(m["content"]).startswith("Question:"))
        question = str(messages[start]["content"]).removeprefix("Question:").strip()
        results = [m["content"] for m in messages[start:] if m["role"] == "tool"]
        if results or tool_choice == "none":
            return Response(_answer(results), [], 0, 0, 0.0, self.name, "stop")
        names = {spec.name for spec in tools}
        calls = [ToolCall(f"c{i}", name, args) for i, (name, args) in enumerate(_calls(question, names))]
        return Response("", calls, 0, 0, 0.0, self.name, "tool_use")

    def context_window(self):
        return None


def _companies(question: str) -> list[str]:
    from era_agent.corpus import resolve_company

    words = re.findall(r"[A-Za-z][\w.&'-]*", question)
    found = []
    for n in (3, 2, 1):
        for i in range(len(words) - n + 1):
            company = resolve_company(" ".join(words[i:i + n]))
            if company and company.ticker not in found:
                found.append(company.ticker)
    return found


def _periods(question: str) -> list[str]:
    return [fmt(m) for pattern, fmt in PERIOD_PATTERNS for m in pattern.finditer(question)]


def _calls(question: str, tools: set[str]) -> list[tuple[str, dict]]:
    text, companies, periods = question.lower(), _companies(question), _periods(question)
    with_periods = {"periods": periods} if periods else {}
    calls = [("search_filings", {"query": question, "companies": companies})] if companies else []
    for company in companies:
        calls += [("financials", {"company": company, "metric": m} | with_periods)
                  for m in sorted({v for k, v in FINANCIALS.items() if k in text})]
        calls += [("company_kpis", {"company": company, "metric": m} | with_periods)
                  for m in sorted({v for k, v in KPIS.items() if k in text})]
        if "guid" in text or "outlook" in text:
            calls.append(("guidance", {"company": company} | with_periods))
        if re.search(r"\b(our|we|forecast|estimate|model|target)\b", text):
            calls.append(("model_view", {"company": company}))
            calls.append(("research_report", {"company": company}))
        if "estimate" in text and "actual" in text:
            calls.append(("variance_review", {"company": company} | ({"period": periods[0]} if periods else {})))
    if companies and re.search(r"price target|valuation|multiple|ev/ebitda", text):
        calls.append(("compare_peers", {"companies": companies, "metric": "price_target"}))
    return [(name, args) for name, args in calls if name in tools]


def _rows(node, out: list[dict]) -> list[dict]:
    if isinstance(node, dict):
        if isinstance(node.get("id"), str) and isinstance(node.get("value"), (int, float)):
            out.append(node)
        for child in node.values():
            _rows(child, out)
    elif isinstance(node, list):
        for child in node:
            _rows(child, out)
    return out


def _answer(results: list[str]) -> str:
    rows = []
    for content in results:
        try:
            _rows(json.loads(content), rows)
        except ValueError:
            continue
    claims = [{"id": i, "text": f"{r['id']}: {r['value']} {r.get('unit', '')}", "value": r["value"],
               "unit": r.get("unit"), "company": r["id"].split(":")[1] if ":" in r["id"] else None,
               "period": r.get("period"), "chunk_ids": [r["id"]], "calculation": None}
              for i, r in enumerate(rows[:MAX_CLAIMS], 1)]
    text = "; ".join(f"{c['text']} [{c['id']}]" for c in claims) or "No data found."
    return json.dumps({"answer": text, "claims": claims, "table": None, "scope_notice": None, "abstained": not claims})


class NoModelAgent(EraAgent):
    name = "no-model"

    def _agent(self, task: dict, tool_set: str, injected: list, session=None):
        agent = super()._agent(task, tool_set, injected, session)
        agent.model = ScriptedModel()
        return agent
