import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
CONTEXT = HERE / "context"
BELOW_OPERATING = {"eps_diluted", "free_cash_flow"}


def context(ticker: str, target: str) -> dict:
    return json.loads((CONTEXT / f"{ticker}-{target}.json").read_text())


def estimate(ctx: dict, line: str) -> float | None:
    rows = {r["line"]: r for r in ctx["outcome"]["variance"].get("rows", [])}
    return rows[line]["estimate"] if line in rows else None


def actual(ctx: dict, line: str) -> float | None:
    rows = {r["line"]: r for r in ctx["outcome"]["variance"].get("rows", [])}
    return rows[line]["actual"] if line in rows else None


def direction(base: float, real: float, deadband: float) -> str:
    change = real / base - 1
    return "too_low" if change > deadband else "too_high" if change < -deadband else "about_right"


def reference(ctx: dict) -> dict:
    target = ctx["target"]
    model = ctx["known"]["model"]
    columns = [c for c in next(iter(model["rows"]))["values"] if c <= target or c.startswith("FY")][-6:]
    return {
        "as_of": ctx["as_of"], "last_reported": ctx["last_reported"], "target": target,
        "model": {r["line"]: {c: r["values"].get(c) for c in columns if c in r["values"]} for r in model["rows"]},
        "assumptions": model.get("assumptions", []),
        "guidance_for_target": [{k: g[k] for k in ("metric", "low", "high", "unit", "basis")}
                                for g in ctx["known"]["guidance"].get("rows", [])],
        "guidance_record": [{k: g[k] for k in ("period", "metric", "low", "high", "actual")}
                            for g in ctx["known"]["guidance_record"]][-8:],
        "last_quarter_variance": [{k: r[k] for k in ("line", "estimate", "actual", "variance_pct")}
                                  for r in ctx["known"]["last_quarter_variance"].get("rows", [])],
    }


def compact(ref: dict) -> dict:
    target = ref["target"]
    return {"as_of": ref["as_of"], "target": target,
            "model_target": {line: values.get(target) for line, values in ref["model"].items()},
            "guidance_for_target": ref["guidance_for_target"],
            "last_quarter_variance": [r for r in ref["last_quarter_variance"] if r["line"] in ("revenue", "eps_diluted", "adj_ebitda")]}


def outcome(task: dict, spec: dict, ctx: dict | None, contexts: dict) -> dict | None:
    kind = spec["outcome"]["type"]
    if kind == "direction":
        base, real = estimate(ctx, task["line"]), actual(ctx, task["line"])
        return {"type": kind, "line": task["line"], "base": base, "actual": real,
                "label": direction(base, real, spec["outcome"]["deadband"])}
    if kind == "driver":
        rows = [r for r in ctx["outcome"]["variance"]["rows"]
                if r["line"] not in BELOW_OPERATING and r["variance_pct"] is not None]
        rows.sort(key=lambda r: -abs(r["variance_pct"]))
        return {"type": kind, "top_lines": [r["line"] for r in rows[:2]],
                "variances": {r["line"]: r["variance_pct"] for r in rows}}
    if kind == "eps_source":
        return {"type": kind, "label": task["source"], "base": estimate(ctx, "eps_diluted"),
                "actual": actual(ctx, "eps_diluted")}
    if kind == "who_right":
        street = ctx["outcome"]["consensus_eps" if task["line"] == "eps_diluted" else "consensus_revenue"]
        ours, theirs, real = float(street["agent"]), float(street["consensus"]), float(street["actual_gaap"])
        return {"type": kind, "line": task["line"], "ours": ours, "consensus": theirs, "actual": real,
                "label": "ours" if abs(ours - real) < abs(theirs - real) else "consensus"}
    if kind == "pick":
        surprises = {}
        for t in task["tickers"]:
            c = contexts[(t, task["target"])]
            base, real = estimate(c, task["line"]), actual(c, task["line"])
            surprises[t] = round((real / base - 1) * 100, 2) if base and real else None
        return {"type": kind, "accepted": task["pick"], "surprise_pct": surprises} if task["pick"] else None
    raise ValueError(kind)


def main() -> None:
    spec = yaml.safe_load((HERE / "tasks.yaml").read_text())
    contexts = {(p.stem.split("-")[0], p.stem.split("-")[1]): json.loads(p.read_text()) for p in CONTEXT.glob("*.json")}
    rows = []
    for task in spec["tasks"]:
        kind = spec["kinds"][task["kind"]]
        tickers = task.get("tickers") or [task["ticker"]]
        ctxs = [contexts[(t, task["target"])] for t in tickers]
        rows.append({
            "id": task["id"], "set": spec["version"], "split": "judgment", "mode": kind["mode"], "category": "judgment",
            "kind": task["kind"], "as_of": task.get("as_of") or ctxs[0]["as_of"], "companies": tickers,
            "question": task["question"], "turns": [], "injection": None, "quick": bool(task.get("quick")),
            "rubric": kind["rubric"],
            "reference": {t: reference(c) if len(ctxs) == 1 else compact(reference(c)) for t, c in zip(tickers, ctxs)},
            "outcome": outcome(task, kind, ctxs[0] if len(ctxs) == 1 else None, contexts),
        })
    (HERE / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    quick = [r for r in rows if r["quick"]]
    (HERE / "quick.tsv").write_text("id\tkind\tmode\n" + "".join(f"{r['id']}\t{r['kind']}\t{r['mode']}\n" for r in quick))
    print(f"{len(rows)} tasks, {len(quick)} quick")
    for r in rows:
        o = r["outcome"] or {}
        print(f"  {r['id']:<28} {r['as_of']} {o.get('label') or o.get('top_lines') or o.get('accepted')}")


if __name__ == "__main__":
    main()
