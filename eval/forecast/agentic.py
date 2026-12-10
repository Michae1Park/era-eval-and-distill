import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import median

import yaml

ROOT = Path(__file__).resolve().parents[2]
AGENT = (ROOT / ".." / "equity-research-agent").resolve()
RESULTS = ROOT / "results" / "forecast"
DEFAULTS = (RESULTS / "o0-defaults-2026q1q3", RESULTS / "o0-defaults-2025")
OLD_AGENT = RESULTS / "teacher-v2-2026q1q3"
QUESTION = ("Forecast {name}'s {target} quarter. Our model's estimate for {target} is a mechanical baseline. "
            "Question its assumptions against the evidence, decide which ones to change and to what, test your "
            "changes with run_scenario for {target}, and list each change in proposed_changes (driver, from, to, "
            "scenario_version, why, evidence). If the evidence supports the baseline, say so and propose no change.")
NAMES = {"UBER": "Uber", "BKNG": "Booking Holdings", "ABNB": "Airbnb", "EXPE": "Expedia", "DASH": "DoorDash",
         "LYFT": "Lyft", "CART": "Instacart", "TRIP": "Tripadvisor"}
METRICS = ("revenue", "eps_diluted")
PER_SHARE = {"eps_diluted"}
BANDS = {"revenue": (0.02, 0.0), "eps_diluted": (0.10, 0.05)}
FAR_OFF = 3
RETRIES = 2


def street(metric: str) -> dict:
    name = "consensus.csv" if metric == "eps_diluted" else "consensus-revenue.csv"
    return {(r["ticker"], r["target"]): r for r in defaults_rows(name)}


def defaults_rows(name: str) -> list[dict]:
    return [r for run in DEFAULTS for r in csv.DictReader((run / name).open())]


def defaults_by_forecast() -> dict:
    return {(r["ticker"], r["target"], r["metric"]): r for r in defaults_rows("forecasts.csv")}


def old_agent() -> dict:
    found = defaultdict(list)
    for r in csv.DictReader((OLD_AGENT / "forecasts.csv").open()):
        if r["metric"] in METRICS:
            found[(r["ticker"], r["target"], r["metric"])].append(float(r["forecast"]))
    return {k: median(v) for k, v in found.items()}


def ensemble(runs: list[dict], defaults: dict[str, float]) -> dict[str, float]:
    named = {name for changes in runs for name in changes}
    kept = {}
    for name in named:
        base = defaults.get(name, 0.0)
        value = sum(changes.get(name, base) for changes in runs) / len(runs)
        if abs(value - base) > 1e-9:
            kept[name] = value
    return kept


def votes_of(runs: list[dict]) -> list[list[dict]]:
    votes = []
    for t in runs:
        why = {c.get("driver"): c for c in t["answer"].get("proposed_changes") or []}
        effects = {e["driver"]: e for e in t["effects"]}
        votes.append([{"driver": d, "to": v, "why": why.get(d, {}).get("why"),
                       "evidence": why.get(d, {}).get("evidence") or [],
                       "effect": {m: effects[d][m] for m in METRICS} if d in effects else None}
                      for d, v in t["changes"].items()])
    return votes


def views_of(runs: list[dict]) -> list[str]:
    return [f"{t['answer'].get('answer', '')} {t['answer'].get('view', '')}".strip()[:3000] for t in runs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="*")
    ap.add_argument("--subset", type=Path, help="TSV of ticker and target pairs; overrides tickers and targets")
    ap.add_argument("--label", required=True)
    ap.add_argument("--targets", nargs="+", default=["2026Q1", "2026Q2", "2026Q3"])
    ap.add_argument("--db", type=Path, default=AGENT / "data/v4-q3/bt/parent_child.db")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--votes", type=int, default=1)
    args = ap.parse_args()
    if args.subset:
        args.subset = args.subset.resolve()
    os.environ.setdefault("ERA_COMPANIES", str(ROOT / "eval/forecast/corpus/companies-q3.yaml"))
    out = RESULTS / args.label
    out.mkdir(parents=True, exist_ok=True)
    os.environ["ERA_TELEMETRY"] = "1"
    os.environ["ERA_TELEMETRY_DB"] = str(out / "telemetry.db")
    os.chdir(AGENT)
    sys.path.insert(0, str(AGENT / "src"))
    from era_agent import telemetry
    from era_agent.agent.factory import RESEARCH, agent_factory
    from era_agent.agent.review import drivers
    from era_agent.asof import AsOf
    from era_agent.evaluation.backtest import releases, run_day
    from era_agent.models import get_model
    from era_agent.research.forecast import next_quarter
    from era_agent.research.datapack import splits_disclosed_between
    from era_agent.research.reconcile import reconcile
    from era_agent.research.refs import Resolver
    from era_agent.store import Store

    config = yaml.safe_load((ROOT / "eval/harness/config.yaml").read_text())
    retrieval = yaml.safe_load((AGENT / config["retrieval"]).read_text())["retrieval"]
    retrieval["device"] = "cpu"
    factory = agent_factory(args.db, retrieval, config["generation"], config["agent"])
    generation = config["generation"]
    judge = get_model(generation["model"], base_url=generation["base_url"], thinking=True,
                      temperature=RESEARCH["temperature"], top_p=RESEARCH["top_p"], top_k=RESEARCH["top_k"],
                      thinking_budget=RESEARCH["thinking_budget"])
    defaults = defaults_by_forecast()
    streets = {m: street(m) for m in METRICS}
    old = old_agent()

    wanted = ({(r["ticker"], r["target"]) for r in csv.DictReader(args.subset.open(), delimiter="\t")}
              if args.subset else {(t, q) for t in args.tickers for q in args.targets})
    forecasts, basis = [], {}
    for ticker in sorted({t for t, _ in wanted}):
        by_period = releases(Store(args.db, AsOf.today()), ticker)
        for period, release in sorted(by_period.items()):
            target = next_quarter(period)
            if (ticker, target) in wanted:
                forecasts.append((ticker, target, run_day(release)))
                basis[ticker, target] = splits_disclosed_between(
                    Store(args.db, AsOf.of(run_day(release))), Store(args.db, AsOf.of(run_day(by_period[target]))), ticker)
    work = [(t, q, a, v) for t, q, a in forecasts for v in range(args.votes)]

    def values(box, ticker: str, target: str, changes: dict) -> dict[str, float]:
        base = box.book.base(ticker).model
        found = box._scenario(ticker, changes, None, target) if changes else None
        model = box.book.model(ticker, found["version"]) if found and "version" in found else base
        return {m: model.value(m, target) / (basis[ticker, target] if m in PER_SHARE else 1.0) for m in METRICS}

    def one(item):
        ticker, target, as_of, vote = item
        question = QUESTION.format(name=NAMES[ticker], target=target)
        for attempt in range(RETRIES + 1):
            agent = factory(as_of, "research")
            try:
                with telemetry.run("backtest", question, "research", ticker=ticker, target=target,
                                   as_of=as_of, vote=vote, attempt=attempt) as logged:
                    run = agent.run(question)
                    logged.finish({"stop": run.stop, "answer": run.answer})
                break
            except Exception as e:  # noqa: BLE001
                if attempt == RETRIES:
                    raise
                print(f"{ticker} {target} v{vote}: retry after {type(e).__name__}: {str(e)[:120]}", flush=True)
        box = agent.toolbox
        bounds = drivers(box.book, ticker)
        base = box.book.base(ticker)
        anchored = {a.solve for a in base.anchors}
        changes, rejected = {}, []
        for c in run.answer.get("proposed_changes") or []:
            name, value = c.get("driver"), c.get("to")
            if name in bounds and isinstance(value, int | float):
                changes[name] = float(value)
            else:
                rejected.append(c)
        effects = [{"driver": name, "default": base.model.assumptions.get(name), "to": value,
                    "anchored": name in anchored} | values(box, ticker, target, {name: value})
                   for name, value in changes.items()]
        trace = {"telemetry_run": logged.id, "ticker": ticker, "target": target, "as_of": as_of, "vote": vote,
                 "stop": run.stop, "answer": run.answer, "changes": changes, "rejected": rejected,
                 "effects": effects, "forecast": values(box, ticker, target, changes),
                 "default_assumptions": {k: base.model.assumptions.get(k) for k in changes},
                 "tool_calls": len([s for s in run.tool_calls if s.name != "answer"]),
                 "steps": [asdict(s) | {"result": json.dumps(s.result, default=str)[:4000] if s.result else None}
                           for s in run.steps]}
        print(f"{ticker} {target} v{vote}: {trace['tool_calls']} calls, stop {run.stop}, changes {changes}", flush=True)
        return trace

    with ThreadPoolExecutor(args.workers) as pool:
        traces = list(pool.map(one, work))
    (out / "traces.jsonl").write_text("".join(json.dumps(t, default=str) + "\n" for t in traces))

    rows = []
    for ticker, target, as_of in forecasts:
        runs = [t for t in traces if t["ticker"] == ticker and t["target"] == target]
        base_values = {k: v for t in runs for k, v in t["default_assumptions"].items()}
        box = factory(as_of, "research").toolbox
        mean = ensemble([t["changes"] for t in runs], base_values)
        kept, decisions = reconcile(judge, Resolver(Store(args.db, AsOf.of(as_of)), book=box.book), ticker, target,
                                    votes_of(runs), base_values, box.book.base(ticker).model, views_of(runs))
        agreed = values(box, ticker, target, kept)
        averaged = values(box, ticker, target, mean)
        for metric in METRICS:
            d = defaults.get((ticker, target, metric))
            if d is None:
                continue
            s = streets[metric].get((ticker, target))
            rows.append({"ticker": ticker, "target": target, "as_of": as_of, "metric": metric,
                         "actual": float(d["actual"]), "defaults": float(d["forecast"]),
                         "agent": agreed[metric], "agent_runs": json.dumps([t["forecast"][metric] for t in runs]),
                         "ensemble_changes": json.dumps(kept), "reconcile_decisions": json.dumps(decisions),
                         "mean_ensemble": averaged[metric], "mean_changes": json.dumps(mean), "old_agent": old.get((ticker, target, metric)),
                         "consensus": float(s["consensus"]) if s else None,
                         "consensus_same_basis": (s or {}).get("same_basis") == "True"})
    with (out / "forecasts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = summary(rows, traces)
    (out / "summary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def ape(forecast, actual):
    return abs(forecast - actual) / abs(actual)


def closer(a, b, actual) -> bool:
    return ape(a, actual) < ape(b, actual)


def moved(a, b) -> bool:
    return abs(a - b) > 1e-6 * max(1, abs(b))


def share(hits: list[bool]) -> str:
    return f"{sum(hits)}/{len(hits)}"


def band(metric: str, actual: float) -> float:
    pct, floor = BANDS[metric]
    return max(pct * abs(actual), floor)


def far_off(r: dict, metric: str) -> bool:
    references = [r["defaults"]] + ([r["consensus"]] if r["consensus"] is not None else [])
    return all(abs(v - r["actual"]) > FAR_OFF * band(metric, r["actual"]) for v in references)


def ballpark(rows: list[dict], metric: str) -> dict:
    def hits(source):
        scored = [r for r in rows if r[source] is not None
                  and (source != "consensus" or metric == "revenue" or r["consensus_same_basis"])]
        return share([abs(r[source] - r["actual"]) <= band(metric, r["actual"]) for r in scored])
    return {s: hits(s) for s in ("agent", "defaults", "old_agent", "consensus")}


def summary(rows: list[dict], traces: list[dict]) -> dict:
    actual = {(r["ticker"], r["target"], r["metric"]): r["actual"] for r in rows}
    default = {(r["ticker"], r["target"], r["metric"]): r["defaults"] for r in rows}
    out = {"forecasts": len({(r["ticker"], r["target"]) for r in rows}), "runs": len(traces),
           "tool_calls_median": median(t["tool_calls"] for t in traces),
           "runs_with_changes": share([bool(t["changes"]) for t in traces]),
           "changes_per_run_median": median(len(t["changes"]) for t in traces)}
    for metric in METRICS:
        chosen = [r for r in rows if r["metric"] == metric]
        differs = [r for r in chosen if moved(r["agent"], r["defaults"])]
        comparable = [r for r in chosen if r["consensus"] is not None and (metric == "revenue" or r["consensus_same_basis"])]
        old_rows = [r for r in chosen if r["old_agent"] is not None]
        single = [(t["forecast"][metric], (t["ticker"], t["target"], metric)) for t in traces
                  if (t["ticker"], t["target"], metric) in default]
        single_moved = [(v, k) for v, k in single if moved(v, default[k])]
        out[metric] = {
            "ensemble_differs_from_defaults": share([True] * len(differs) + [False] * (len(chosen) - len(differs))),
            "ensemble_closer_than_defaults": share([closer(r["agent"], r["defaults"], r["actual"]) for r in differs]),
            "single_runs_closer_than_defaults": share([closer(v, default[k], actual[k]) for v, k in single_moved]),
            "median_abs_error": {"ensemble": round(median(abs(r["agent"] - r["actual"]) for r in chosen), 4),
                                 "defaults": round(median(abs(r["defaults"] - r["actual"]) for r in chosen), 4),
                                 "consensus": round(median(abs(r["consensus"] - r["actual"]) for r in comparable), 4) if comparable else None},
            "mdape": {"ensemble": round(median(ape(r["agent"], r["actual"]) for r in chosen), 4),
                      "defaults": round(median(ape(r["defaults"], r["actual"]) for r in chosen), 4),
                      "old_agent": round(median(ape(r["old_agent"], r["actual"]) for r in old_rows), 4) if old_rows else None},
            "vs_consensus": {"ensemble": share([closer(r["agent"], r["consensus"], r["actual"]) for r in comparable]),
                             "defaults": share([closer(r["defaults"], r["consensus"], r["actual"]) for r in comparable]),
                             "old_agent": share([closer(r["old_agent"], r["consensus"], r["actual"])
                                                 for r in comparable if r["old_agent"] is not None])},
            "ballpark": {"band": f"within {BANDS[metric][0]:.0%}" + (f" or {BANDS[metric][1]}" if BANDS[metric][1] else ""),
                         "all": ballpark(chosen, metric),
                         "excluding_far_off": ballpark([r for r in chosen if not far_off(r, metric)], metric),
                         "far_off": [f"{r['ticker']} {r['target']}" for r in chosen if far_off(r, metric)]},
            "ensemble_closer_than_old_agent": share([closer(r["agent"], r["old_agent"], r["actual"])
                                                     for r in old_rows if moved(r["agent"], r["old_agent"])]),
        }
    changes = [(e, t) for t in traces for e in t["effects"]]
    by_change = {}
    for metric in METRICS:
        hits = defaultdict(list)
        for e, t in changes:
            k = (t["ticker"], t["target"], metric)
            if k in default and moved(e[metric], default[k]):
                hit = closer(e[metric], default[k], actual[k])
                hits["all"].append(hit)
                hits["anchored" if e["anchored"] else "unanchored"].append(hit)
                hits[e["driver"].split(".")[0]].append(hit)
        by_change[metric] = {k: share(v) for k, v in sorted(hits.items())}
    out["each_change_moves_toward_actual"] = by_change
    by_count = defaultdict(list)
    for t in traces:
        for metric in METRICS:
            k = (t["ticker"], t["target"], metric)
            if k in default and moved(t["forecast"][metric], default[k]):
                by_count[f"{min(len(t['changes']), 3)}{'+' if len(t['changes']) >= 3 else ''} changes"].append(
                    closer(t["forecast"][metric], default[k], actual[k]))
    out["runs_closer_than_defaults_by_change_count"] = {k: share(v) for k, v in sorted(by_count.items())}
    return out


if __name__ == "__main__":
    main()
