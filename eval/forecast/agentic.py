import argparse
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import median

import yaml

ROOT = Path(__file__).resolve().parents[2]
AGENT = (ROOT / ".." / "equity-research-agent").resolve()
RESULTS = ROOT / "results" / "forecast"
DEFAULTS = RESULTS / "o0-defaults-2026q1q3"
QUESTION = ("Forecast {name}'s {target} quarter. Our model's estimate for {target} is a mechanical baseline. "
            "Question its assumptions against the evidence, decide which ones to change and to what, test your "
            "changes with run_scenario for {target}, and list each change in proposed_changes (driver, from, to, "
            "scenario_version, why, evidence). If the evidence supports the baseline, say so and propose no change.")
NAMES = {"UBER": "Uber", "BKNG": "Booking Holdings", "ABNB": "Airbnb", "EXPE": "Expedia", "DASH": "DoorDash",
         "LYFT": "Lyft", "CART": "Instacart", "TRIP": "Tripadvisor"}
METRICS = ("revenue", "eps_diluted")
RETRIES = 2


def street(metric: str) -> dict:
    name = "consensus.csv" if metric == "eps_diluted" else "consensus-revenue.csv"
    return {(r["ticker"], r["target"]): r for r in csv.DictReader((DEFAULTS / name).open())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--label", required=True)
    ap.add_argument("--targets", nargs="+", default=["2026Q1", "2026Q2", "2026Q3"])
    ap.add_argument("--db", type=Path, default=AGENT / "data/v4-q3/bt/parent_child.db")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    os.environ.setdefault("ERA_COMPANIES", str(ROOT / "eval/forecast/corpus/companies-q3.yaml"))
    out = RESULTS / args.label
    out.mkdir(parents=True, exist_ok=True)
    os.environ["ERA_TELEMETRY"] = "1"
    os.environ["ERA_TELEMETRY_DB"] = str(out / "telemetry.db")
    os.chdir(AGENT)
    sys.path.insert(0, str(AGENT / "src"))
    from era_agent import telemetry
    from era_agent.agent.factory import agent_factory
    from era_agent.agent.review import drivers
    from era_agent.asof import AsOf
    from era_agent.evaluation.backtest import releases, run_day
    from era_agent.research.forecast import next_quarter
    from era_agent.store import Store

    config = yaml.safe_load((ROOT / "eval/harness/config.yaml").read_text())
    retrieval = yaml.safe_load((AGENT / config["retrieval"]).read_text())["retrieval"]
    retrieval["device"] = "cpu"
    factory = agent_factory(args.db, retrieval, config["generation"], config["agent"])
    defaults = {(r["ticker"], r["target"], r["metric"]): r for r in csv.DictReader((DEFAULTS / "forecasts.csv").open())}
    streets = {m: street(m) for m in METRICS}

    work = []
    for ticker in args.tickers:
        for period, release in sorted(releases(Store(args.db, AsOf.today()), ticker).items()):
            if next_quarter(period) in args.targets:
                work.append((ticker, next_quarter(period), run_day(release)))

    def one(item):
        ticker, target, as_of = item
        for attempt in range(RETRIES + 1):
            agent = factory(as_of, "research")
            question = QUESTION.format(name=NAMES[ticker], target=target)
            try:
                with telemetry.run("backtest", question, "research", ticker=ticker, target=target,
                                   as_of=as_of, attempt=attempt) as logged:
                    run = agent.run(question)
                    logged.finish({"stop": run.stop, "answer": run.answer})
                break
            except Exception as e:  # noqa: BLE001
                if attempt == RETRIES:
                    raise
                print(f"{ticker} {target}: retry after {type(e).__name__}: {str(e)[:120]}", flush=True)
        box = agent.toolbox
        bounds = drivers(box.book, ticker)
        changes, rejected = {}, []
        for c in run.answer.get("proposed_changes") or []:
            name, value = c.get("driver"), c.get("to")
            if name in bounds and isinstance(value, int | float):
                changes[name] = value
            else:
                rejected.append(c)
        base = box.book.base(ticker).model
        scenario = box._scenario(ticker, changes, None, target) if changes else None
        model = box.book.model(ticker, scenario["version"]) if scenario and "version" in scenario else base
        rows = []
        for metric in METRICS:
            d = defaults[(ticker, target, metric)]
            s = streets[metric].get((ticker, target))
            rows.append({"ticker": ticker, "target": target, "as_of": as_of, "metric": metric,
                         "actual": float(d["actual"]), "defaults": float(d["forecast"]),
                         "agent": model.value(metric, target), "consensus": float(s["consensus"]) if s else None,
                         "consensus_same_basis": (s or {}).get("same_basis") == "True"})
        trace = {"telemetry_run": logged.id, "ticker": ticker, "target": target, "as_of": as_of, "stop": run.stop, "answer": run.answer,
                 "changes": changes, "rejected": rejected, "scenario_error": (scenario or {}).get("error"),
                 "steps": [asdict(s) | {"result": json.dumps(s.result, default=str)[:4000] if s.result else None}
                           for s in run.steps]}
        print(f"{ticker} {target}: {len(run.tool_calls)} calls, stop {run.stop}, changes {changes}", flush=True)
        return rows, trace

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(one, work))
    rows = [r for rs, _ in results for r in rs]
    with (out / "forecasts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "traces.jsonl").write_text("".join(json.dumps(t, default=str) + "\n" for _, t in results))
    print(json.dumps(summary(rows, [t for _, t in results]), indent=1))


def ape(forecast, actual):
    return abs(forecast - actual) / abs(actual)


def summary(rows: list[dict], traces: list[dict]) -> dict:
    out = {"forecasts": len(traces),
           "tool_calls_median": median(sum(s["kind"] == "tool" and s["name"] != "answer" for s in t["steps"]) for t in traces),
           "changed": sum(bool(t["changes"]) for t in traces)}
    for metric in METRICS:
        chosen = [r for r in rows if r["metric"] == metric]
        differs = [r for r in chosen if abs(r["agent"] - r["defaults"]) > 1e-6 * max(1, abs(r["defaults"]))]
        street_rows = [r for r in chosen if r["consensus"] is not None and (metric == "revenue" or r["consensus_same_basis"])]
        out[metric] = {
            "differs_from_defaults": f"{len(differs)}/{len(chosen)}",
            "agent_closer_than_defaults": f"{sum(ape(r['agent'], r['actual']) < ape(r['defaults'], r['actual']) for r in differs)}/{len(differs)}",
            "agent_mdape": round(median(ape(r["agent"], r["actual"]) for r in chosen), 4),
            "defaults_mdape": round(median(ape(r["defaults"], r["actual"]) for r in chosen), 4),
            "agent_closer_than_consensus": f"{sum(ape(r['agent'], r['actual']) < ape(r['consensus'], r['actual']) for r in street_rows)}/{len(street_rows)}",
            "defaults_closer_than_consensus": f"{sum(ape(r['defaults'], r['actual']) < ape(r['consensus'], r['actual']) for r in street_rows)}/{len(street_rows)}",
        }
    return out


if __name__ == "__main__":
    main()
