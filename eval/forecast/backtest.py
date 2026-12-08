import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGENT = (ROOT / ".." / "equity-research-agent").resolve()
RESULTS = ROOT / "results" / "forecast"
EXTRA_METRICS = [("eps_diluted", "eps_diluted")]
TEACHER = "openai:cyankiwi/Qwen3.6-27B-AWQ-INT4"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="*")
    ap.add_argument("--label", required=True)
    ap.add_argument("--proposer", choices=("defaults", "llm"), default="llm")
    ap.add_argument("--model", default=TEACHER)
    ap.add_argument("--db", type=Path, default=AGENT / "data/v4-q3/build/parent_child.db")
    ap.add_argument("--targets", nargs="+", default=["2026Q1", "2026Q2", "2026Q3"])
    ap.add_argument("--forward", action="store_true", help="targets not reported yet: forecasts only, actual left empty")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--votes", type=int, default=1, help="proposer runs per forecast, combined by majority")
    ap.add_argument("--events", action="store_true", help="feed the events review into the proposer")
    args = ap.parse_args()
    os.environ.setdefault("ERA_COMPANIES", str(AGENT / "companies.yaml"))
    os.chdir(AGENT)
    from era_agent.asof import AsOf
    from era_agent.evaluation import backtest as agent_backtest
    from era_agent.research.forecast import forecast_with_proposer, knobs, next_quarter
    from era_agent.research.model.checks import no_future_input
    from era_agent.research.model.history import TEMPLATE_OF
    from era_agent.research.propose import to_json
    from era_agent.store import Store

    base_metrics = agent_backtest.metrics_for
    agent_backtest.metrics_for = lambda ticker: base_metrics(ticker) + EXTRA_METRICS
    settings = knobs()
    settings["proposer"]["method"] = args.proposer
    settings["proposer"]["model"] = args.model
    settings["proposer"]["votes"] = args.votes
    settings["proposer"]["events"] = args.events
    search = None
    if args.proposer == "llm":
        import yaml
        from era_agent.retrieval.search import SubQuestionRetriever

        retrieval = yaml.safe_load((AGENT / "experiments/v1/config.yaml").read_text())["retrieval"]
        search = SubQuestionRetriever.from_settings(Store(args.db, AsOf.today()), retrieval)

    work = []
    for ticker in args.tickers or sorted(TEMPLATE_OF):
        by_period = agent_backtest.releases(Store(args.db, AsOf.today()), ticker)
        for period, release in sorted(by_period.items()):
            target = next_quarter(period)
            if target in args.targets and (target in by_period) != args.forward:
                work += [(ticker, period, release, by_period, sample) for sample in range(args.k)]

    def forward_rows(ticker, period, as_of, f):
        model, target = f.model, next_quarter(period)
        leak = no_future_input(model)
        if leak.status == "fail" or model.forecast[:1] != [target]:
            raise RuntimeError(f"{ticker} at {as_of}: leak {leak.failures[:3]} or forecast starts {model.forecast[:1]}")
        return [agent_backtest.Row(ticker, as_of, period, target, line, kpi, None, model.value(line, target),
                                   agent_backtest._seasonal_naive(model, line, target), None, False)
                for line, kpi in agent_backtest.metrics_for(ticker)]

    def one(item):
        ticker, period, release, by_period, sample = item
        as_of = agent_backtest.run_day(release)
        store = Store(args.db, AsOf.of(as_of))
        bound = search and replace(search, decomposer=replace(search.decomposer, store=store),
                                   hybrid=replace(search.hybrid, store=store))
        f = forecast_with_proposer(store, ticker, settings, bound)
        rows = (forward_rows(ticker, period, as_of, f) if args.forward else
                agent_backtest._score_one(args.db, ticker, period, release, by_period, store, f))
        print(f"{ticker} {next_quarter(period)} sample {sample}: {len(rows)} rows", flush=True)
        notes = [e["item"] for e in f.exceptions if "propos" in e["item"]]
        proposals = json.dumps({"applied": to_json(f.proposals), "notes": notes})
        return [asdict(r) | {"sample": sample, "proposer": args.proposer, "proposals": proposals} for r in rows]

    with ThreadPoolExecutor(4 if args.proposer == "llm" else 1) as pool:
        rows = [row for rows in pool.map(one, work) for row in rows]
    out = RESULTS / args.label
    out.mkdir(parents=True, exist_ok=True)
    with (out / "forecasts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out / 'forecasts.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
