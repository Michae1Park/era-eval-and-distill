import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGENT = (ROOT / ".." / "equity-research-agent").resolve()
OUT = ROOT / "eval" / "judgment" / "context"
BACKTEST = ROOT / "results" / "forecast" / "o0-defaults-2026q1q3"
TICKERS = ["ABNB", "BKNG", "CART", "DASH", "EXPE", "LYFT", "TRIP", "UBER"]


def by_key(path: Path) -> dict:
    return {(r["ticker"], r["target"], r.get("metric", "")): r for r in csv.DictReader(path.open())} if path.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="*", default=TICKERS)
    ap.add_argument("--targets", nargs="+", default=["2026Q2", "2026Q3"])
    ap.add_argument("--db", type=Path, default=AGENT / "data/v4-q3/bt/parent_child.db")
    args = ap.parse_args()
    os.environ.setdefault("ERA_COMPANIES", str(ROOT / "eval/forecast/corpus/companies-q3.yaml"))
    os.chdir(AGENT)
    sys.path.insert(0, str(AGENT / "src"))
    from era_agent.agent.tools import Toolbox, variance
    from era_agent.asof import AsOf
    from era_agent.evaluation.backtest import releases, run_day
    from era_agent.research.book import Book
    from era_agent.research.forecast import next_quarter
    from era_agent.store import Store

    forecasts = by_key(BACKTEST / "forecasts.csv")
    eps_street = {(t, q): r for (t, q, _), r in by_key(BACKTEST / "consensus.csv").items()}
    revenue_street = {(t, q): r for (t, q, _), r in by_key(BACKTEST / "consensus-revenue.csv").items()}
    OUT.mkdir(parents=True, exist_ok=True)
    for ticker in args.tickers:
        by_period = releases(Store(args.db, AsOf.today()), ticker)
        for period, release in sorted(by_period.items()):
            target = next_quarter(period)
            if target not in args.targets or target not in by_period:
                continue
            as_of, after = run_day(release), run_day(by_period[target])
            box = Toolbox(Store(args.db, AsOf.of(as_of)), None, None, "research", Book(Store(args.db, AsOf.of(as_of))))
            known = {"model": box.model_view(ticker), "guidance": box.guidance(ticker, periods=[target]),
                     "last_quarter_variance": box.variance_review(ticker, period),
                     "guidance_record": [r for r in box.guidance(ticker).get("rows", []) if "actual" in r]}
            outcome_book = Book(Store(args.db, AsOf.of(after)))
            outcome = {"reported": by_period[target].__dict__ if hasattr(by_period[target], "__dict__") else str(by_period[target]),
                       "as_of": after, "variance": variance(outcome_book, ticker, target),
                       "backtest": {m: forecasts.get((ticker, target, m)) for m in ("revenue", "volume", "eps_diluted")},
                       "consensus_eps": eps_street.get((ticker, target)),
                       "consensus_revenue": revenue_street.get((ticker, target))}
            path = OUT / f"{ticker}-{target}.json"
            path.write_text(json.dumps({"ticker": ticker, "as_of": as_of, "last_reported": period, "target": target,
                                        "known": known, "outcome": outcome}, indent=1, default=str))
            print(path.name, as_of, "->", after, flush=True)


if __name__ == "__main__":
    main()
