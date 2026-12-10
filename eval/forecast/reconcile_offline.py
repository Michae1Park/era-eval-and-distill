import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agentic import AGENT, DEFAULTS, METRICS, RESULTS, ROOT, ensemble, street, views_of, votes_of  # noqa: E402



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("label", help="run whose saved traces are reconciled")
    ap.add_argument("forecasts", nargs="+", help="TICKER:TARGET, e.g. LYFT:2026Q1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--db", type=Path, default=AGENT / "data/v4-q3/bt/parent_child.db")
    args = ap.parse_args()
    run_dir = RESULTS / args.label
    traces = [json.loads(line) for line in (run_dir / "traces.jsonl").open()]
    os.environ.setdefault("ERA_COMPANIES", str(ROOT / "eval/forecast/corpus/companies-q3.yaml"))
    os.chdir(AGENT)
    sys.path.insert(0, str(AGENT / "src"))
    from era_agent.agent.factory import RESEARCH, agent_factory
    from era_agent.asof import AsOf
    from era_agent.models import get_model
    from era_agent.research.reconcile import reconcile
    from era_agent.research.refs import Resolver
    from era_agent.store import Store

    config = yaml.safe_load((ROOT / "eval/harness/config.yaml").read_text())
    retrieval = yaml.safe_load((AGENT / config["retrieval"]).read_text())["retrieval"]
    retrieval["device"] = "cpu"
    generation = config["generation"]
    factory = agent_factory(args.db, retrieval, generation, config["agent"])
    llm = get_model(generation["model"], base_url=generation["base_url"], thinking=True,
                    temperature=RESEARCH["temperature"], top_p=RESEARCH["top_p"], top_k=RESEARCH["top_k"],
                    thinking_budget=RESEARCH["thinking_budget"])
    defaults = {(r["ticker"], r["target"], r["metric"]): r for r in csv.DictReader((DEFAULTS / "forecasts.csv").open())}
    streets = {m: street(m) for m in METRICS}

    def values(as_of, ticker, target, changes):
        box = factory(as_of, "research").toolbox
        found = box._scenario(ticker, changes, None, target) if changes else None
        model = box.book.model(ticker, found["version"]) if found and "version" in found else box.book.base(ticker).model
        return {m: model.value(m, target) for m in METRICS}

    by_forecast = defaultdict(list)
    for t in traces:
        by_forecast[f"{t['ticker']}:{t['target']}"].append(t)
    results = []
    for key in args.forecasts:
        runs = sorted(by_forecast[key], key=lambda t: t["vote"])
        ticker, target = key.split(":")
        as_of = runs[0]["as_of"]
        base_values = {k: v for t in runs for k, v in t["default_assumptions"].items()}
        votes = votes_of(runs)
        book = factory(as_of, "research").toolbox.book
        resolver = Resolver(Store(args.db, AsOf.of(as_of)), book=book)
        kept, decisions = reconcile(llm, resolver, ticker, target, votes, base_values, book.base(ticker).model,
                                    views_of(runs))
        mean = ensemble([t["changes"] for t in runs], base_values)
        result = {"forecast": key, "votes": [t["changes"] for t in runs], "mean": mean, "reconciled": kept,
                  "decisions": decisions, "metrics": {}}
        for m in METRICS:
            d = defaults.get((ticker, target, m))
            if not d:
                continue
            s = streets[m].get((ticker, target))
            result["metrics"][m] = {"actual": float(d["actual"]), "defaults": float(d["forecast"]),
                                    "consensus": float(s["consensus"]) if s else None,
                                    "mean": values(as_of, ticker, target, mean)[m],
                                    "reconciled": values(as_of, ticker, target, kept)[m]}
        results.append(result)
        print(json.dumps(result, default=str), flush=True)
    Path(args.out).write_text(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
