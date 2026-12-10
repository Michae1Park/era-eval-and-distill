import argparse
import copy
import csv
import json
import os
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from statistics import median

import yaml

from agentic import AGENT, DEFAULTS, NAMES, RESULTS, RETRIES, ROOT, ensemble

GAAP_RUN = RESULTS / "full24-eb4a438"
OUT = ROOT / "results" / "forecast-nongaap"
QUESTION = ("Forecast {name}'s non-GAAP EPS for {target}. Our GAAP model for {target} is fixed; its non-GAAP EPS comes "
            "from a mechanical bridge. Question the bridge's assumptions against the company's GAAP-to-non-GAAP "
            "reconciliation and other evidence, decide which to change and to what, test your changes with run_scenario "
            "for {target}, and list each change in proposed_changes (driver, from, to, scenario_version, why, evidence). "
            "If the evidence supports the bridge, say so and propose no change.")
METRICS = ("revenue", "eps_diluted", "adj_eps")
PER_SHARE = {"eps_diluted", "adj_eps"}
BAND = (0.10, 0.05)
SAME_BASIS = 0.05
MAX_CALLS = yaml.safe_load((ROOT / "eval/harness/config.yaml").read_text())["agent"]["max_calls"]
MATCH = 1e-9


def gaap_base() -> dict:
    found = {}
    for r in csv.DictReader((GAAP_RUN / "forecasts.csv").open()):
        found.setdefault((r["ticker"], r["target"]), {"as_of": r["as_of"], "changes": json.loads(r["mean_changes"])})
        found[r["ticker"], r["target"]][r["metric"]] = float(r["mean_ensemble"])
    return found


def street() -> dict:
    return {(r["ticker"], r["target"]): r for r in csv.DictReader((DEFAULTS[0] / "consensus.csv").open())}


def band(actual: float) -> float:
    return max(BAND[0] * abs(actual), BAND[1])


def ape(forecast: float, actual: float) -> float:
    return abs(forecast - actual) / abs(actual)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=Path, required=True, help="TSV of ticker and target pairs")
    ap.add_argument("--label", required=True)
    ap.add_argument("--db", type=Path, default=AGENT / "data/v4-q3/bt/parent_child.db")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--first", nargs="*", default=[], help="TICKER:TARGET cases to run before the rest")
    ap.add_argument("--dry", action="store_true", help="check the GAAP base rebuild and print the default bridge only")
    args = ap.parse_args()
    args.subset = args.subset.resolve()
    os.environ.setdefault("ERA_COMPANIES", str(ROOT / "eval/forecast/corpus/companies-q3.yaml"))
    out = OUT / args.label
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
    from era_agent.research import datapack
    from era_agent.research.book import Book
    from era_agent.research.datapack import splits_disclosed_between
    from era_agent.research.forecast import knobs
    from era_agent.store import Store

    config = yaml.safe_load((ROOT / "eval/harness/config.yaml").read_text())
    retrieval = yaml.safe_load((AGENT / config["retrieval"]).read_text())["retrieval"]
    retrieval["device"] = "cpu"
    base_runs, streets = gaap_base(), street()
    cases = [(r["ticker"], r["target"]) for r in csv.DictReader(args.subset.open(), delimiter="\t")]
    first = [tuple(c.split(":")) for c in args.first]
    cases = [c for c in first if c in cases] + [c for c in cases if c not in first]
    today = Store(args.db, AsOf.today())
    actuals, basis, pinned = {}, {}, {}
    for ticker, target in cases:
        as_of = base_runs[ticker, target]["as_of"]
        by_period = releases(today, ticker)
        basis[ticker, target] = splits_disclosed_between(
            Store(args.db, AsOf.of(as_of)), Store(args.db, AsOf.of(run_day(by_period[target]))), ticker)
        actuals[ticker, target] = datapack.build(today, ticker, {"kpi:adj_eps"})["kpi:adj_eps"][target].value
        bounds = drivers(Book(Store(args.db, AsOf.of(as_of))), ticker)
        pinned[ticker, as_of] = {k: min(max(v, bounds[k][0]), bounds[k][1])
                                 for k, v in base_runs[ticker, target]["changes"].items()}

    settings = copy.deepcopy(knobs())
    settings["forecast"]["nongaap"] = True
    factory = agent_factory(args.db, retrieval, config["generation"], dict(config["agent"], max_calls=MAX_CALLS),
                            settings, pinned)

    def values(box, ticker: str, target: str, changes: dict) -> dict[str, float]:
        base = box.book.base(ticker).model
        found = box._scenario(ticker, changes, None, target) if changes else None
        model = box.book.model(ticker, found["version"]) if found and "version" in found else base
        return {m: model.value(m, target) / (basis[ticker, target] if m in PER_SHARE else 1.0) for m in METRICS}

    for ticker, target in cases:
        box = factory(base_runs[ticker, target]["as_of"], "research").toolbox
        rebuilt = values(box, ticker, target, {})
        saved = base_runs[ticker, target]
        for metric in ("revenue", "eps_diluted"):
            if abs(rebuilt[metric] - saved[metric]) > MATCH * max(1.0, abs(saved[metric])):
                raise SystemExit(f"{ticker} {target}: rebuilt GAAP {metric} {rebuilt[metric]} != saved {saved[metric]}; "
                                 "rerun the GAAP forecast first")
    print(f"GAAP base rebuilt exactly for {len(cases)} cases", flush=True)
    if args.dry:
        for ticker, target in cases:
            box = factory(base_runs[ticker, target]["as_of"], "research").toolbox
            bridge = values(box, ticker, target, {})["adj_eps"]
            actual = actuals[ticker, target]
            print(f"{ticker} {target}: default bridge {bridge:.3f}, actual {actual:.2f} ({ape(bridge, actual):.1%} off)")
        return

    def one(item):
        ticker, target, vote = item
        as_of = base_runs[ticker, target]["as_of"]
        question = QUESTION.format(name=NAMES[ticker], target=target)
        for attempt in range(RETRIES + 1):
            agent = factory(as_of, "research")
            try:
                with telemetry.run("backtest-nongaap", question, "research", ticker=ticker, target=target,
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
        changes, rejected = {}, []
        for c in run.answer.get("proposed_changes") or []:
            name, value = c.get("driver"), c.get("to")
            if name in bounds and isinstance(value, int | float):
                changes[name] = float(value)
            else:
                rejected.append(c)
        effects = [{"driver": name, "default": base.model.assumptions.get(name), "to": value}
                   | values(box, ticker, target, {name: value}) for name, value in changes.items()]
        return {"telemetry_run": logged.id, "ticker": ticker, "target": target, "as_of": as_of, "vote": vote,
                "stop": run.stop, "answer": run.answer, "changes": changes, "rejected": rejected, "effects": effects,
                "forecast": values(box, ticker, target, changes),
                "default_assumptions": {k: base.model.assumptions.get(k) for k in bounds},
                "tool_calls": len([s for s in run.tool_calls if s.name != "answer"]),
                "steps": [asdict(s) | {"result": json.dumps(s.result, default=str)[:4000] if s.result else None}
                          for s in run.steps]}

    traces, rows, done = [], [], defaultdict(list)
    lock = threading.Lock()

    def finish(ticker: str, target: str, runs: list[dict]) -> dict:
        box = factory(base_runs[ticker, target]["as_of"], "research").toolbox
        defaults = runs[0]["default_assumptions"]
        mean = ensemble([t["changes"] for t in runs], defaults)
        averaged, bridge = values(box, ticker, target, mean), values(box, ticker, target, {})
        s = streets.get((ticker, target))
        actual = actuals[ticker, target]
        reported = float(s["av_reported"]) if s and s["av_reported"] else None
        return {"ticker": ticker, "target": target, "as_of": runs[0]["as_of"], "actual": actual,
                "agent": averaged["adj_eps"], "default_bridge": bridge["adj_eps"],
                "votes": json.dumps([t["forecast"]["adj_eps"] for t in runs]), "mean_changes": json.dumps(mean),
                "gaap_eps": bridge["eps_diluted"], "revenue": bridge["revenue"],
                "consensus": float(s["consensus"]) if s else None,
                "consensus_same_basis": reported is not None and ape(reported, actual) <= SAME_BASIS}

    work = [(t, q, v) for t, q in cases for v in range(args.votes)]
    with ThreadPoolExecutor(args.workers) as pool:
        for future in as_completed([pool.submit(one, item) for item in work]):
            trace = future.result()
            key = (trace["ticker"], trace["target"])
            print(f"{key[0]} {key[1]} v{trace['vote']}: {trace['tool_calls']} calls, stop {trace['stop']}, "
                  f"changes {trace['changes']}", flush=True)
            with lock:
                traces.append(trace)
                done[key].append(trace)
                with (out / "traces.jsonl").open("a") as f:
                    f.write(json.dumps(trace, default=str) + "\n")
                if len(done[key]) == args.votes:
                    row = finish(*key, sorted(done[key], key=lambda t: t["vote"]))
                    rows.append(row)
                    write_rows(out, rows)
                    print(case_line(row), flush=True)
    result = summary(rows, traces)
    (out / "summary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def write_rows(out: Path, rows: list[dict]) -> None:
    with (out / "forecasts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["ticker"], r["target"])))


def case_line(r: dict) -> str:
    def pct(v):
        return f"{(v - r['actual']) / abs(r['actual']):+.1%}{'✓' if abs(v - r['actual']) <= band(r['actual']) else ''}"
    votes = ", ".join(pct(v) for v in json.loads(r["votes"]))
    return (f"== {r['ticker']} {r['target']} non-GAAP EPS actual {r['actual']:.2f} | default bridge "
            f"{pct(r['default_bridge'])} | votes {votes} | mean {pct(r['agent'])} | changes {r['mean_changes']}")


def summary(rows: list[dict], traces: list[dict]) -> dict:
    def hits(source, scored):
        return sum(abs(r[source] - r["actual"]) <= band(r["actual"]) for r in scored)
    comparable = [r for r in rows if r["consensus"] is not None and r["consensus_same_basis"]]
    return {
        "forecasts": len(rows), "runs": len(traces),
        "tool_calls_median": median(t["tool_calls"] for t in traces),
        "runs_with_changes": f"{sum(bool(t['changes']) for t in traces)}/{len(traces)}",
        "ballpark": {"band": f"within {BAND[0]:.0%} or {BAND[1]}",
                     "agent": f"{hits('agent', rows)}/{len(rows)}",
                     "default_bridge": f"{hits('default_bridge', rows)}/{len(rows)}",
                     "same_basis": {"n": len(comparable), "agent": hits("agent", comparable),
                                    "default_bridge": hits("default_bridge", comparable),
                                    "consensus": hits("consensus", comparable)}},
        "mdape": {"agent": round(median(ape(r["agent"], r["actual"]) for r in rows), 4),
                  "default_bridge": round(median(ape(r["default_bridge"], r["actual"]) for r in rows), 4)},
        "agent_closer_than_default_bridge": f"{sum(ape(r['agent'], r['actual']) < ape(r['default_bridge'], r['actual']) for r in rows if r['agent'] != r['default_bridge'])}"
                                            f"/{sum(r['agent'] != r['default_bridge'] for r in rows)}",
        "new_misses": [f"{r['ticker']} {r['target']}" for r in rows
                       if abs(r["default_bridge"] - r["actual"]) <= band(r["actual"])
                       and abs(r["agent"] - r["actual"]) > band(r["actual"])],
    }


if __name__ == "__main__":
    main()
