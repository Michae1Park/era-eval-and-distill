import argparse
import csv
import json
import os
import sys
from datetime import date
from pathlib import Path
from statistics import median

import yaml

ROOT = Path(__file__).resolve().parents[2]
AGENT = (ROOT / ".." / "equity-research-agent").resolve()
RESULTS = ROOT / "results" / "forecast"
PARTS = ("operating", "other_income", "tax", "shares", "reported_vs_model")


def lines(model, target: str) -> dict:
    get = {k: model.value(k, target) for k in ("operating_income", "net_income", "income_tax", "shares_diluted", "eps_diluted")}
    return get | {"other_income": get["net_income"] + get["income_tax"] - get["operating_income"]}


def split(f: dict, a: dict) -> dict:
    def after_tax(pretax: float, rate: float) -> float:
        return pretax - max(pretax, 0) * rate

    pretax = f["operating_income"] + f["other_income"]
    rate = f["income_tax"] / pretax if pretax > 0 else 0.0
    steps = [f["eps_diluted"],
             after_tax(a["operating_income"] + f["other_income"], rate) / f["shares_diluted"],
             after_tax(a["operating_income"] + a["other_income"], rate) / f["shares_diluted"],
             a["net_income"] / f["shares_diluted"],
             a["net_income"] / a["shares_diluted"],
             a["eps_diluted"]]
    return {part: steps[i] - steps[i + 1] for i, part in enumerate(PARTS)} | {"error": steps[0] - steps[-1]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--db", type=Path, default=AGENT / "data/v4-q3/bt/parent_child.db")
    args = ap.parse_args()
    os.environ.setdefault("ERA_COMPANIES", str(ROOT / "eval/forecast/corpus/companies-q3.yaml"))
    out = RESULTS / args.label
    os.chdir(AGENT)
    sys.path.insert(0, str(AGENT / "src"))
    from era_agent.agent.factory import agent_factory

    config = yaml.safe_load((ROOT / "eval/harness/config.yaml").read_text())
    retrieval = yaml.safe_load((AGENT / config["retrieval"]).read_text())["retrieval"]
    retrieval["device"] = "cpu"
    factory = agent_factory(args.db, retrieval, config["generation"], config["agent"])
    now = factory(date.today().isoformat(), "research").toolbox.book

    rows = []
    for r in csv.DictReader((out / "forecasts.csv").open()):
        if r["metric"] != "eps_diluted":
            continue
        ticker, target = r["ticker"], r["target"]
        box = factory(r["as_of"], "research").toolbox
        actual = lines(now.base(ticker).model, target)
        if None in actual.values():
            print(f"{ticker} {target}: skipped, actual lacks {[k for k, v in actual.items() if v is None]}", flush=True)
            continue
        models = {"defaults": box.book.base(ticker).model}
        changes = json.loads(r["ensemble_changes"])
        found = box._scenario(ticker, changes, None, target) if changes else None
        models["agent"] = box.book.model(ticker, found["version"]) if found and "version" in found else models["defaults"]
        for source, model in models.items():
            forecast = lines(model, target)
            rows.append({"ticker": ticker, "target": target, "source": source, "actual": actual["eps_diluted"],
                         "forecast": forecast["eps_diluted"],
                         "operating_income_forecast": forecast["operating_income"],
                         "operating_income_actual": actual["operating_income"],
                         "other_income_forecast": forecast["other_income"],
                         "other_income_actual": actual["other_income"]}
                        | {k: round(v, 4) for k, v in split(forecast, actual).items()})
    if not rows:
        print("no forecast has every actual line the split needs")
        return
    with (out / "eps_split.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {source: {part: round(median(abs(r[part]) for r in rows if r["source"] == source), 4)
                       for part in PARTS + ("error",)}
              for source in ("defaults", "agent")}
    (out / "eps_split.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
