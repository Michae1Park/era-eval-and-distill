import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import median

from scipy.stats import wilcoxon
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consensus import load, load_estimates  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "forecast"
SAME_BASIS = 0.05
LARGE_MISS = 0.10


def ape(forecast: float | None, actual: float) -> float | None:
    return None if forecast is None or not actual else abs(forecast - actual) / abs(actual)


def rounded(value, digits=4):
    return None if value is None else round(value, digits)


def accuracy(rows: list[dict]) -> dict:
    out = {}
    for group in ("revenue", "main_kpi", "eps_diluted"):
        chosen = [r for r in rows if r["group"] == group]
        model = [r["model_ape"] for r in chosen if r["model_ape"] is not None]
        paired = [(r["model_ape"], r["naive_ape"]) for r in chosen
                  if r["model_ape"] is not None and r["naive_ape"] is not None]
        beats = sum(m < n for m, n in paired)
        out[group] = {"forecasts": len(model),
                      "model_mdape": rounded(median(model)) if model else None,
                      "naive_mdape": rounded(median(n for _, n in paired)) if paired else None,
                      "beats_naive": beats, "paired": len(paired),
                      "beats_naive_ci95": [rounded(x, 3) for x in proportion_confint(beats, len(paired), method="wilson")] if paired else None,
                      "wilcoxon_p": rounded(wilcoxon([m for m, _ in paired], [n for _, n in paired]).pvalue, 3) if len(paired) > 5 else None}
    return out


def quadrant(model_ape: float, consensus_ape: float) -> str:
    model_large, consensus_large = model_ape > LARGE_MISS, consensus_ape > LARGE_MISS
    if model_large and consensus_large:
        return "both_missed"
    if model_large:
        return "agent_missed"
    if consensus_large:
        return "agent_beat_street"
    return "both_close"


def eps_street(ticker: str, target: str) -> dict | None:
    street = load(ticker).get(target)
    if not street or street["consensus_eps"] is None:
        return None
    return {"consensus": street["consensus_eps"], "reported_date": street["reported_date"],
            "reported": street["reported_eps"]}


def revenue_street(ticker: str, target: str) -> dict | None:
    estimate = load_estimates(ticker)[1].get(target)
    if not estimate or estimate["consensus_revenue"] is None:
        return None
    return {"consensus": estimate["consensus_revenue"], "reported_date": (load(ticker).get(target) or {}).get("reported_date"),
            "reported": None}


def versus_consensus(model_rows: list[dict], street_of) -> tuple[dict, list[dict]]:
    rows = []
    for r in model_rows:
        street = street_of(r["ticker"], r["target"])
        if not street:
            continue
        actual = float(r["actual"])
        same_basis = street["reported"] is None or (ape(street["reported"], actual) or 0) <= SAME_BASIS
        if street["reported_date"] and r["as_of"] > street["reported_date"]:
            raise RuntimeError(f"{r['ticker']} {r['target']}: forecast as of {r['as_of']} is after the print")
        model_ape, consensus_ape = r["model_ape"], ape(street["consensus"], actual)
        rows.append({"ticker": r["ticker"], "target": r["target"], "as_of": r["as_of"],
                     "reported_date": street["reported_date"], "actual_gaap": actual,
                     "av_reported": street["reported"], "same_basis": same_basis,
                     "agent": rounded(float(r["forecast"])), "consensus": rounded(street["consensus"]),
                     "agent_ape": rounded(model_ape), "consensus_ape": rounded(consensus_ape),
                     "agent_closer": abs(float(r["forecast"]) - actual) < abs(street["consensus"] - actual),
                     "quadrant": quadrant(model_ape, consensus_ape)})
    matched = [r for r in rows if r["same_basis"]]
    wins = sum(r["agent_closer"] for r in matched)
    summary = {"quarters": len(rows), "same_basis": len(matched), "excluded_basis_mismatch": len(rows) - len(matched),
               "agent_closer": wins,
               "agent_closer_rate": rounded(wins / len(matched), 3) if matched else None,
               "agent_closer_ci95": [rounded(x, 3) for x in proportion_confint(wins, len(matched), method="wilson")] if matched else None,
               "agent_mdape": rounded(median(r["agent_ape"] for r in matched)) if matched else None,
               "consensus_mdape": rounded(median(r["consensus_ape"] for r in matched)) if matched else None,
               "wilcoxon_p": rounded(wilcoxon([r["agent_ape"] for r in matched], [r["consensus_ape"] for r in matched]).pvalue, 3) if len(matched) > 5 else None,
               "quadrants": {q: sum(r["quadrant"] == q for r in matched)
                             for q in ("both_close", "agent_beat_street", "agent_missed", "both_missed")}}
    return summary, rows


def pct(value):
    return "–" if value is None else f"{value * 100:.1f}%"


def report(label: str, acc: dict, consensus: dict) -> str:
    lines = [f"# Forecast accuracy: {label}", "",
             "Walk-forward: each forecast is made the day after a release, for the next quarter, with the agent's "
             "leakage probe on. Errors are absolute % errors against the first-reported SEC value.", "",
             "## Against actuals", "",
             "| Metric | Forecasts | Agent MdAPE | Naive MdAPE | Agent beats naive | 95% CI | Wilcoxon p |",
             "|---|---|---|---|---|---|---|"]
    for group, a in acc.items():
        ci = a["beats_naive_ci95"]
        lines.append(f"| {group} | {a['forecasts']} | {pct(a['model_mdape'])} | {pct(a['naive_mdape'])} | "
                     f"{a['beats_naive']}/{a['paired']} | {pct(ci[0]) + '–' + pct(ci[1]) if ci else '–'} | {a['wilcoxon_p'] or '–'} |")
    for metric, (street, rows) in consensus.items():
        ci = street["agent_closer_ci95"] or [None, None]
        basis = (f"{street['same_basis']} of {street['quarters']} quarters have a matching basis (Alpha Vantage's reported EPS "
                 f"within {SAME_BASIS:.0%} of SEC GAAP diluted EPS); {street['excluded_basis_mismatch']} are excluded "
                 "(adjusted vs GAAP, or split-adjusted)." if metric == "eps_diluted" else
                 f"All {street['quarters']} quarters: revenue has one basis. Consensus is the Alpha Vantage quarterly revenue "
                 "estimate average from the EARNINGS_ESTIMATES snapshot.")
        lines += ["", f"## {metric} against consensus (Alpha Vantage)", "",
                  f"Scored on the same SEC actual. {basis}", "",
                  f"- Agent closer than consensus: **{street['agent_closer']}/{street['same_basis']}** "
                  f"({pct(street['agent_closer_rate'])}, 95% CI {pct(ci[0])}–{pct(ci[1])})",
                  f"- MdAPE: agent {pct(street['agent_mdape'])}, consensus {pct(street['consensus_mdape'])} "
                  f"(Wilcoxon p {street['wilcoxon_p'] or '–'})", "",
                  f"| Quadrant (large miss > {LARGE_MISS:.0%}) | Quarters | Meaning |", "|---|---|---|",
                  f"| both_close | {street['quadrants']['both_close']} | Normal quarter |",
                  f"| agent_beat_street | {street['quadrants']['agent_beat_street']} | Agent right, Street wrong |",
                  f"| agent_missed | {street['quadrants']['agent_missed']} | Agent's own error: investigate |",
                  f"| both_missed | {street['quadrants']['both_missed']} | Genuine surprise |", "",
                  "| Ticker | Quarter | Actual | Agent | Consensus | Agent APE | Consensus APE | Quadrant |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in sorted((r for r in rows if r["same_basis"]), key=lambda r: (r["ticker"], r["target"])):
            lines.append(f"| {r['ticker']} | {r['target']} | {r['actual_gaap']:,} | {r['agent']:,.2f} | {r['consensus']:,} | "
                         f"{pct(r['agent_ape'])} | {pct(r['consensus_ape'])} | {r['quadrant']} |")
    return "\n".join(lines) + "\n"


def merged_samples(out: Path) -> list[dict]:
    by = {}
    for r in csv.DictReader((out / "forecasts.csv").open()):
        key = (r["ticker"], r["target"], r["metric"])
        by.setdefault(key, []).append(r)
    rows = []
    for samples in by.values():
        forecasts = [float(r["forecast"]) for r in samples if r["forecast"]]
        rows.append(samples[0] | {"forecast": str(median(forecasts)) if forecasts else "", "samples": len(samples)})
    return rows


def forward_report(label: str, rows: list[dict]) -> str:
    lines = [f"# Forward forecasts: {label}", "",
             "Made the day after each company's Q3 2026 release, for Q4 2026. Actuals are TBD until the Q4 reports "
             "(Feb 2027). Consensus is the Alpha Vantage quarterly EPS average at the snapshot date (street basis, "
             "which may differ from GAAP diluted EPS).", "",
             "| Ticker | As of | Metric | Agent | Seasonal naive | Consensus EPS | Analysts | Snapshot | Actual |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["ticker"], r["metric"] != "revenue", r["metric"])):
        fetched, estimates = load_estimates(r["ticker"])
        street = estimates.get(r["target"], {}) if r["metric"] == "eps_diluted" else {}
        naive = f"{float(r['seasonal_naive']):,.2f}" if r["seasonal_naive"] else "–"
        lines.append(f"| {r['ticker']} | {r['as_of']} | {r['metric']} | {float(r['forecast']):,.2f} | {naive} | "
                     f"{street.get('consensus_eps') or '–'} | {int(street['analysts']) if street.get('analysts') else '–'} | "
                     f"{fetched if street else '–'} | TBD |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="defaults")
    ap.add_argument("--forward", action="store_true")
    args = ap.parse_args()
    out = RESULTS / args.label
    if args.forward:
        (out / "report.md").write_text(forward_report(args.label, merged_samples(out)))
        print((out / "report.md").read_text())
        return
    rows = []
    for r in merged_samples(out):
        actual = float(r["actual"])
        forecast = float(r["forecast"]) if r["forecast"] else None
        naive = float(r["seasonal_naive"]) if r["seasonal_naive"] else None
        group = "revenue" if r["metric"] == "revenue" else "eps_diluted" if r["metric"] == "eps_diluted" else "main_kpi"
        rows.append(r | {"group": group, "model_ape": ape(forecast, actual), "naive_ape": ape(naive, actual)})
    acc = accuracy(rows)
    scored = [r for r in rows if r["model_ape"] is not None]
    consensus = {"eps_diluted": versus_consensus([r for r in scored if r["group"] == "eps_diluted"], eps_street),
                 "revenue": versus_consensus([r for r in scored if r["group"] == "revenue"], revenue_street)}
    (out / "summary.json").write_text(json.dumps({"accuracy": acc, "consensus": consensus["eps_diluted"][0],
                                                  "consensus_revenue": consensus["revenue"][0]}, indent=2))
    for metric, name in (("eps_diluted", "consensus.csv"), ("revenue", "consensus-revenue.csv")):
        street_rows = consensus[metric][1]
        with (out / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(street_rows[0]))
            writer.writeheader()
            writer.writerows(street_rows)
    (out / "report.md").write_text(report(args.label, acc, consensus))
    print(json.dumps({"accuracy": acc, "consensus": {k: v[0] for k, v in consensus.items()}}, indent=1))


if __name__ == "__main__":
    main()
