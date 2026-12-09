import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from agentic import BANDS, band, far_off, summary as summarize

RESULTS = Path(__file__).resolve().parents[2] / "results" / "forecast"
SOURCES = ("agent", "defaults", "consensus", "old_agent")
UNITS = {"revenue": ("USD M", "{:,.0f}", "{:+,.0f}"), "eps_diluted": ("USD/share", "{:.2f}", "{:+.2f}")}


def number(v: str) -> float | None:
    return None if v in ("", None) else float(v)


def cell(value, actual, metric, comparable=True) -> str:
    if value is None:
        return "–"
    _, level, delta = UNITS[metric]
    error = value - actual
    pct = f"{error / abs(actual):+.1%}" if actual else "n/a"
    mark = "✓" if abs(error) <= band(metric, actual) else ""
    return f"{level.format(value)} ({delta.format(error)}, {pct}){mark}{'' if comparable else ' ⚠'}"


def table(rows: list[dict], metric: str) -> list[str]:
    unit = UNITS[metric][0]
    out = [f"### {'Revenue' if metric == 'revenue' else 'GAAP EPS'} ({unit})", "",
           "| Forecast | Actual | Agent | Defaults | Consensus | Old agent |", "|---|---|---|---|---|---|"]
    for r in rows:
        if r["metric"] != metric:
            continue
        comparable = metric == "revenue" or r["consensus_same_basis"]
        name = f"{r['ticker']} {r['target'][-2:]}" + (" **far off**" if far_off(r, metric) else "")
        out.append(f"| {name} | {UNITS[metric][1].format(r['actual'])} | {cell(r['agent'], r['actual'], metric)} | "
                   f"{cell(r['defaults'], r['actual'], metric)} | {cell(r['consensus'], r['actual'], metric, comparable)} | "
                   f"{cell(r['old_agent'], r['actual'], metric)} |")
    return out


def tools(traces: list[dict]) -> list[str]:
    used, data = Counter(), Counter()
    for t in traces:
        for s in t["steps"]:
            if not s.get("name"):
                continue
            used[s["name"]] += 1
            if s["name"] in ("financials", "market_data", "crosscheck"):
                a = s.get("arguments") or {}
                data[f"{s['name']}: {a.get('metric') or a.get('series') or a.get('company') or ''}"] += 1
    out = ["## Tool use", "", "| Tool | Calls |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in used.most_common()]
    out += ["", "| Data asked for | Calls |", "|---|---|"]
    return out + [f"| {k} | {v} |" for k, v in data.most_common()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    args = ap.parse_args()
    out = RESULTS / args.label
    rows = [r | {k: number(r[k]) for k in ("actual", *SOURCES)} | {"consensus_same_basis": r["consensus_same_basis"] == "True"}
            for r in csv.DictReader((out / "forecasts.csv").open())]
    traces = [json.loads(line) for line in (out / "traces.jsonl").open()]
    summary = summarize(rows, traces)
    lines = [f"# {args.label}", "", f"{summary['forecasts']} forecasts, {summary['runs']} runs, "
             f"{summary['runs_with_changes']} runs proposed changes, median {summary['tool_calls_median']} tool calls.", "",
             "Each cell: forecast (error, % error). ✓ = within the ballpark band; ⚠ = consensus not on a GAAP basis; "
             "far off = defaults and consensus both missed by over 3 bands.", ""]
    for metric in BANDS:
        s = summary[metric]
        b = s["ballpark"]
        lines += table(rows, metric)
        lines += ["", f"Ballpark ({b['band']}):", "", "| | " + " | ".join(SOURCES) + " |", "|---|" + "---|" * len(SOURCES)]
        for scope in ("all", "excluding_far_off"):
            lines.append(f"| {scope.replace('_', ' ')} | " + " | ".join(b[scope][k] for k in SOURCES) + " |")
        lines += ["", f"Median absolute error: agent {s['median_abs_error']['ensemble']}, defaults "
                      f"{s['median_abs_error']['defaults']}, consensus {s['median_abs_error']['consensus']}. "
                      f"Agent closer than defaults where it moved: {s['ensemble_closer_than_defaults']}; "
                      f"closer than consensus: {s['vs_consensus']['ensemble']}.", ""]
    split = out / "eps_split.csv"
    if split.exists():
        parts = ("operating", "other_income", "tax", "shares", "reported_vs_model")
        lines += ["## GAAP EPS error by source (USD/share, forecast minus actual)", "",
                  "| Forecast | Source | Error | Operating | Other income | Tax | Shares | Reported vs model |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in csv.DictReader(split.open()):
            lines.append(f"| {r['ticker']} {r['target'][-2:]} | {r['source']} | {float(r['error']):+.2f} | "
                         + " | ".join(f"{float(r[p]):+.2f}" for p in parts) + " |")
        lines.append("")
    moves = summary["each_change_moves_toward_actual"]
    lines += ["## Changes that moved toward the actual", "", "| Driver | Revenue | EPS |", "|---|---|---|"]
    lines += [f"| {k} | {moves['revenue'].get(k, '–')} | {moves['eps_diluted'].get(k, '–')} |"
              for k in sorted(set(moves["revenue"]) | set(moves["eps_diluted"]))]
    lines += ["", *tools(traces), ""]
    (out / "report.md").write_text("\n".join(lines))
    print(out / "report.md")


if __name__ == "__main__":
    main()
