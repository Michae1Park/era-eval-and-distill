import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import median

from agentic import BANDS, band, far_off

RESULTS = Path(__file__).resolve().parents[2] / "results" / "forecast"
MARKS = ((1.0, "big win"), (0.5, "win"), (0.1, "small win"), (-0.1, "tie"), (-0.5, "small loss"), (-1.0, "loss"),
         (float("-inf"), "big loss"))
ORDER = [name for _, name in MARKS]
MIN_AGGREGATE = 5


def number(v: str) -> float | None:
    return None if v in ("", None) else float(v)


def comparable(r: dict) -> bool:
    return r["consensus"] is not None and (r["metric"] == "revenue" or r["consensus_same_basis"])


def mark(r: dict) -> str:
    width = band(r["metric"], r["actual"])
    margin = (abs(r["consensus"] - r["actual"]) - abs(r["agent"] - r["actual"])) / width
    return next(name for floor, name in MARKS if margin >= floor)


def pct(value: float, actual: float) -> str:
    return f"{(value - actual) / abs(actual):+.1%}" if actual else "n/a"


def hit(value: float, r: dict) -> str:
    return " ✓" if abs(value - r["actual"]) <= band(r["metric"], r["actual"]) else ""


def section(rows: list[dict], metric: str) -> list[str]:
    rows = [r for r in rows if r["metric"] == metric and r["actual"] is not None]
    title = "Revenue" if metric == "revenue" else "GAAP EPS"
    out = [f"### {title}", "", "| Forecast | Agent error | Defaults error | vs. consensus |", "|---|---|---|---|"]
    for r in rows:
        name = f"{r['ticker']} {r['target']}" + (" (far off)" if far_off(r, metric) else "")
        versus = mark(r) if comparable(r) else "basis differs"
        out.append(f"| {name} | {pct(r['agent'], r['actual'])}{hit(r['agent'], r)} | "
                   f"{pct(r['defaults'], r['actual'])}{hit(r['defaults'], r)} | {versus} |")
    scored = [r for r in rows if comparable(r)]
    counts = Counter(mark(r) for r in scored)

    def ballpark(source, among):
        return f"{sum(abs(r[source] - r['actual']) <= band(metric, r['actual']) for r in among)}/{len(among)}"

    def mdape(source, among):
        if not among or (source == "consensus" and len(among) < MIN_AGGREGATE):
            return "–"
        return f"{median(abs(r[source] - r['actual']) / abs(r['actual']) for r in among):.1%}"

    out += ["", f"Against consensus on {len(scored)} comparable forecasts: "
                + ", ".join(f"{name} {counts[name]}" for name in ORDER) + ".", "",
            "| Comparable forecasts | Agent | Defaults | Consensus |", "|---|---|---|---|",
            f"| Within the ballpark band | {ballpark('agent', scored)} | {ballpark('defaults', scored)} | {ballpark('consensus', scored)} |",
            f"| Median % error | {mdape('agent', scored)} | {mdape('defaults', scored)} | {mdape('consensus', scored)} |", ""]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Publishable forecast results: consensus only as aggregates and graded marks")
    ap.add_argument("label")
    ap.add_argument("--agent", default="mean_ensemble", help="forecasts.csv column scored as the agent")
    args = ap.parse_args()
    out = RESULTS / args.label
    rows = [r | {k: number(r[k]) for k in ("actual", "defaults", "consensus")} | {"agent": number(r[args.agent])}
            | {"consensus_same_basis": r["consensus_same_basis"] == "True"}
            for r in csv.DictReader((out / "forecasts.csv").open())]
    lines = [f"# {args.label} (publishable)", "",
             "Consensus is shown only as aggregates and as a mark per forecast. The margin is consensus's absolute error "
             "minus the agent's, in ballpark bands (revenue 2%; EPS 10% or 0.05): big win ≥ 1 band, win ≥ 0.5, small win ≥ 0.1, "
             "tie within ±0.1, small loss ≥ −0.5, loss ≥ −1, big loss below. ✓ = within the band. EPS is compared only where the street figure is on a "
             "GAAP basis. The consensus median is omitted below "
             f"{MIN_AGGREGATE} comparable forecasts.", ""]
    for metric in BANDS:
        lines += section(rows, metric)
    (out / "public.md").write_text("\n".join(lines))
    print(out / "public.md")


if __name__ == "__main__":
    main()
