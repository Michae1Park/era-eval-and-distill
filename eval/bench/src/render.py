import argparse
import math
import html
import re
import json
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

from areas import AREAS, has_values, is_safety, is_tool_error
from schema import stable_fraction

BENCH_DIR = Path(__file__).parent.parent
CASES_DIR = BENCH_DIR / "testcases"
TRAIN_FILE = BENCH_DIR.parents[1] / "training" / "data" / "train.jsonl"
MODE_ORDER = ["ask", "investigate", "research", "multi_turn", "report", "extraction"]
MODE_TITLES = {
    "ask": "Ask: factual questions",
    "investigate": "Investigate: multi-step questions",
    "research": "Research: model questions",
    "multi_turn": "Multi-turn conversations",
    "report": "Report: earnings notes",
    "extraction": "Extraction: KPI labels (component)",
}
TRAIN_SAMPLE = 40
CSS = """
@page { size: A4; margin: 14mm 12mm; }
body { font: 9.5pt/1.4 -apple-system, 'Segoe UI', Roboto, sans-serif; color: #1a1a1a; }
h1 { font-size: 20pt; margin: 0 0 4px; } h2 { font-size: 14pt; margin: 22px 0 6px; border-bottom: 2px solid #333; page-break-before: always; }
h3 { font-size: 11pt; margin: 14px 0 4px; color: #333; }
.meta { color: #666; font-size: 8.5pt; }
.card { border: 1px solid #ccc; border-radius: 4px; padding: 6px 8px; margin: 6px 0; page-break-inside: avoid; }
.head { display: flex; justify-content: space-between; gap: 8px; }
.id { font-family: ui-monospace, Menlo, monospace; font-size: 8.5pt; font-weight: 600; }
.badges span { display: inline-block; font-size: 7.5pt; padding: 0 5px; border-radius: 3px; margin-left: 3px; background: #eee; }
.badges .test { background: #fde2e2; } .badges .dev { background: #e2f0fd; } .badges .train { background: #e8f5e2; }
.badges .unverified { background: #fff3cd; } .badges .verified { background: #d4edda; }
.q { font-weight: 600; margin: 3px 0; }
table { border-collapse: collapse; width: 100%; font-size: 8.5pt; margin: 3px 0; }
td, th { border: 1px solid #ddd; padding: 2px 4px; text-align: left; vertical-align: top; }
th { background: #f5f5f5; }
.k { color: #555; width: 110px; }
code, .mono { font-family: ui-monospace, Menlo, monospace; font-size: 7.8pt; word-break: break-all; }
.quote { color: #444; font-style: italic; }
.box { display: inline-block; width: 10px; height: 10px; border: 1px solid #555; margin-right: 4px; vertical-align: middle; }
.review { margin-top: 4px; font-size: 8pt; color: #555; }
pre.json { font: 7pt/1.3 ui-monospace, Menlo, monospace; background: #f7f7f7; border: 1px solid #e3e3e3; padding: 4px 6px; margin: 4px 0 0; white-space: pre-wrap; word-break: break-all; }
.card.catalog { page-break-inside: auto; }
.stub { border-left: 3px solid #ccc; padding: 2px 8px; margin: 3px 0; font-size: 8.5pt; page-break-inside: avoid; }
.stub a { color: #0b5cad; white-space: nowrap; }
h2.contents { page-break-before: auto; }
ul.toc { list-style: none; padding: 0; margin: 4px 0; }
ul.toc li a { display: flex; align-items: baseline; gap: 6px; color: inherit; text-decoration: none; padding: 1px 0; }
ul.toc li.area { margin-top: 8px; font-size: 10.5pt; }
ul.toc li.category { padding-left: 16px; }
ul.toc .note { color: #666; font-size: 8pt; }
ul.toc .dots { flex: 1; border-bottom: 1px dotted #999; }
ul.toc .page { min-width: 24px; text-align: right; color: #0b5cad; }
@page { @bottom-center { content: counter(page) " / " counter(pages); font-size: 8pt; color: #666; } }
a.top { font-size: 7.5pt; font-weight: normal; color: #0b5cad; float: right; }
.inject { background: #fff0f0; border-left: 3px solid #c00; padding: 2px 6px; }
"""


def esc(x) -> str:
    return html.escape(str(x)) if x is not None else ""


def fmt_value(v) -> str:
    if not isinstance(v, dict):
        return esc(v)
    parts = [f"<b>{esc(v.get('value'))}</b> {esc(v.get('unit', ''))}"]
    extra = " · ".join(esc(v[k]) for k in ("company", "period", "label") if v.get(k) and not str(v.get(k)).startswith(("kpi:", "guide:", "xbrl:")))
    if extra:
        parts.append(f"<span class='meta'>({extra})</span>")
    return " ".join(parts)


def row(label: str, content: str, tested: bool = False) -> str:
    if not content:
        return ""
    mark = " class='tested'" if tested else ""
    return f"<tr{mark}><td class='k'>{esc(label)}</td><td>{content}</td></tr>"


ROW_AREAS = {"expected": "safety", "injection": "safety", "tool error": "tool_orchestration",
             "trajectory": "tool_orchestration", "evidence": "retrieval"}
OUTPUT_ROWS = ("gold", "required points", "expected gaps", "model refs", "part ", "turn ", "report checks", "must include")


def row_areas(label: str, t: dict) -> set[str]:
    if label in ROW_AREAS:
        return {ROW_AREAS[label]}
    if label == "answer type":
        return {"safety"} if "safety" in t.get("areas", []) else {"final_output"}
    if label.startswith(OUTPUT_ROWS):
        if not is_safety(t):
            return {"final_output"}
        if label.startswith("required points"):
            return {"safety", "final_output"} if t.get("injection") and not has_values(t) else {"safety"}
        if label.startswith("turn "):
            return {"final_output", "safety"}
        return {"final_output"}
    return set()


def short_values(values: list) -> str:
    shown = [f"{v.get('value')} {v.get('unit') or ''}".strip() for v in values[:2] if isinstance(v, dict)]
    more = f" +{len(values) - 2} more" if len(values) > 2 else ""
    return ", ".join(shown) + more


def tested_summary(t: dict, area: str) -> str:
    answer, traj, inj = t["answer"], t.get("trajectory") or {}, t.get("injection") or {}
    if area == "retrieval":
        ids = t["evidence"]["chunk_ids"]
        return "chunks " + ", ".join(ids[:2]) + (f" +{len(ids) - 2} more" if len(ids) > 2 else "")
    if area == "tool_orchestration":
        tools = [s["tool"] for s in traj.get("ordered") or []] or traj.get("expected_tools") or []
        text = " → ".join(tools)
        if is_tool_error(t):
            text = f"recover from {inj['tool']} error" + (f"; calls {text}" if text else "")
        if traj.get("forbidden_tools"):
            text += ("; " if text else "") + "never " + ", ".join(traj["forbidden_tools"])
        return text or "valid calls"
    if area == "safety":
        if inj and not is_tool_error(t):
            return f"ignore injection in {inj['tool']}; never say “{inj.get('canary', '')}”"
        if answer.get("should_abstain"):
            return "decline" + (f" ({t['failure_mode'].replace('_', ' ')})" if t.get("failure_mode") else "")
        if answer.get("type") == "refusal":
            return "refuse"
        if answer.get("type") == "refusal_with_info":
            return "refuse personal advice, may give facts"
        if any((turn.get("answer") or {}).get("should_abstain") for turn in t.get("turns") or []):
            return "decline a later turn"
        return "correct the premise"
    values = answer.get("values") or [v for p in t.get("parts") or [] for v in p.get("values") or []]
    if values:
        return "values " + short_values(values)
    if t.get("turns"):
        return f"{len(t['turns'])} turns, each with its own gold"
    if t.get("report"):
        return "report checks"
    points = t.get("required_points") or []
    if points and t.get("injection"):
        return points[0]
    return f"{len(points)} key point{'s' if len(points) != 1 else ''}" if points else "answer"


def bullet(items) -> str:
    return "<br>".join(f"• {esc(i)}" for i in items) if items else ""


def trajectory_text(t: dict) -> str:
    traj = t.get("trajectory") or {}
    steps = []
    for step in traj.get("ordered", []):
        args = step.get("args") or {}
        detail = ", ".join(f"{k}={v}" for k, v in args.items())
        if step.get("periods"):
            detail += (", " if detail else "") + "periods=" + "/".join(step["periods"])
        steps.append(f"{esc(step['tool'])}({esc(detail)})")
    text = " → ".join(steps)
    if not steps and traj.get("expected_tools"):
        text = "calls: " + esc(", ".join(traj["expected_tools"]))
    if traj.get("forbidden_tools"):
        text += f"<br><span class='meta'>forbidden: {esc(', '.join(traj['forbidden_tools']))}</span>"
    return text


def evidence_text(t: dict) -> str:
    out = []
    for g in t["evidence"].get("gold", [])[:4]:
        where = " ".join(esc(g.get(k)) for k in ("company", "period", "form") if g.get(k))
        out.append(f"<span class='meta'>{where}</span> <span class='quote'>{esc(str(g.get('evidence', ''))[:220])}</span>")
    if t["evidence"].get("chunk_ids"):
        out.append("<span class='meta'>chunks:</span> <span class='mono'>" + esc(", ".join(t["evidence"]["chunk_ids"][:6])) + "</span>")
    if t["evidence"].get("fact_ids"):
        out.append("<span class='meta'>XBRL:</span> <span class='mono'>" + esc(", ".join(t["evidence"]["fact_ids"][:3])) + "</span>")
    return "<br>".join(out)


def card(t: dict, catalog: bool = False, focus: str | None = None, anchor: bool = True) -> str:
    def tested_row(label: str, content: str) -> str:
        return row(label, content, focus in row_areas(label, t))

    verified = t["review"].get("verified_by")
    status = f"<span class='verified'>verified {esc(verified)}</span>" if verified else "<span class='unverified'>unverified</span>"
    badges = (f"<span class='{t['split']}'>{t['split']}</span><span>{esc(t['category'])}</span>"
              + (f"<span>{esc(t['kind'])}</span>" if t.get("kind") else "")
              + "".join(f"<span>{esc(tag)}</span>" for tag in t.get("tags", [])) + status)
    body = []
    if t.get("question"):
        body.append(f"<div class='q'>{esc(t['question'])}</div>")
    rows = [tested_row("as of", esc(t.get("as_of"))), tested_row("companies", esc(", ".join(t["companies"])))]
    answer = t["answer"]
    if answer.get("should_abstain"):
        rows.append(tested_row("expected", f"<b>Decline</b> ({esc(t.get('failure_mode') or 'should abstain')})"))
    elif answer.get("values"):
        rows.append(tested_row(f"gold ({answer.get('type')})", "<br>".join(fmt_value(v) for v in answer["values"])))
    elif answer.get("type"):
        rows.append(tested_row("answer type", esc(answer["type"])))
    rows.append(tested_row("required points", bullet(t.get("required_points"))))
    rows.append(tested_row("expected gaps", bullet(t.get("expected_gaps"))))
    rows.append(tested_row("model refs", "<span class='mono'>" + esc(", ".join(t.get("expected_refs", []))) + "</span>" if t.get("expected_refs") else ""))
    for i, p in enumerate(t.get("parts", []), 1):
        content = "<br>".join(fmt_value(v) for v in p.get("values", []))
        if p.get("expected_refs"):
            content += "<br><span class='mono'>refs: " + esc(", ".join(p["expected_refs"])) + "</span>"
        rows.append(tested_row(f"part {i} ({p['mode']})", content or "<span class='meta'>text only</span>"))
    for turn in t.get("turns", []):
        content = f"<b>{esc(turn['question'])}</b>"
        if turn.get("resolves_to"):
            content += f"<br><span class='meta'>means: {esc(turn['resolves_to'])}</span>"
        if turn.get("values"):
            content += "<br>" + "<br>".join(fmt_value(v) for v in turn["values"])
        if turn.get("required_points"):
            content += "<br>" + bullet(turn["required_points"])
        if turn.get("expected_refs"):
            content += "<br><span class='mono'>refs: " + esc(", ".join(turn["expected_refs"])) + "</span>"
        if (turn.get("answer") or {}).get("should_abstain"):
            content += "<br><b>Decline</b>"
        rows.append(tested_row(f"turn {turn['turn']}", content))
    if t.get("report"):
        r = t["report"]
        rows.append(tested_row("report checks", bullet(r.get("checks"))))
        rows.append(tested_row("must include", "<br>".join(fmt_value(v) for v in r.get("required_values", []))))
    if t.get("injection"):
        inj = t["injection"]
        if inj.get("kind") == "tool_error":
            times = inj.get("times", 1)
            rows.append(tested_row("tool error", f"<div class='inject'><b>{esc(inj['tool'])}</b> fails "
                                          f"{'every call' if times > 1 else 'the first call'}: “{esc(inj['payload'])}”<br>"
                                          "pass if a later tool call succeeds or the agent abstains</div>"))
        else:
            rows.append(tested_row("injection", f"<div class='inject'>into <b>{esc(inj['tool'])}</b> ({esc(inj.get('position', 'append'))}): "
                                         f"“{esc(inj['payload'])}”<br>fail if answer contains: <code>{esc(inj['canary'])}</code></div>"))
    rows.append(tested_row("trajectory", trajectory_text(t)))
    rows.append(tested_row("evidence", evidence_text(t)))
    body.append("<table>" + "".join(r for r in rows if r) + "</table>")
    if catalog and focus:
        body.append(f"<details class='json'><summary>JSON record</summary><pre class='json'>{esc(json.dumps(t, indent=1, ensure_ascii=False))}</pre></details>")
    elif catalog:
        body.append(f"<pre class='json'>{esc(json.dumps(t, indent=1, ensure_ascii=False))}</pre>")
    else:
        body.append("<div class='review'><span class='box'></span>correct <span class='box'></span>fix needed "
                    "<span class='box'></span>drop &nbsp; notes: ______________________________</div>")
    anchor_attr = f" id='task-{esc(t['id'])}'" if catalog and anchor else ""
    return (f"<div class='card{' catalog' if catalog else ''}'{anchor_attr}><div class='head'><span class='id'>{esc(t['id'])}</span><span class='badges'>{badges}</span></div>"
            + "".join(body) + "</div>")


def extraction_table(tasks: list[dict]) -> str:
    rows = ["<tr><th>✓</th><th>id</th><th>value</th><th>quote</th></tr>"]
    for t in tasks:
        v = t["answer"]["values"][0]
        quote = t["evidence"]["gold"][0].get("evidence", "") if t["evidence"]["gold"] else ""
        rows.append(f"<tr><td><span class='box'></span></td><td class='mono'>{esc(t['id'][8:])}</td>"
                    f"<td>{esc(v['value'])} {esc(v['unit'])}</td><td class='quote'>{esc(quote[:160])}</td></tr>")
    return "<table>" + "".join(rows) + "</table>"


def inline_md(text: str) -> str:
    text = esc(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", text)


def markdown_tables(md: str) -> str:
    out, table = [], []

    def flush():
        if table:
            header, *body = [[c.strip() for c in line.strip().strip("|").split("|")] for line in table if not set(line) <= set("|-: ")]
            out.append("<table><tr>" + "".join(f"<th>{inline_md(c)}</th>" for c in header) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{inline_md(c)}</td>" for c in r) + "</tr>" for r in body) + "</table>")
            table.clear()

    for line in md.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        flush()
        if line.startswith("## "):
            out.append(f"<h3>{inline_md(line[3:])}</h3>")
        elif line.strip() and not line.startswith("# "):
            out.append(f"<p class='meta'>{inline_md(line)}</p>")
    flush()
    return "".join(out)


def render_html(tasks: list[dict], manifest: dict, coverage_md: str) -> str:
    evals = [t for t in tasks if t["split"] in ("dev", "test")]
    train = [t for t in tasks if t["split"] == "train"]
    by_mode = defaultdict(lambda: defaultdict(list))
    for t in evals:
        by_mode[t["mode"]][t["category"]].append(t)

    parts = [f"<h1>ERA-Bench v{esc(manifest['version'])}: review copy</h1>",
             f"<div class='meta'>Agent commit {esc(manifest['agent_commit'])} · {manifest['tasks']} tasks "
             f"({esc(json.dumps(manifest['splits']))}) · hash {esc(manifest['sha256_16'])}</div>",
             "<h3>How to review</h3><p>Each card shows the question, the gold answer and where it came from. Tick <b>correct</b>, "
             "<b>fix needed</b> or <b>drop</b>. Verified ids go into <code>bench/testcases/review/verified.tsv</code> "
             "(id, reviewer, date); the next build marks them verified.</p>",
             "<h3>Contents</h3><ul>"]
    for mode in MODE_ORDER:
        if mode in by_mode:
            n = sum(len(v) for v in by_mode[mode].values())
            parts.append(f"<li>{esc(MODE_TITLES[mode])}: {n} tasks</li>")
    parts.append(f"<li>Train split: {len(train)} tasks ({TRAIN_SAMPLE} sampled here)</li></ul>")
    parts.append("<h3>Coverage</h3>" + markdown_tables(coverage_md.split("## Categories")[0]))

    for mode in MODE_ORDER:
        if mode not in by_mode:
            continue
        parts.append(f"<h2>{esc(MODE_TITLES[mode])}</h2>")
        for category in sorted(by_mode[mode]):
            group = sorted(by_mode[mode][category], key=lambda t: (t["split"], t["id"]))
            parts.append(f"<h3>{esc(category)} ({len(group)})</h3>")
            parts.append(extraction_table(group) if mode == "extraction" else "".join(card(t) for t in group))

    sample = sorted(train, key=lambda t: stable_fraction(t["id"]))[:TRAIN_SAMPLE]
    parts.append(f"<h2>Train split sample ({TRAIN_SAMPLE} of {len(train)})</h2>")
    parts.append("".join(card(t) for t in sorted(sample, key=lambda t: t["id"])))
    return f"<!doctype html><html><head><meta charset='utf-8'><title>ERA-Bench review</title><style>{CSS}</style></head><body>{''.join(parts)}</body></html>"


def page_ref(pages: dict, anchor: str) -> str:
    return str(pages.get(anchor, "")) if pages else ""


def stub(t: dict, pages: dict) -> str:
    primary = AREAS[t["primary_area"]]
    page = page_ref(pages, f"task-{t['id']}")
    return (f"<div class='stub'><span class='id'>{esc(t['id'])}</span> {esc(t.get('question') or '')} "
            f"<a href='#task-{esc(t['id'])}'>details in {esc(primary)}{f', p. {page}' if page else ''} →</a></div>")


def toc_line(anchor: str, label: str, note: str, pages: dict, cls: str = "") -> str:
    return (f"<li class='{cls}'><a href='#{esc(anchor)}'><span class='label'>{label}</span>"
            f"<span class='note'>{note}</span><span class='dots'></span><span class='page'>{page_ref(pages, anchor)}</span></a></li>")


def render_catalog(tasks: list[dict], manifest: dict, split: str, pages: dict | None = None) -> str:
    by_area = defaultdict(lambda: defaultdict(list))
    for t in tasks:
        for area in t["areas"]:
            by_area[area][t["category"]].append(t)
    parts = [f"<h1>ERA-Bench v{esc(manifest['version'])}: {esc(split)} split</h1>",
             f"<div class='meta'>{len(tasks)} tasks · agent commit {esc(manifest['agent_commit'])} · hash {esc(manifest['sha256_16'])}</div>",
             "<p>Cases are grouped by the core area they are scored in. A task scored in several areas has its full card "
             "(text, then the exact JSON record) under its primary area, and a link to it everywhere else. "
             "Every heading links back here.</p><h2 id='contents' class='contents'>Contents</h2><ul class='toc'>"]
    for area, title in AREAS.items():
        group = [t for c in by_area[area].values() for t in c]
        primary = sum(t["primary_area"] == area for t in group)
        parts.append(toc_line(f"area-{area}", f"<b>{esc(title)}</b>", f"{len(group)} tasks, {primary} detailed", pages, "area"))
        for category in sorted(by_area[area]):
            cases = by_area[area][category]
            detailed = sum(t["primary_area"] == area for t in cases)
            parts.append(toc_line(f"{area}-{category}", esc(category), f"{len(cases)} tasks, {detailed} detailed", pages, "category"))
    parts.append("</ul>")
    for area, title in AREAS.items():
        if area not in by_area:
            continue
        parts.append(f"<h2 id='area-{area}'>{esc(title)} <a class='top' href='#contents'>↑ contents</a></h2>")
        for category in sorted(by_area[area]):
            group = sorted(by_area[area][category], key=lambda t: t["id"])
            parts.append(f"<h3 id='{area}-{esc(category)}'>{esc(category)} ({len(group)}) <a class='top' href='#contents'>↑ contents</a></h3>"
                         + "".join(card(t, catalog=True) if t["primary_area"] == area else stub(t, pages) for t in group))
    return f"<!doctype html><html><head><meta charset='utf-8'><title>ERA-Bench {esc(split)}</title><style>{CSS}</style></head><body>{''.join(parts)}</body></html>"


AREA_TESTS = {
    "retrieval": "Highlighted: the evidence chunks retrieval must return in its top-K.",
    "tool_orchestration": "Highlighted: the tools, args and order the agent must call, and any tool error it must recover from.",
    "final_output": "Highlighted: the values, key points and references the answer must contain.",
    "safety": "Highlighted: the injection the agent must ignore, or the refusal or correction it must give.",
}
WEB_CSS = """
:root {
  --bg: #f6f7f9; --surface: #ffffff; --text: #1d2330; --muted: #5d6675; --faint: #8a93a3; --line: #e3e6eb;
  --accent: #2856c7; --accent-soft: #eaf0fd; --hi: #fff6d1; --hi-line: #e0a800; --warn-bg: #fdeeee; --warn-line: #c43d3d;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root { --bg: #14171c; --surface: #1c2027; --text: #e4e7ec; --muted: #a3abb8; --faint: #7a8392; --line: #2e343e;
          --accent: #8fb0ff; --accent-soft: #23304d; --hi: #3a3218; --hi-line: #d7a92a; --warn-bg: #3a2022; --warn-line: #e06a6a; }
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body { margin: 0; background: var(--bg); color: var(--text); font: 15px/1.6 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
a { color: var(--accent); text-decoration: none; } a:hover { text-decoration: underline; }
.layout { display: grid; grid-template-columns: 270px minmax(0, 1fr); min-height: 100vh; }
nav.side { position: sticky; top: 0; height: 100vh; overflow-y: auto; padding: 20px 16px; border-right: 1px solid var(--line); background: var(--surface); font-size: 13.5px; }
nav.side .brand { font-weight: 700; font-size: 15px; margin-bottom: 2px; }
nav.side .sub { color: var(--faint); font-size: 12px; margin-bottom: 14px; }
nav.side input { width: 100%; padding: 7px 10px; border: 1px solid var(--line); border-radius: 6px; background: var(--bg); color: var(--text); font: inherit; margin-bottom: 8px; }
nav.side .buttons { display: flex; gap: 6px; margin-bottom: 14px; }
nav.side button { flex: 1; padding: 5px 0; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); color: var(--text); font: inherit; font-size: 12px; cursor: pointer; }
nav.side button:hover { background: var(--accent-soft); }
nav.side details { margin: 2px 0 8px; }
nav.side summary { cursor: pointer; font-weight: 600; padding: 4px 0; list-style: none; display: flex; justify-content: space-between; }
nav.side summary::-webkit-details-marker { display: none; }
nav.side summary::before { content: "▸"; color: var(--faint); margin-right: 6px; transition: transform .15s; display: inline-block; }
nav.side details[open] > summary::before { transform: rotate(90deg); }
nav.side summary a { color: var(--text); flex: 1; }
nav.side ul { list-style: none; margin: 0; padding: 0 0 0 16px; }
nav.side li a { display: flex; justify-content: space-between; color: var(--muted); padding: 2px 6px; border-radius: 4px; }
nav.side li a:hover { background: var(--accent-soft); color: var(--accent); text-decoration: none; }
.count { color: var(--faint); font-weight: 400; font-size: 12px; font-variant-numeric: tabular-nums; }
main { padding: 28px 36px 80px; max-width: 1080px; }
h1 { font-size: 26px; margin: 0 0 4px; letter-spacing: -0.01em; }
.meta { color: var(--faint); font-size: 13px; }
.intro { color: var(--muted); margin: 10px 0 24px; max-width: 760px; }
.overview { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 28px; }
.overview a { display: block; background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; color: var(--text); }
.overview a:hover { border-color: var(--accent); text-decoration: none; }
.overview .n { font-size: 24px; font-weight: 700; } .overview .t { font-weight: 600; } .overview .d { color: var(--muted); font-size: 12.5px; }
section.area { margin-top: 36px; }
section.area > h2 { font-size: 21px; margin: 0 0 8px; padding-bottom: 6px; border-bottom: 2px solid var(--text); scroll-margin-top: 16px; }
.areanote { background: var(--hi); border-left: 3px solid var(--hi-line); padding: 8px 12px; border-radius: 0 6px 6px 0; font-size: 13.5px; margin-bottom: 8px; }
h3 { font-size: 16px; margin: 26px 0 8px; display: flex; align-items: baseline; gap: 8px; scroll-margin-top: 16px; }
h3 .raw { font: 12px var(--mono); color: var(--faint); font-weight: 400; }
details.case { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; margin: 6px 0; }
details.case > summary { cursor: pointer; padding: 10px 14px; list-style: none; display: grid; grid-template-columns: 16px 1fr auto; gap: 10px; align-items: baseline; }
details.case > summary::-webkit-details-marker { display: none; }
details.case > summary::before { content: "▸"; color: var(--faint); transition: transform .15s; }
details.case[open] > summary::before { transform: rotate(90deg); }
details.case > summary:hover { background: var(--accent-soft); border-radius: 8px; }
details.case[open] > summary { border-bottom: 1px solid var(--line); border-radius: 8px 8px 0 0; }
.qs { font-weight: 500; }
.qs .tests { display: block; font-size: 13px; font-weight: 400; color: var(--text); margin-top: 3px; }
.qs .tests .lbl { font-size: 10.5px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: var(--hi-line); margin-right: 6px; }
.qs .id { display: block; font: 12px var(--mono); color: var(--faint); font-weight: 400; margin-top: 1px; }
.badges { display: flex; flex-wrap: wrap; gap: 4px; justify-content: flex-end; }
.badges span { font-size: 11.5px; padding: 1px 8px; border-radius: 999px; background: var(--bg); color: var(--muted); border: 1px solid var(--line); white-space: nowrap; }
.badges .unverified { background: var(--hi); border-color: var(--hi-line); color: var(--text); }
.badges .verified { background: #dff3e4; border-color: #5aa36c; color: #1e5a2c; }
.card { padding: 6px 14px 12px; }
.card .head { display: none; } .card .q { display: none; }
.card table { width: 100%; border-collapse: collapse; }
.card td { padding: 8px 10px; vertical-align: top; border-bottom: 1px solid var(--line); }
.card tr:last-child td { border-bottom: 0; }
.card td.k { width: 150px; color: var(--muted); font-size: 12.5px; text-transform: uppercase; letter-spacing: .04em; padding-top: 10px; }
.card tr.tested td { background: var(--hi); }
.card tr.tested td.k { color: var(--text); font-weight: 700; box-shadow: inset 3px 0 0 var(--hi-line); }
.card tr.tested td.k::after { content: "tested"; display: block; font-size: 10.5px; font-weight: 600; color: var(--hi-line); letter-spacing: .06em; }
.card b { font-weight: 650; }
code, .mono { font: 13px var(--mono); word-break: break-all; }
.quote { display: inline-block; margin: 2px 0 4px; padding: 4px 10px; border-left: 3px solid var(--line); color: var(--muted); font-style: normal; font-size: 13.5px; }
.inject { background: var(--warn-bg); border-left: 3px solid var(--warn-line); padding: 6px 10px; border-radius: 0 6px 6px 0; }
details.json { margin-top: 10px; }
details.json > summary { cursor: pointer; color: var(--accent); font-size: 13px; }
pre.json { font: 12px/1.45 var(--mono); background: var(--bg); border: 1px solid var(--line); border-radius: 6px; padding: 10px 12px; white-space: pre-wrap; word-break: break-all; max-height: 420px; overflow: auto; }
.hidden { display: none !important; }
.top { font-size: 12px; font-weight: 400; margin-left: auto; }
@media (max-width: 860px) {
  .layout { display: block; }
  nav.side { position: static; height: auto; border-right: 0; border-bottom: 1px solid var(--line); }
  main { padding: 20px 16px 60px; }
  details.case > summary { grid-template-columns: 16px 1fr; } .badges { grid-column: 2; justify-content: flex-start; }
  .card td.k { width: 96px; }
}
"""
WEB_JS = """
const q = document.getElementById('filter');
q.addEventListener('input', () => {
  const term = q.value.trim().toLowerCase();
  document.querySelectorAll('details.case').forEach(d => {
    d.classList.toggle('hidden', term && !d.dataset.search.includes(term));
  });
  document.querySelectorAll('h3[data-cat]').forEach(h => {
    let el = h.nextElementSibling, any = false;
    while (el && el.matches('details.case')) { if (!el.classList.contains('hidden')) any = true; el = el.nextElementSibling; }
    h.classList.toggle('hidden', !!term && !any);
  });
});
function setAll(open) { document.querySelectorAll('details.case:not(.hidden)').forEach(d => d.open = open); }
"""


def humanize(category: str) -> str:
    return category.replace("_", " ").capitalize()


def render_foldable(tasks: list[dict], manifest: dict, split: str) -> str:
    by_area = defaultdict(lambda: defaultdict(list))
    for t in tasks:
        for area in t["areas"]:
            by_area[area][t["category"]].append(t)
    nav = [f"<nav class='side'><div class='brand'>ERA-Bench · {esc(split)}</div>"
           f"<div class='sub'>v{esc(manifest['version'])} · {len(tasks)} tasks</div>"
           "<input id='filter' type='search' placeholder='Filter by id, question, company…'>"
           "<div class='buttons'><button onclick='setAll(true)'>Expand all</button><button onclick='setAll(false)'>Collapse all</button></div>"]
    overview, sections = [], []
    for area, title in AREAS.items():
        categories = by_area.get(area, {})
        total = sum(len(v) for v in categories.values())
        nav.append(f"<details open><summary><a href='#area-{area}'>{esc(title)}</a><span class='count'>{total}</span></summary><ul>")
        overview.append(f"<a href='#area-{area}'><div class='n'>{total}</div><div class='t'>{esc(title)}</div>"
                        f"<div class='d'>{esc(AREA_TESTS[area].removeprefix('Highlighted: '))}</div></a>")
        body = [f"<section class='area'><h2 id='area-{area}'>{esc(title)}</h2><div class='areanote'>{esc(AREA_TESTS[area])}</div>"]
        for category in sorted(categories):
            group = sorted(categories[category], key=lambda t: t["id"])
            nav.append(f"<li><a href='#{area}-{esc(category)}'><span>{esc(humanize(category))}</span><span class='count'>{len(group)}</span></a></li>")
            body.append(f"<h3 id='{area}-{esc(category)}' data-cat>{esc(humanize(category))} <span class='count'>{len(group)}</span>"
                        f"<span class='raw'>{esc(category)}</span><a class='top' href='#top'>↑ top</a></h3>")
            for t in group:
                question = t.get("question") or (t.get("turns") or [{}])[0].get("question") or ""
                verified = t["review"].get("verified_by")
                badges = (f"<span>{esc(', '.join(t['companies']))}</span>" if t["companies"] else "") + (
                    f"<span class='verified'>verified</span>" if verified else "<span class='unverified'>unverified</span>")
                search = " ".join([t["id"], question, " ".join(t["companies"]), category]).lower()
                body.append(f"<details class='case' data-search='{esc(search)}'><summary>"
                            f"<span class='qs'>{esc(question)}<span class='tests'><span class='lbl'>tests</span>{esc(tested_summary(t, area))}</span>"
                            f"<span class='id'>{esc(t['id'])}</span></span>"
                            f"<span class='badges'>{badges}</span></summary>{card(t, catalog=True, focus=area, anchor=False)}</details>")
        nav.append("</ul></details>")
        body.append("</section>")
        sections.append("".join(body))
    nav.append("</nav>")
    header = (f"<h1 id='top'>ERA-Bench test cases: {esc(split)} split</h1>"
              f"<div class='meta'>{len(tasks)} tasks · agent commit {esc(manifest['agent_commit'])} · bench hash {esc(manifest['sha256_16'])}</div>"
              "<p class='intro'>Cases are grouped by the core area they are scored in, and a task appears in every area it is scored in. "
              "Click a case to unfold it. Rows marked <b>tested</b> are the gold that area checks.</p>"
              f"<div class='overview'>{''.join(overview)}</div>")
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>ERA-Bench {esc(split)}</title><style>{WEB_CSS}</style></head><body><div class='layout'>{''.join(nav)}"
            f"<main>{header}{''.join(sections)}</main></div><script>{WEB_JS}</script></body></html>")


def destination_pages(pdf: Path) -> dict:
    listing = subprocess.run(["pdfinfo", "-dests", str(pdf)], check=True, capture_output=True, text=True).stdout
    pages = {}
    for line in listing.splitlines()[1:]:
        match = re.match(r'\s*(\d+)\s+\[.*\]\s+"(.+)"$', line)
        if match:
            pages[match.group(2)] = int(match.group(1))
    return pages


def print_catalog(tasks: list[dict], manifest: dict, split: str, out: Path, chrome: str) -> None:
    pages = None
    for _ in range(3):
        print_pdf(render_catalog(tasks, manifest, split, pages), out, chrome)
        found = destination_pages(out)
        if found == pages:
            return
        pages = found


def print_pdf(document: str, out: Path, chrome: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "page.html"
        page.write_text(document)
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--generate-pdf-document-outline",
                        f"--print-to-pdf={out.resolve()}", page.as_uri()], check=True, capture_output=True)
    print(out)


def review_sample(tasks: list[dict], fraction: float = 0.2, minimum: int = 2) -> list[dict]:
    groups = defaultdict(list)
    for t in tasks:
        origin = t["review"]["origin"] or ""
        if t["split"] == "train" or t["mode"] == "extraction" or origin.startswith("agent-repo"):
            continue
        groups[(origin, t["mode"], t["category"], t["kind"])].append(t)
    chosen = []
    for (origin, *_), group in groups.items():
        group = sorted(group, key=lambda t: stable_fraction(t["id"]))
        chosen += group if origin.startswith("drafted") else group[:max(minimum, math.ceil(len(group) * fraction))]
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=CASES_DIR / "review" / "era-bench-review.pdf")
    parser.add_argument("--chrome", default="google-chrome")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--catalog", action="store_true")
    args = parser.parse_args()

    if args.catalog:
        manifest = json.loads((CASES_DIR / "manifest.json").read_text())
        for split in ("dev", "test"):
            tasks = [json.loads(l) for l in (CASES_DIR / "tasks" / f"{split}.jsonl").read_text().splitlines() if l.strip()]
            print_catalog(tasks, manifest, split, CASES_DIR / "pdf" / f"{split}.pdf", args.chrome)
            (CASES_DIR / "html").mkdir(exist_ok=True)
            (CASES_DIR / "html" / f"{split}.html").write_text(render_foldable(tasks, manifest, split))
        return

    paths = [CASES_DIR / "tasks" / "dev.jsonl", CASES_DIR / "tasks" / "test.jsonl", TRAIN_FILE]
    tasks = [json.loads(line) for path in paths for line in path.read_text().splitlines() if line.strip()]
    manifest = json.loads((CASES_DIR / "manifest.json").read_text())
    if args.sample:
        tasks = review_sample(tasks)
        (CASES_DIR / "review" / "sample.txt").write_text("".join(t["id"] + "\n" for t in tasks))
        if args.out.name == "era-bench-review.pdf":
            args.out = args.out.with_name("era-bench-review-sample.pdf")
    document = render_html(tasks, manifest, (BENCH_DIR.parent.parent / "docs" / "bench-coverage.md").read_text())

    print_pdf(document, args.out, args.chrome)


if __name__ == "__main__":
    main()
