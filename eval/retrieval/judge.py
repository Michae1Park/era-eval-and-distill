import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import AGENT, CONDITIONS, DEPLOYED_K, RESULTS, TASKS, ci95  # noqa: E402

MODEL = "cyankiwi/Qwen3.6-27B-AWQ-INT4"
KS = (1, 3, 5, 8)
PROMPT = """You judge search results for a financial question answering system.

Question: {question}

Facts needed to answer it (each from {company_list} filings; the quoted line is one place the fact appears):
{facts}

Search result, exactly as the agent receives it:
<<<
{view}
>>>

For each fact, does this search result state it, so that someone reading only this result could get the fact right? Count it only when the result gives the same value for the same metric, company and period (a different line of the same filing that states it, such as a headline or highlights bullet, counts; rounding as the company itself writes it counts). It does not count when the same number appears for a different metric, segment, period or company, or when the result only describes the fact without its value.

Reply with JSON only: {{"supported": [fact numbers], "reason": "one sentence"}}"""
SUFFICIENCY = """You judge search results for a financial question answering system.

Question: {question}

These are all the search results the system returns for it, exactly as the answering model receives them:
<<<
{views}
>>>

Using only these results, could a careful analyst answer the question correctly and completely? Answer 1 only when every value the question needs is stated with an unambiguous metric, company, period and unit (a table row counts only when its column headers or nearby text pin down the period and unit). Answer 0 when anything needed is missing, ambiguous, for the wrong period or company, or only inferable by guessing. Judge whether the evidence is there, not whether the question's premise is right: if the question needs a fact to be shown absent or different, the results must show the facts that settle it.

Reply with JSON only: {{"sufficient": 0 or 1, "missing": "what is missing, or empty", "reason": "one sentence"}}"""
VIEW_COLUMNS = "id, ticker, form, fiscal_year, fiscal_period, filed, item, kind, units, text"


def facts_of(task: dict, index) -> list[dict]:
    from retrieval import period_of

    facts = []
    for g in task["evidence"]["gold"]:
        period, ticker = period_of(g), g.get("company")
        if not (g.get("evidence") and period and ticker):
            continue
        form = g.get("form") or ("10-K" if period.startswith("FY") else "ER")
        parents = {pid for _, pid in index.match(ticker, form, period, g["evidence"])}
        if form == "ER" and not period.startswith("FY"):
            parents |= {pid for _, pid in index.match(ticker, "10-Q", period, g["evidence"])}
        if parents:
            facts.append({"company": ticker, "period": period, "quote": g["evidence"], "parents": sorted(parents)})
    return facts


def view(db, chunk_id: str) -> str:
    cid, ticker, form, fy, fp, filed, item, kind, units, text = db.execute(
        f"select {VIEW_COLUMNS} from chunks where id=?", (chunk_id,)).fetchone()
    return json.dumps({"chunk_id": cid, "company": ticker, "form": form,
                       "period": f"FY{fy}" if fp == "FY" else f"{fy}{fp}", "filed": filed, "item": item,
                       "kind": kind, "units": units, "text": text}, ensure_ascii=False)


def complete(client, prompt: str) -> dict:
    reply = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=300,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}}).choices[0].message.content
    match = re.search(r"\{.*\}", reply, re.S)
    try:
        return json.loads(match[0]) if match else {}
    except json.JSONDecodeError:
        return {}


def ask(client, task: dict, facts: list[dict], chunk_view: str) -> dict:
    listing = "\n".join(f"{i}. {f['company']} {f['period']}: \"{f['quote']}\"" for i, f in enumerate(facts, 1))
    prompt = PROMPT.format(question=task["question"], facts=listing, view=chunk_view,
                           company_list=", ".join(sorted({f["company"] for f in facts})))
    verdict = complete(client, prompt)
    supported = sorted({int(n) - 1 for n in verdict.get("supported", []) if str(n).isdigit() and 1 <= int(n) <= len(facts)})
    return {"supported": supported, "reason": verdict.get("reason", ""), "parsed": bool(verdict)}


def judge(args) -> None:
    import sqlite3

    import yaml
    from data import AgentData
    from openai import OpenAI
    from retrieval import ChunkIndex

    out = RESULTS / args.label
    rows = [json.loads(line) for line in (out / "results.jsonl").open()]
    rows = [r for r in rows if not r.get("unscorable")][: args.limit]
    tasks = {}
    for split in ("dev", "test"):
        for line in (TASKS / f"{split}.jsonl").open():
            t = json.loads(line)
            tasks[t["id"]] = t
    index = ChunkIndex(AgentData(AGENT))
    db = sqlite3.connect(AGENT / yaml.safe_load((AGENT / "config.yaml").read_text())["db"])
    client = OpenAI(base_url=args.base_url, api_key="none")
    done = {}
    path = out / "judgments.jsonl"
    if path.exists():
        for line in path.open():
            j = json.loads(line)
            done[(j["task_id"], j["chunk_id"])] = j
    work = []
    for r in rows:
        task = tasks[r["task_id"]]
        facts = facts_of(task, index)
        pool = dict.fromkeys(cid for c in CONDITIONS for cid in r[c]["deployed"])
        work += [(task, facts, cid) for cid in pool if (task["id"], cid) not in done]
    print(f"{len(rows)} questions, {len(work)} chunks to judge, {len(done)} cached", flush=True)

    views = {cid: view(db, cid) for r in rows for c in CONDITIONS for cid in r[c]["deployed"]}

    def one(item):
        task, facts, cid = item
        return {"task_id": task["id"], "chunk_id": cid, **ask(client, task, facts, views[cid])}

    with path.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        for n, j in enumerate(pool.map(one, work), 1):
            f.write(json.dumps(j) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"{n}/{len(work)}", flush=True)

    path = out / "sufficiency.jsonl"
    done = {(j["task_id"], j["condition"]) for j in map(json.loads, path.open())} if path.exists() else set()
    work = [(tasks[r["task_id"]], c, r[c]["deployed"]) for r in rows for c in CONDITIONS
            if (r["task_id"], c) not in done]
    print(f"{len(work)} contexts to judge for sufficiency", flush=True)

    def whole(item):
        task, condition, ranked = item
        verdict = complete(client, SUFFICIENCY.format(question=task["question"],
                                                      views="\n\n".join(views[c] for c in ranked)))
        return {"task_id": task["id"], "condition": condition, "sufficient": verdict.get("sufficient") in (1, "1"),
                "missing": verdict.get("missing", ""), "reason": verdict.get("reason", ""), "parsed": bool(verdict)}

    with path.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        for j in pool.map(whole, work):
            f.write(json.dumps(j) + "\n")
            f.flush()


def report(args) -> str:
    from data import AgentData
    from retrieval import ChunkIndex

    out = RESULTS / args.label
    rows = [r for r in map(json.loads, (out / "results.jsonl").open()) if not r.get("unscorable")]
    judgments = {(j["task_id"], j["chunk_id"]): j for j in map(json.loads, (out / "judgments.jsonl").open())}
    sufficiency = {(j["task_id"], j["condition"]): j for j in map(json.loads, (out / "sufficiency.jsonl").open())}
    tasks = {}
    for split in ("dev", "test"):
        for line in (TASKS / f"{split}.jsonl").open():
            t = json.loads(line)
            tasks[t["id"]] = t
    index = ChunkIndex(AgentData(AGENT))
    rows = [r for r in rows if all((r["task_id"], c) in judgments for k in CONDITIONS for c in r[k]["deployed"])]
    rows = [r for r in rows if all((r["task_id"], c) in sufficiency for c in CONDITIONS)]
    lines = ["# Retrieval on the final top-8 context, judged", "",
             f"{len(rows)} questions. Everything is measured on the 8 results the agent's search_filings returns, judged "
             "as the agent sees them (full text with company, form, period, filing date, item and units). Context "
             "sufficiency: the teacher model judges whether the 8 results together let an analyst answer correctly and "
             "completely. Answer-bearing relevance: each result is judged against each fact the question needs; it is "
             "relevant when it states that fact's value for the same metric, company and period, wherever in the filing. "
             "Results holding the gold quote always count. Strict scoring (the gold quote only) is the lower bound. "
             f"Verdicts that failed to parse (counted as not relevant): {sum(not j['parsed'] for j in judgments.values())} "
             f"of {len(judgments)} chunk verdicts, {sum(not j['parsed'] for j in sufficiency.values())} of "
             f"{len(sufficiency)} sufficiency verdicts.", ""]
    added = []
    for condition in CONDITIONS:
        stats = {"strict": [], "judged": []}
        for r in rows:
            task = tasks[r["task_id"]]
            facts = facts_of(task, index)
            ranked = r[condition]["deployed"]
            for mode in stats:
                ranks = []
                for i, fact in enumerate(facts):
                    hit = None
                    for rank, cid in enumerate(ranked, 1):
                        gold = cid in fact["parents"]
                        judged = i in judgments[(r["task_id"], cid)]["supported"]
                        if gold or (mode == "judged" and judged):
                            hit = rank
                            if mode == "judged" and judged and not gold and condition == "filtered":
                                added.append((task, fact, cid, judgments[(r["task_id"], cid)]["reason"]))
                            break
                    ranks.append(hit)
                stats[mode].append(ranks)
        sufficient = [float(sufficiency[(r["task_id"], condition)]["sufficient"]) for r in rows]
        slo, shi = ci95(sufficient)
        title = "Question only (diagnostic)" if condition == "question" else "With the filters the agent passes (production)"
        lines += [f"## {title}", "",
                  f"**Context sufficiency@8: {mean(sufficient):.3f}** ({slo:.3f}–{shi:.3f})", "",
                  "| Relevance | Hit@8 | **Recall@8** | nDCG@8 | All@8 | MRR@8 (diagnostic) | Recall@1 | Recall@3 | Recall@5 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for mode, per in stats.items():
            rec = lambda k: [mean(x is not None and x <= k for x in rs) for rs in per]
            hit = lambda k: mean(any(x is not None and x <= k for x in rs) for rs in per)
            every = mean(all(x is not None and x <= DEPLOYED_K for x in rs) for rs in per)
            mrr = [1 / m if (m := min((x for x in rs if x), default=0)) else 0.0 for rs in per]
            lo, hi = ci95(rec(DEPLOYED_K))
            name = "answer-bearing (judged)" if mode == "judged" else "strict (gold quote only)"
            lines.append(f"| {name} | {hit(8):.3f} | **{mean(rec(DEPLOYED_K)):.3f}** ({lo:.3f}–{hi:.3f}) | "
                         f"{mean(ndcg(rs, 8) for rs in per):.3f} | {every:.3f} | {mean(mrr):.3f} | "
                         + " | ".join(f"{mean(rec(k)):.3f}" for k in KS[:-1]) + " |")
        lines.append("")
    lines += ["Engineering diagnostics (each stage alone, strict scoring): see report.md.", ""]
    rng = random.Random(0)
    audit = rng.sample(added, min(args.audit, len(added)))
    contexts = rng.sample([r for r in rows], min(args.audit, len(rows)))
    (out / "judge-audit.md").write_text(
        "# Audit sample: mark each verdict agree / disagree\n\n## Chunks counted relevant beyond the gold quote\n\n"
        + "\n\n".join(f"### {t['id']} — {cid}\nQ: {t['question']}\nFact: {f['company']} {f['period']} \"{f['quote']}\"\n"
                       f"Judge: relevant — {reason}\nAgree: [ ]" for t, f, cid, reason in audit)
        + "\n\n## Context sufficiency (production condition)\n\n"
        + "\n\n".join(f"### {r['task_id']}\nQ: {tasks[r['task_id']]['question']}\nTop 8: {', '.join(r['filtered']['deployed'])}\n"
                       f"Judge: {'sufficient' if (s := sufficiency[(r['task_id'], 'filtered')])['sufficient'] else 'insufficient'}"
                       f" — {s['reason']} {('Missing: ' + s['missing']) if s['missing'] else ''}\nAgree: [ ]"
                       for r in contexts))
    return "\n".join(lines)


def ndcg(ranks: list[int | None], k: int) -> float:
    import math

    dcg = sum(1 / math.log2(r + 1) for r in ranks if r is not None and r <= k)
    return dcg / sum(1 / math.log2(i + 1) for i in range(1, min(len(ranks), k) + 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="erabench-ask")
    ap.add_argument("--base-url", default="http://localhost:8001/v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--audit", type=int, default=40)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if not args.report_only:
        judge(args)
    text = report(args)
    (RESULTS / args.label / "report-judged.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
