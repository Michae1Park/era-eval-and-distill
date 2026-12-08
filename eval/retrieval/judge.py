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
MAX_CHARS = 6000
KS = (1, 3, 5, 8)
PROMPT = """You judge search results for a financial question answering system.

Question: {question}

Facts needed to answer it (each from {company_list} filings; the quoted line is one place the fact appears):
{facts}

Search result ({chunk_id}):
<<<
{text}
>>>

For each fact, does this search result state it, so that someone reading only this result could get the fact right? Count it only when the result gives the same value for the same metric, company and period (a different line of the same filing that states it, such as a headline or highlights bullet, counts; rounding as the company itself writes it counts). It does not count when the same number appears for a different metric, segment, period or company, or when the result only describes the fact without its value.

Reply with JSON only: {{"supported": [fact numbers], "reason": "one sentence"}}"""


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


def ask(client, task: dict, facts: list[dict], chunk_id: str, text: str) -> dict:
    listing = "\n".join(f"{i}. {f['company']} {f['period']}: \"{f['quote']}\"" for i, f in enumerate(facts, 1))
    prompt = PROMPT.format(question=task["question"], facts=listing, chunk_id=chunk_id, text=text[:MAX_CHARS],
                           company_list=", ".join(sorted({f["company"] for f in facts})))
    reply = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=300,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}}).choices[0].message.content
    match = re.search(r"\{.*\}", reply, re.S)
    try:
        verdict = json.loads(match[0]) if match else {}
    except json.JSONDecodeError:
        verdict = {}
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

    texts = {cid: db.execute("select text from chunks where id=?", (cid,)).fetchone()[0] for _, _, cid in work}

    def one(item):
        task, facts, cid = item
        return {"task_id": task["id"], "chunk_id": cid, **ask(client, task, facts, cid, texts[cid])}

    with path.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        for n, j in enumerate(pool.map(one, work), 1):
            f.write(json.dumps(j) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"{n}/{len(work)}", flush=True)


def report(args) -> str:
    from data import AgentData
    from retrieval import ChunkIndex

    out = RESULTS / args.label
    rows = [r for r in map(json.loads, (out / "results.jsonl").open()) if not r.get("unscorable")]
    judgments = {(j["task_id"], j["chunk_id"]): j for j in map(json.loads, (out / "judgments.jsonl").open())}
    tasks = {}
    for split in ("dev", "test"):
        for line in (TASKS / f"{split}.jsonl").open():
            t = json.loads(line)
            tasks[t["id"]] = t
    index = ChunkIndex(AgentData(AGENT))
    rows = [r for r in rows if all((r["task_id"], c) in judgments for k in CONDITIONS for c in r[k]["deployed"])]
    lines = ["# Retrieval with judged relevance", "",
             f"{len(rows)} questions. Every chunk returned in either condition was judged by the teacher model against the "
             "question's needed facts: relevant when it states the fact's value for the same metric, company and period "
             "(not only the gold line). Chunks holding the gold quote always count. Strict gold scoring is shown as the lower "
             f"bound. {sum(not j['parsed'] for j in judgments.values())} of {len(judgments)} verdicts failed to parse "
             "(counted as not relevant).", ""]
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
        lines += [f"## {'Question only' if condition == 'question' else 'With the filters the agent passes'}", "",
                  "| Relevance | " + " | ".join(f"Recall@{k}" for k in KS) + " | Hit@5 | Hit@8 | MRR@8 | nDCG@5 | nDCG@8 |",
                  "|---|" + "---|" * (len(KS) + 5)]
        for mode, per in stats.items():
            rec = lambda k: [mean(x is not None and x <= k for x in rs) for rs in per]
            hit = lambda k: mean(any(x is not None and x <= k for x in rs) for rs in per)
            mrr = [1 / m if (m := min((x for x in rs if x), default=0)) else 0.0 for rs in per]
            lo, hi = ci95(rec(DEPLOYED_K))
            lines.append(f"| {mode} | " + " | ".join(f"{mean(rec(k)):.3f}" for k in KS[:-1])
                         + f" | **{mean(rec(DEPLOYED_K)):.3f}** ({lo:.3f}–{hi:.3f}) | {hit(5):.3f} | {hit(8):.3f} | "
                         f"{mean(mrr):.3f} | {mean(ndcg(rs, 5) for rs in per):.3f} | {mean(ndcg(rs, 8) for rs in per):.3f} |")
        lines.append("")
    audit = random.Random(0).sample(added, min(args.audit, len(added)))
    (out / "judge-audit.md").write_text("\n\n".join(
        f"### {t['id']}\nQ: {t['question']}\nFact: {f['company']} {f['period']} \"{f['quote']}\"\nChunk {cid}: judge says {reason}"
        for t, f, cid, reason in audit))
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
