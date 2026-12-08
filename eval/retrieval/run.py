import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
AGENT = (ROOT / ".." / "equity-research-agent").resolve()
TASKS = ROOT / "eval" / "bench" / "testcases" / "tasks"
RESULTS = ROOT / "results" / "retrieval"
KS = (1, 3, 5, 8, 10, 20)
DEPLOYED_K = 8
STAGES = ("keyword", "dense", "fused", "reranked")
CONDITIONS = ("question", "filtered")
RRF_K = 60

sys.path[:0] = [str(AGENT / "src"), str(ROOT / "eval" / "bench" / "src")]


def gold_sources(task: dict, index) -> list[set[str]]:
    from retrieval import period_of

    sources = []
    for g in task["evidence"]["gold"]:
        period, ticker = period_of(g), g.get("company")
        if not (g.get("evidence") and period and ticker):
            continue
        form = g.get("form") or ("10-K" if period.startswith("FY") else "ER")
        parents = {pid for _, pid in index.match(ticker, form, period, g["evidence"])}
        if form == "ER" and not period.startswith("FY"):
            parents |= {pid for _, pid in index.match(ticker, "10-Q", period, g["evidence"])}
        if parents:
            sources.append(parents)
    return sources


def round_robin(lists: list[list[str]]) -> list[str]:
    merged = {}
    for rank in range(max((len(x) for x in lists), default=0)):
        for ranking in lists:
            if rank < len(ranking):
                merged.setdefault(ranking[rank], None)
    return list(merged)


def rrf(keyword: list[str], dense: list[str]) -> list[str]:
    scores = defaultdict(float)
    for ranking in (keyword, dense):
        for rank, cid in enumerate(ranking, 1):
            scores[cid] += 1 / (RRF_K + rank)
    return sorted(scores, key=scores.get, reverse=True)


def stage_lists(result) -> dict[str, list[str]]:
    searches = sorted(result.searches, key=lambda s: s.reranked[0][1] if s.reranked else float("-inf"), reverse=True)
    return {"keyword": round_robin([s.keyword for s in searches]),
            "dense": round_robin([s.dense for s in searches]),
            "fused": round_robin([rrf(s.keyword, s.dense) for s in searches]),
            "reranked": round_robin([[cid for cid, _ in s.reranked] for s in searches])}


def first_ranks(ranking: list[str], sources: list[set[str]]) -> list[int | None]:
    return [next((r for r, cid in enumerate(ranking, 1) if cid in src), None) for src in sources]


def metrics(ranks: list[int | None]) -> dict:
    found = lambda k: [r is not None and r <= k for r in ranks]
    first = min((r for r in ranks if r is not None), default=None)
    dcg = sum(1 / math.log2(r + 1) for r in ranks if r is not None and r <= DEPLOYED_K)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(ranks), DEPLOYED_K) + 1))
    return ({f"recall@{k}": mean(found(k)) for k in KS} | {f"hit@{k}": float(any(found(k))) for k in KS}
            | {f"all@{k}": float(all(found(k))) for k in KS}
            | {"mrr@8": 1 / first if first and first <= DEPLOYED_K else 0.0, "ndcg@8": dcg / idcg})


def run(args) -> list[dict]:
    from data import AgentData
    from retrieval import ChunkIndex

    import yaml
    from era_agent.asof import AsOf
    from era_agent.retrieval.search import SubQuestionRetriever
    from era_agent.store import Store

    config = yaml.safe_load((AGENT / "config.yaml").read_text())
    db = AGENT / config["db"]
    retrieval = config["retrieval"]
    index = ChunkIndex(AgentData(AGENT))
    tasks = [json.loads(line) for split in args.splits for line in (TASKS / f"{split}.jsonl").open()]
    tasks = [t for t in tasks if t["mode"] == "ask" and t["evidence"]["chunk_ids"]][: args.limit]
    retrievers = {}
    rows = []
    for i, task in enumerate(tasks, 1):
        sources = gold_sources(task, index)
        if not sources:
            rows.append({"task_id": task["id"], "split": task["split"], "unscorable": True})
            continue
        if task["as_of"] not in retrievers:
            store = Store(db, AsOf.of(task["as_of"]))
            retrievers[task["as_of"]] = SubQuestionRetriever.from_settings(store, retrieval)
        retriever = retrievers[task["as_of"]]
        tickers = sorted({g["company"] for g in task["evidence"]["gold"] if g.get("company")})
        periods = sorted({g["period"] for g in task["evidence"]["gold"] if g.get("period")})
        row = {"task_id": task["id"], "split": task["split"], "category": task["category"],
               "sources": len(sources), "question": task["question"]}
        for condition in CONDITIONS:
            started = time.perf_counter()
            result = (retriever.search(task["question"], DEPLOYED_K) if condition == "question"
                      else retriever.search(task["question"], DEPLOYED_K, tickers, None, periods))
            seconds = time.perf_counter() - started
            deployed = [c.id for c in result.chunks]
            lists = stage_lists(result)
            row[condition] = {"seconds": round(seconds, 2), "deployed": deployed,
                              "deployed_metrics": metrics(first_ranks(deployed, sources)),
                              "stages": {s: metrics(first_ranks(lists[s], sources)) for s in STAGES},
                              "gold_ranks": first_ranks(lists["reranked"], sources)}
        rows.append(row)
        print(f"{i}/{len(tasks)} {task['id']}: recall@8 "
              f"{row['question']['deployed_metrics']['recall@8']:.2f} / {row['filtered']['deployed_metrics']['recall@8']:.2f}",
              flush=True)
    return rows


def ci95(values: list[float], draws: int = 2000) -> tuple[float, float]:
    rng = random.Random(0)
    stats = sorted(mean(rng.choice(values) for _ in values) for _ in range(draws))
    return stats[int(0.025 * draws)], stats[int(0.975 * draws)]


def report(rows: list[dict]) -> str:
    scored = [r for r in rows if not r.get("unscorable")]
    lines = ["# Retrieval on ERA-Bench (current corpus)", "",
             f"{len(scored)} Ask questions with gold evidence quotes ({sum(r['split'] == 'dev' for r in scored)} dev, "
             f"{sum(r['split'] == 'test' for r in scored)} test); {len(rows) - len(scored)} unscorable (no chunk holds the quote). "
             f"{sum(r['sources'] for r in scored)} gold sources. A source counts as found when a returned chunk holds its quote "
             "(the earnings release, or the same line in that quarter's 10-Q). Recall@k is the share of a question's sources "
             "found in the top k, averaged over questions; Hit@k: at least one; All@k: every source. Deployed k = 8.", ""]
    for condition, label in (("question", "Question only (the retriever infers companies and years)"),
                             ("filtered", "With the company and period filters the agent passes to search_filings")):
        get = lambda r, m, stage=None: (r[condition]["stages"][stage] if stage else r[condition]["deployed_metrics"])[m]
        recall8 = [get(r, "recall@8") for r in scored]
        mrr = [get(r, "mrr@8") for r in scored]
        lo, hi = ci95(recall8)
        mlo, mhi = ci95(mrr)
        lines += [f"## {label}", "",
                  "| Recall@1 | Recall@3 | Recall@5 | **Recall@8** | Recall@20 | Hit@8 | All@8 | MRR@8 | nDCG@8 | Median s |",
                  "|---|---|---|---|---|---|---|---|---|---|",
                  f"| {mean(get(r, 'recall@1') for r in scored):.3f} | {mean(get(r, 'recall@3') for r in scored):.3f} | "
                  f"{mean(get(r, 'recall@5') for r in scored):.3f} | **{mean(recall8):.3f}** ({lo:.3f}–{hi:.3f}) | "
                  f"{mean(get(r, 'recall@20', 'reranked') for r in scored):.3f} | {mean(get(r, 'hit@8') for r in scored):.3f} | "
                  f"{mean(get(r, 'all@8') for r in scored):.3f} | {mean(mrr):.3f} ({mlo:.3f}–{mhi:.3f}) | "
                  f"{mean(get(r, 'ndcg@8') for r in scored):.3f} | {median(r[condition]['seconds'] for r in scored):.1f} |", "",
                  "**By stage** (same candidates; keyword and dense are each retriever alone, fused is RRF before reranking):", "",
                  "| Stage | Recall@1 | Recall@5 | Recall@8 | Recall@20 | MRR@8 | nDCG@8 |", "|---|---|---|---|---|---|---|"]
        for stage in STAGES:
            lines.append(f"| {stage} | " + " | ".join(f"{mean(get(r, m, stage) for r in scored):.3f}"
                                                      for m in ("recall@1", "recall@5", "recall@8", "recall@20", "mrr@8", "ndcg@8")) + " |")
        groups = defaultdict(list)
        for r in scored:
            groups[f"category: {r['category']}"].append(r)
            groups["one source" if r["sources"] == 1 else "several sources"].append(r)
            groups[f"split: {r['split']}"].append(r)
        lines += ["", "| Slice | Questions | Recall@8 | Hit@8 | All@8 | MRR@8 |", "|---|---|---|---|---|---|"]
        for key in sorted(groups):
            g = groups[key]
            lines.append(f"| {key} | {len(g)} | " + " | ".join(f"{mean(get(r, m) for r in g):.3f}"
                                                              for m in ("recall@8", "hit@8", "all@8", "mrr@8")) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="erabench-ask")
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    out = RESULTS / args.label
    out.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        rows = [json.loads(line) for line in (out / "results.jsonl").open()]
    else:
        rows = run(args)
        with (out / "results.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    (out / "report.md").write_text(report(rows))
    print((out / "report.md").read_text())


if __name__ == "__main__":
    main()
