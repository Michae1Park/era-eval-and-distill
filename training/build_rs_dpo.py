import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from build_sft import conversations, final_answer, run_keys


def runs_of_conversations(run_dir: Path) -> dict[tuple, list[dict]]:
    owner = defaultdict(list)
    for trace in map(json.loads, (run_dir / "traces.jsonl").open()):
        for key in run_keys(trace):
            owner[key].append((trace["task_id"], trace["sample"]))
    by_run = defaultdict(list)
    for convo in conversations(run_dir.parent / "telemetry.db"):
        runs = owner.get(final_answer(convo) or "")
        if runs:
            by_run[runs.pop(0)].append(convo)
    return by_run


def action(m: dict) -> str:
    if m["role"] == "assistant" and m.get("tool_calls"):
        return json.dumps([[c["function"]["name"], c["function"]["arguments"]] for c in m["tool_calls"]], sort_keys=True)
    return json.dumps([m["role"], m.get("content")], sort_keys=True)


def branch_points(convos: list[tuple[dict, bool]]) -> dict[str, dict[str, list]]:
    points = defaultdict(lambda: defaultdict(list))
    for convo, passed in convos:
        head = [convo["system"], convo["tools"]]
        for i, m in enumerate(convo["messages"]):
            if m["role"] == "assistant" and i > 0:
                prefix = json.dumps(head + [action(x) for x in convo["messages"][:i]], sort_keys=True)
                points[prefix][action(m)].append((passed, convo, i))
    return {k: v for k, v in points.items() if len(v) > 1}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+", help="results/<label>/dev dirs of the student, scored, each with ../telemetry.db")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--per-task", type=int, default=8)
    ap.add_argument("--min-runs", type=int, default=1, help="runs needed on each branch")
    ap.add_argument("--min-total", type=int, default=3, help="runs needed on the two branches together")
    ap.add_argument("--good", type=float, default=0.75, help="lowest pass rate of the chosen branch")
    ap.add_argument("--bad", type=float, default=0.25, help="highest pass rate of the rejected branch")
    ap.add_argument("--max-prompt", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    scores, modes, by_run = {}, {}, {}
    for j, run_dir in enumerate(args.runs):
        scores |= {(s["task_id"], 1000 * j + s["sample"]): s for s in map(json.loads, (run_dir / "scores.jsonl").open())}
        modes |= {t["task_id"]: t["mode"] for t in map(json.loads, (run_dir / "traces.jsonl").open())}
        by_run |= {(task, 1000 * j + sample): c for (task, sample), c in runs_of_conversations(run_dir).items()}

    by_task = defaultdict(list)
    for run, s in scores.items():
        if s["pass"] is not None:
            by_task[run[0]] += [(c, bool(s["pass"])) for c in by_run.get(run, [])]

    rng = random.Random(args.seed)
    pairs, funnel = [], Counter()
    for task in sorted(by_task):
        found = []
        for branches in branch_points(by_task[task]).values():
            funnel["branch points"] += 1
            rated = sorted(((sum(p for p, _, _ in runs) / len(runs), runs) for runs in branches.values()
                            if len(runs) >= args.min_runs), key=lambda x: x[0])
            if len(rated) < 2:
                funnel["fewer than 2 branches with enough runs"] += 1
                continue
            (low, worse), (high, better) = rated[0], rated[-1]
            if len(better) + len(worse) < args.min_total:
                funnel["too few runs on the two branches"] += 1
                continue
            if high < args.good or low > args.bad:
                funnel["branches too close in pass rate"] += 1
                continue
            found.append((better, worse, high, low))
        rng.shuffle(found)
        for better, worse, high, low in found[:args.per_task]:
            _, convo, i = better[0]
            rejected = worse[0][1]["messages"][i]
            context = ([{"role": "system", "content": convo["system"]}] if convo["system"] else []) + convo["messages"][:i]
            tools = convo["tools"] or None
            prompt = tokenizer.apply_chat_template(context, tools=tools, tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
            if len(tokenizer(prompt).input_ids) > args.max_prompt:
                funnel["prompt too long"] += 1
                continue
            full = lambda m: tokenizer.apply_chat_template(context + [m], tools=tools, tokenize=False,
                                                           enable_thinking=False)
            completion = lambda text: text[len(prompt):text.index("<|im_end|>", len(prompt)) + len("<|im_end|>")]
            pairs.append({"prompt": prompt, "chosen": completion(full(convo["messages"][i])),
                          "rejected": completion(full(rejected)), "task_id": task, "mode": modes[task],
                          "reason": "branch_value", "chosen_pass_rate": round(high, 3),
                          "rejected_pass_rate": round(low, 3), "chosen_runs": len(better), "rejected_runs": len(worse),
                          "step": sum(m["role"] == "assistant" for m in convo["messages"][:i])})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs from {len({p['task_id'] for p in pairs})} tasks -> {args.out}")
    print("funnel:", dict(funnel))
    print("pairs by mode:", dict(Counter(p["mode"] for p in pairs)))
    print("branch step:", dict(sorted(Counter(p["step"] for p in pairs).items())))

if __name__ == "__main__":
    main()
