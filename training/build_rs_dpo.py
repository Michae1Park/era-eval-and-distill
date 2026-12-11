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


def pick_branches(branches: dict, min_runs: int, min_total: int, good: float, bad: float):
    rated = sorted(((sum(p for p, _, _ in runs) / len(runs), runs) for runs in branches.values()
                    if len(runs) >= min_runs), key=lambda x: x[0])
    if len(rated) < 2:
        return "fewer than 2 branches with enough runs"
    (low, worse), (high, better) = rated[0], rated[-1]
    if len(better) + len(worse) < min_total:
        return "too few runs on the two branches"
    if high < good or low > bad:
        return "branches too close in pass rate"
    return better, worse, high, low


def pick_efficient(branches: dict, min_total: int, good: float, min_gap: float, min_ratio: float):
    rated = []
    for runs in branches.values():
        rate = sum(o["pass"] for o, _, _ in runs) / len(runs)
        calls = sum(o["calls"] for o, _, _ in runs) / len(runs)
        budget = sum(o["budget"] for o, _, _ in runs) / len(runs)
        rated.append((rate, calls, budget, runs))
    passing = [r for r in rated if r[0] >= good]
    if not passing:
        return "no branch passes often enough"
    rate, calls, _, better = min(passing, key=lambda r: (r[1], -r[0]))
    slower = [r for r in rated if r[3] is not better and r[0] <= rate
              and (r[1] >= max(calls + min_gap, calls * min_ratio) or r[2] >= 0.5)]
    if not slower:
        return "no slower branch"
    worse_rate, worse_calls, worse_budget, worse = max(slower, key=lambda r: (r[1], r[2]))
    if len(better) + len(worse) < min_total:
        return "too few runs on the two branches"
    return better, worse, rate, worse_rate, calls, worse_calls, worse_budget


def is_answer(rendered: str) -> bool:
    return "<function=answer>" in rendered


def render_completion(tokenizer, context: list[dict], tools, prompt: str, message: dict) -> str | None:
    full = tokenizer.apply_chat_template(context + [message], tools=tools, tokenize=False, enable_thinking=False)
    if not full.startswith(prompt):
        return None
    return full[len(prompt):full.index("<|im_end|>", len(prompt)) + len("<|im_end|>")]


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
    ap.add_argument("--objective", choices=["pass", "efficiency"], default="pass",
                    help="pass: passing vs failing branch; efficiency: a passing branch vs one that is not more correct but uses many more calls or hits the budget")
    ap.add_argument("--min-gap", type=float, default=3, help="efficiency: extra mean calls on the rejected branch")
    ap.add_argument("--min-ratio", type=float, default=1.5, help="efficiency: rejected/chosen mean calls")
    ap.add_argument("--calls-only", action="store_true", help="drop pairs whose chosen step is the final answer")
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
            outcome = bool(s["pass"]) if args.objective == "pass" else {
                "pass": bool(s["pass"]), "calls": s["tool_calls"] or 0, "budget": s["stop"] == "budget"}
            by_task[run[0]] += [(c, outcome) for c in by_run.get(run, [])]

    rng = random.Random(args.seed)
    pairs, funnel = [], Counter()
    for task in sorted(by_task):
        found = []
        for branches in branch_points(by_task[task]).values():
            funnel["branch points"] += 1
            if args.objective == "pass":
                picked = pick_branches(branches, args.min_runs, args.min_total, args.good, args.bad)
            else:
                picked = pick_efficient(branches, args.min_total, args.good, args.min_gap, args.min_ratio)
            if isinstance(picked, str):
                funnel[picked] += 1
                continue
            found.append(picked)
        rng.shuffle(found)
        for better, worse, high, low, *cost in found[:args.per_task]:
            _, convo, i = better[0]
            rejected = worse[0][1]["messages"][i]
            context = ([{"role": "system", "content": convo["system"]}] if convo["system"] else []) + convo["messages"][:i]
            tools = convo["tools"] or None
            prompt = tokenizer.apply_chat_template(context, tools=tools, tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
            if len(tokenizer(prompt).input_ids) > args.max_prompt:
                funnel["prompt too long"] += 1
                continue
            chosen = render_completion(tokenizer, context, tools, prompt, convo["messages"][i])
            rejected_text = render_completion(tokenizer, context, tools, prompt, rejected)
            if chosen is None or rejected_text is None:
                funnel["prompt is not a prefix of the rendered step"] += 1
                continue
            if args.calls_only and is_answer(chosen):
                funnel["chosen step is the answer"] += 1
                continue
            if chosen == rejected_text:
                funnel["chosen and rejected render the same"] += 1
                continue
            pairs.append({"prompt": prompt, "chosen": chosen,
                          "rejected": rejected_text, "task_id": task, "mode": modes[task],
                          "reason": "branch_value" if args.objective == "pass" else "efficiency",
                          "chosen_pass_rate": round(high, 3),
                          "rejected_pass_rate": round(low, 3), "chosen_runs": len(better), "rejected_runs": len(worse),
                          "step": sum(m["role"] == "assistant" for m in convo["messages"][:i]),
                          **(dict(zip(("chosen_calls", "rejected_calls", "rejected_budget"), (round(x, 2) for x in cost)))
                             if cost else {})})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs from {len({p['task_id'] for p in pairs})} tasks -> {args.out}")
    print("funnel:", dict(funnel))
    print("pairs by mode:", dict(Counter(p["mode"] for p in pairs)))
    print("branch step:", dict(sorted(Counter(p["step"] for p in pairs).items())))
    if args.objective == "efficiency" and pairs:
        print("mean calls chosen -> rejected: %.1f -> %.1f; rejected branch budget-stop rate %.2f" % (
            sum(p["chosen_calls"] for p in pairs) / len(pairs), sum(p["rejected_calls"] for p in pairs) / len(pairs),
            sum(p["rejected_budget"] for p in pairs) / len(pairs)))
        print("chosen is an answer:", sum(is_answer(p["chosen"]) for p in pairs))

if __name__ == "__main__":
    main()
