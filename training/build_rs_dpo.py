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


def first_divergence(a: list[dict], b: list[dict]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i if x["role"] == y["role"] == "assistant" else None
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="results/<label>/dev of the student, scored, with ../telemetry.db")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--per-task", type=int, default=8)
    ap.add_argument("--max-prompt", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    scores = {(s["task_id"], s["sample"]): s for s in map(json.loads, (args.run / "scores.jsonl").open())}
    modes = {t["task_id"]: t["mode"] for t in map(json.loads, (args.run / "traces.jsonl").open())}
    by_run = runs_of_conversations(args.run)

    passed, failed = defaultdict(list), defaultdict(list)
    for run, s in scores.items():
        if s["pass"] is not None:
            (passed if s["pass"] else failed)[run[0]].append(run)

    rng = random.Random(args.seed)
    pairs, skipped = [], Counter()
    for task in sorted(set(passed) & set(failed)):
        found, seen = [], set()
        for bad in failed[task]:
            for good in passed[task]:
                for fc in by_run.get(bad, []):
                    for pc in by_run.get(good, []):
                        if fc["system"] != pc["system"] or fc["tools"] != pc["tools"]:
                            continue
                        i = first_divergence(pc["messages"], fc["messages"])
                        if i is None or i == 0 or pc["messages"][0] != fc["messages"][0]:
                            skipped["no shared prefix"] += 1
                            continue
                        key = json.dumps([fc["messages"][:i + 1], pc["messages"][i]], sort_keys=True)
                        if key in seen:
                            continue
                        seen.add(key)
                        found.append((bad, good, fc, pc, i))
        rng.shuffle(found)
        for bad, good, fc, pc, i in found[:args.per_task]:
            context = ([{"role": "system", "content": fc["system"]}] if fc["system"] else []) + fc["messages"][:i]
            tools = fc["tools"] or None
            prompt = tokenizer.apply_chat_template(context, tools=tools, tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
            if len(tokenizer(prompt).input_ids) > args.max_prompt:
                skipped["prompt too long"] += 1
                continue
            full = lambda m: tokenizer.apply_chat_template(context + [m], tools=tools, tokenize=False,
                                                           enable_thinking=False)
            completion = lambda text: text[len(prompt):text.index("<|im_end|>", len(prompt)) + len("<|im_end|>")]
            pairs.append({"prompt": prompt, "chosen": completion(full(pc["messages"][i])),
                          "rejected": completion(full(fc["messages"][i])), "task_id": task, "sample": bad[1],
                          "chosen_sample": good[1], "mode": modes[task], "reason": "rejection_sampling",
                          "step": sum(m["role"] == "assistant" for m in fc["messages"][:i])})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(set(passed) & set(failed))} tasks with passing and failing runs -> {len(pairs)} pairs "
          f"from {len({p['task_id'] for p in pairs})} tasks -> {args.out}")
    print("pairs by mode:", dict(Counter(p["mode"] for p in pairs)))
    print("divergence step:", dict(sorted(Counter(p["step"] for p in pairs).items())))
    print("skipped:", dict(skipped))


if __name__ == "__main__":
    main()
