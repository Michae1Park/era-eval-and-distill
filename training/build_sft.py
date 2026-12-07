import argparse
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path


def tool_calls(calls) -> list[dict]:
    return [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in calls or []]


def chat_message(m: dict) -> dict:
    if m["role"] == "assistant":
        out = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("tool_calls"):
            out["tool_calls"] = tool_calls(m["tool_calls"])
        return out
    return {"role": m["role"], "content": m.get("content") or ""}


def signature(system: str | None, messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps([system, messages], sort_keys=True).encode()).hexdigest()


def conversations(db: Path) -> list[dict]:
    rows = sqlite3.connect(db).execute(
        "SELECT system, messages, tools, response, tool_calls FROM llm_calls "
        "WHERE error IS NULL ORDER BY ts").fetchall()
    calls, extended = [], set()
    for system, messages, tools, response, made in rows:
        history = [chat_message(m) for m in json.loads(messages)]
        reply = chat_message({"role": "assistant", "content": response, "tool_calls": json.loads(made or "[]")})
        calls.append({"system": system, "messages": history + [reply],
                      "tools": [{"type": "function", "function": t} for t in json.loads(tools or "[]")]})
        for i, m in enumerate(history):
            if m["role"] == "assistant":
                extended.add(signature(system, history[:i + 1]))
    return [c for c in calls if signature(c["system"], c["messages"]) not in extended]


def final_answer(convo: dict) -> str | None:
    last = convo["messages"][-1]
    for call in last.get("tool_calls", []):
        if call["function"]["name"] == "answer":
            return str(call["function"]["arguments"].get("answer"))
    try:
        parsed = json.loads(last["content"])
    except ValueError:
        return None
    if isinstance(parsed, dict):
        if "answer" in parsed:
            return str(parsed["answer"])
        if "sub_questions" in parsed:
            return "PLAN:" + json.dumps(sorted(str(s.get("question")) for s in parsed["sub_questions"] if isinstance(s, dict)))
    return None


def run_keys(trace: dict) -> list[str]:
    keys = []
    if trace.get("turns"):
        keys += [str((t.get("answer") or {}).get("answer")) for t in trace["turns"]]
    inv = trace.get("investigation")
    if inv:
        keys += [str((s.get("answer") or {}).get("answer")) for s in inv.get("sub_runs", [])]
        keys.append("PLAN:" + json.dumps(sorted(s["question"] for s in inv.get("sub_runs", []))))
    keys.append(str((trace.get("answer") or {}).get("answer")))
    return keys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="results/<label>/dev with traces.jsonl, scores.jsonl and ../telemetry.db")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    passed = {(s["task_id"], s["sample"]) for s in map(json.loads, (args.run / "scores.jsonl").open()) if s["pass"]}
    owner = defaultdict(set)
    modes = {}
    for trace in map(json.loads, (args.run / "traces.jsonl").open()):
        run = (trace["task_id"], trace["sample"])
        modes[trace["task_id"]] = trace["mode"]
        for key in run_keys(trace):
            owner[key].add(run)

    kept, dropped, used = [], Counter(), set()
    for convo in conversations(args.run.parent / "telemetry.db"):
        key = final_answer(convo) or ""
        runs = owner.get(key)
        if not runs:
            dropped["unmatched"] += 1
            continue
        free = sorted(r for r in runs if (r, key) not in used)
        if not free:
            dropped["duplicate"] += 1
            continue
        run = next((r for r in free if r in passed), None)
        used.add((run or free[0], key))
        if run is None:
            dropped["failed run"] += 1
            continue
        task, sample = run
        system = [{"role": "system", "content": convo["system"]}] if convo["system"] else []
        kept.append({"task_id": task, "sample": sample, "mode": modes[task],
                     "messages": system + convo["messages"], "tools": convo["tools"]})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(kept)} conversations from {len({(r['task_id'], r['sample']) for r in kept})} passing runs "
          f"of {len({r['task_id'] for r in kept})} tasks; dropped {dict(dropped)} -> {args.out}")
    print("by mode:", dict(Counter(r["mode"] for r in kept)))


if __name__ == "__main__":
    main()
