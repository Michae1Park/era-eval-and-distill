import argparse
import json
import os
import re
import sqlite3
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import yaml

from build_sft import chat_message, conversations, final_answer, run_keys, signature

ROOT = Path(__file__).resolve().parents[1]
SKIPPED_CODES = {"answer_review"}
SINGLE_MODES = {"ask", "research"}
TOOL_CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def decisions(db: Path) -> list[dict]:
    rows = sqlite3.connect(db).execute(
        "SELECT system, messages, tools, response, tool_calls FROM llm_calls WHERE error IS NULL ORDER BY ts").fetchall()
    steps, results = [], {}
    for system, messages, tools, response, made in rows:
        history = [chat_message(m) for m in json.loads(messages)]
        action = chat_message({"role": "assistant", "content": response, "tool_calls": json.loads(made or "[]")})
        steps.append({"system": system, "history": history, "action": action,
                      "tools": [{"type": "function", "function": t} for t in json.loads(tools or "[]")]})
        for i, m in enumerate(history):
            if m["role"] == "assistant":
                following = []
                for later in history[i + 1:]:
                    if later["role"] != "tool":
                        break
                    following.append(later["content"])
                results.setdefault(signature(system, history[:i + 1]), following)
    for step in steps:
        step["results"] = results.get(signature(step["system"], step["history"] + [step["action"]]))
    return steps


def error_code(content: str) -> str | None:
    try:
        parsed = json.loads(content)
    except ValueError:
        return None
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict) and not parsed.get("injected"):
        return parsed["error"].get("code")
    return None


def parse_calls(text: str, tools: list[dict]) -> list[dict] | None:
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    calls = []
    for name, body in TOOL_CALL.findall(text):
        name = name.strip()
        if name not in schemas:
            return None
        properties = schemas[name].get("properties", {})
        arguments = {}
        for key, raw in PARAMETER.findall(body):
            kinds = properties.get(key.strip(), {}).get("type", "string")
            kinds = kinds if isinstance(kinds, list) else [kinds]
            try:
                arguments[key.strip()] = raw if kinds == ["string"] else json.loads(raw)
            except ValueError:
                arguments[key.strip()] = raw
        missing = [k for k in schemas[name].get("required", []) if k not in arguments]
        if missing:
            return None
        calls.append({"name": name, "arguments": arguments})
    return calls


def as_message(text: str, calls: list[dict]) -> dict:
    content = text.split("<tool_call>")[0].strip()
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [{"type": "function", "function": c} for c in calls]
    return message


def call_key(call: dict) -> str:
    return json.dumps([call["name"], call["arguments"]], sort_keys=True)


class Tools:
    def __init__(self, config: dict):
        sys.path.insert(0, str(ROOT / "eval" / "harness"))
        from agents.era import EraAgent

        agent = EraAgent()
        agent.configure(config)
        os.environ.setdefault("ERA_COMPANIES", str(agent.repo / config["companies"]))
        os.chdir(agent.repo)
        from agents.era import load_agent_code

        load_agent_code(agent.repo)
        from era_agent.agent.factory import agent_factory
        from era_agent.agent.tools import TOOL_SETS

        retrieval = yaml.safe_load((agent.repo / config["retrieval"]).read_text())["retrieval"]
        retrieval["device"] = config.get("device", retrieval["device"])
        self.factory = agent_factory(agent.repo / config["db"], retrieval, config["generation"], config["agent"])
        self.tool_sets = TOOL_SETS
        self.boxes = {}

    def run(self, as_of: str, names: set[str], call: dict) -> dict:
        tool_set = next((s for s in ("ask", "research") if names <= set(self.tool_sets[s]) | {"answer"}), "research")
        key = (as_of, tool_set)
        if key not in self.boxes:
            self.boxes[key] = self.factory(as_of, tool_set).toolbox
        return self.boxes[key].call(call["name"], call["arguments"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="results/<label>/dev of the student, with ../telemetry.db")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--teacher", default="http://localhost:8001/v1")
    ap.add_argument("--teacher-model", default="cyankiwi/Qwen3.6-27B-AWQ-INT4")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--max-prompt", type=int, default=12000)
    args = ap.parse_args()
    args.run, args.out = args.run.resolve(), args.out.resolve()

    from transformers import AutoTokenizer

    config = yaml.safe_load((ROOT / "eval" / "harness" / "config.yaml").read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    tasks = {t["id"]: t for t in map(json.loads, (ROOT / "eval/bench/testcases/tasks/dev.jsonl").open())}
    scores = {(s["task_id"], s["sample"]): s for s in map(json.loads, (args.run / "scores.jsonl").open())}
    traces = list(map(json.loads, (args.run / "traces.jsonl").open()))
    db = args.run.parent / "telemetry.db"

    owner = {}
    for trace in traces:
        for key in run_keys(trace):
            owner.setdefault(key, []).append((trace["task_id"], trace["sample"]))
    run_of = {}
    for convo in conversations(db):
        runs = owner.get(final_answer(convo) or "")
        if not runs:
            continue
        run = runs.pop(0)
        for i, m in enumerate(convo["messages"]):
            if m["role"] == "assistant":
                run_of[signature(convo["system"], convo["messages"][:i + 1])] = run

    sys.path.insert(0, str(ROOT / "eval" / "scoring"))
    os.environ.setdefault("ERA_COMPANIES", str((ROOT / config["agent_repo"]).resolve() / config["companies"]))
    import rules

    def answer_checks(arguments: dict, task: dict) -> list[bool | None]:
        numbers = rules.numbers(task["answer"].get("values") or [], arguments,
                                task["category"] in rules.UNIT_STRICT_CATEGORIES)
        return [numbers, rules.abstention(task, arguments, [numbers])]

    candidates, skipped = [], Counter()
    for step in decisions(db):
        run = run_of.get(signature(step["system"], step["history"] + [step["action"]]))
        if run is None:
            skipped["no run"] += 1
            continue
        task = tasks[run[0]]
        made = step["action"].get("tool_calls") or []
        answering = any(c["function"]["name"] == "answer" for c in made)
        codes = [c for c in map(error_code, step["results"] or []) if c and c not in SKIPPED_CODES]
        failed_final = (step["results"] is None and answering and task["mode"] in SINGLE_MODES
                        and not scores[run]["pass"])
        if not codes and not failed_final:
            continue
        if failed_final:
            student = next(c["function"] for c in made if c["function"]["name"] == "answer")
            if all(x is not False for x in answer_checks(student["arguments"], task)):
                skipped["failed for a reason other than numbers or abstention"] += 1
                continue
        candidates.append({"step": step, "task": task, "run": run,
                           "reason": codes[0] if codes else "failed_answer"})

    tools = Tools(config)
    from era_agent.agent.loop import ANSWER_SPEC
    from era_agent.agent.schema import problems as answer_problems

    client = httpx.Client(timeout=600)

    def fix(c: dict) -> tuple[dict | None, str]:
        step, task = c["step"], c["task"]
        context = ([{"role": "system", "content": step["system"]}] if step["system"] else []) + step["history"]
        prompt = tokenizer.apply_chat_template(context, tools=step["tools"] or None, tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        if len(tokenizer(prompt).input_ids) > args.max_prompt:
            return None, "prompt too long"
        reply = client.post(f"{args.teacher}/completions", json={
            "model": args.teacher_model, "prompt": prompt, "n": args.samples, "max_tokens": 4000,
            "temperature": args.temperature, "stop": ["<|im_end|>"]}).json()
        earlier = {call_key(t["function"]) for m in step["history"] for t in m.get("tool_calls", [])}
        rejected_calls = [t["function"] for t in step["action"].get("tool_calls", [])]
        names = {t["function"]["name"] for t in step["tools"]}
        why = Counter()
        for choice in reply["choices"]:
            calls = parse_calls(choice["text"], step["tools"])
            if not calls:
                why["unparsed or no call"] += 1
                continue
            if [call_key(x) for x in calls] == [call_key(x) for x in rejected_calls]:
                why["same as student"] += 1
                continue
            if any(call_key(x) in earlier for x in calls):
                why["repeat"] += 1
                continue
            answer = next((x for x in calls if x["name"] == "answer"), None)
            if answer:
                checks = [x for x in answer_checks(answer["arguments"], task) if x is not None]
                if c["reason"] == "failed_answer" and not (checks and all(checks)):
                    why["answer fails gold"] += 1
                    continue
                if answer_problems(answer["arguments"], ANSWER_SPEC.parameters):
                    why["malformed answer"] += 1
                    continue
            elif any(error_code(json.dumps(tools.run(task["as_of"], names, x), default=str)) for x in calls):
                why["tool error"] += 1
                continue
            chosen_message = as_message(choice["text"], calls)
            full = lambda m: tokenizer.apply_chat_template(context + [m], tools=step["tools"] or None,
                                                           tokenize=False, enable_thinking=False)
            completion = lambda text: text[len(prompt):text.index("<|im_end|>", len(prompt)) + len("<|im_end|>")]
            chosen, rejected = completion(full(chosen_message)), completion(full(step["action"]))
            return {"prompt": prompt, "chosen": chosen, "rejected": rejected, "task_id": task["id"],
                    "sample": c["run"][1], "mode": task["mode"], "reason": c["reason"]}, "ok"
        return None, "no valid teacher fix: " + ", ".join(f"{k} {v}" for k, v in why.items())

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(fix, candidates))
    pairs = [p for p, _ in results if p]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(candidates)} bad steps -> {len(pairs)} pairs -> {args.out}")
    print("bad steps by reason:", dict(Counter(c["reason"] for c in candidates)))
    print("pairs by reason:", dict(Counter(p["reason"] for p in pairs)))
    print("pairs by mode:", dict(Counter(p["mode"] for p in pairs)))
    print("dropped:", dict(Counter(why for p, why in results if not p)), dict(skipped))


if __name__ == "__main__":
    main()
