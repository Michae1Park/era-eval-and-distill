import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval/harness"), str(ROOT / "eval")]

from agents.base import RunContext  # noqa: E402
from agents.era import EraAgent  # noqa: E402

CONTEXT_WINDOW = 32768


def responses(steps: list[dict]) -> tuple[list[dict], list[dict]]:
    planner, agent = [], []
    current = None
    for step in steps:
        if step["kind"] == "model":
            current = {"step": step, "calls": []}
            (planner if step["scope"] == "planner" else agent).append(current)
            if step["name"] == "answer":
                current["calls"].append(("answer", step["arguments"]))
        else:
            current["calls"].append((step["name"], step["arguments"]))
    return planner, agent


def normal(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def compare(trace: dict, replayed: dict) -> list[str]:
    problems = []
    old, new = trace["steps"], replayed["steps"]
    if len(old) != len(new):
        problems.append(f"steps {len(old)} vs {len(new)}")
    for i, (a, b) in enumerate(zip(old, new)):
        for key in ("kind", "name", "scope"):
            if a.get(key) != b.get(key):
                problems.append(f"step {i} {key} {a.get(key)!r} vs {b.get(key)!r}")
        if a["kind"] == "tool":
            if normal(a["arguments"]) != normal(b["arguments"]):
                problems.append(f"step {i} arguments differ")
            if normal(a["result"]) != normal(json.loads(normal(b["result"]))):
                problems.append(f"step {i} {a['name']} result differs")
    if normal(trace.get("answer")) != normal(json.loads(normal(replayed.get("answer")))):
        problems.append("final answer differs")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="results/<label>/<split> with run.json and traces.jsonl")
    ap.add_argument("--out", type=Path, required=True, help="directory for telemetry.db, traces.jsonl, replay.jsonl")
    ap.add_argument("--agent-repo", help="override config agent_repo")
    ap.add_argument("--ids", type=Path, help="tsv/txt whose first column lists the task ids to replay")
    ap.add_argument("--passing", action="store_true", help="replay only runs that passed")
    ap.add_argument("--shard", default="0/1", help="i/n: replay every n-th run starting at i")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["ERA_TELEMETRY"] = "1"
    os.environ["ERA_TELEMETRY_DB"] = str((args.out / "telemetry.db").resolve())
    config = json.loads((args.run / "run.json").read_text())["config"]
    if args.agent_repo:
        config["agent_repo"] = args.agent_repo
    split = args.run.name
    tasks = {t["id"]: t for t in map(json.loads, (ROOT / f"eval/bench/testcases/tasks/{split}.jsonl").open())}
    wanted = None
    if args.ids:
        wanted = {line.split("\t")[0] for line in args.ids.read_text().splitlines() if line and not line.startswith("id\t")}
    passed = None
    if args.passing:
        passed = {(s["task_id"], s["sample"]) for s in map(json.loads, (args.run / "scores.jsonl").open()) if s["pass"]}
    run_dir = args.run.resolve()
    out_dir = args.out.resolve()

    agent = EraAgent()
    agent.setup(config, RunContext(out_dir, config["agent"]["result_chars"]))

    from era_agent import telemetry
    from era_agent.models import OpenAICompatibleModel, Response, ToolCall

    queues = {"planner": [], "agent": []}

    def replay(self, messages, tools=None, system=None, max_tokens=8000, tool_choice=None):
        queue = queues["agent" if tools else "planner"]
        if not queue:
            raise RuntimeError("replay ran out of recorded responses")
        item = queue.pop(0)
        step = item["step"]
        calls = [ToolCall(f"call_{i}", name, arguments) for i, (name, arguments) in enumerate(item["calls"])]
        return Response(step.get("text") or "", calls, step.get("input_tokens") or 0, step.get("output_tokens") or 0,
                        0.0, self.model, "tool_calls" if calls else "stop")

    OpenAICompatibleModel.complete = telemetry.logged_complete(replay)
    OpenAICompatibleModel.context_window = lambda self: CONTEXT_WINDOW

    done = set()
    traces_out = out_dir / "traces.jsonl"
    if traces_out.exists():
        done = {(t["task_id"], t["sample"]) for t in map(json.loads, traces_out.open())}
    report = (out_dir / "replay.jsonl").open("a")
    kept = traces_out.open("a")
    counts = {"match": 0, "mismatch": 0, "error": 0}
    shard, shards = map(int, args.shard.split("/"))
    for n, line in enumerate((run_dir / "traces.jsonl").open()):
        if n % shards != shard:
            continue
        trace = json.loads(line)
        key = (trace["task_id"], trace["sample"])
        if key in done or (wanted and trace["task_id"] not in wanted) or (passed is not None and key not in passed):
            continue
        if trace.get("status") != "ok":
            continue
        planner, steps = responses(trace["steps"])
        queues["planner"][:], queues["agent"][:] = planner, steps
        try:
            with telemetry.run("replay", input=trace["task_id"], mode=trace["mode"], sample=trace["sample"]):
                replayed = agent.run(tasks[trace["task_id"]])
            problems = compare(trace, replayed)
            if queues["planner"] or queues["agent"]:
                problems.append(f"unused responses {len(queues['planner'])}+{len(queues['agent'])}")
            status = "match" if not problems else "mismatch"
        except Exception as e:  # noqa: BLE001  one bad replay is reported, not fatal
            problems, status = [f"{type(e).__name__}: {e}"[:300]], "error"
        counts[status] += 1
        report.write(json.dumps({"task_id": key[0], "sample": key[1], "mode": trace["mode"], "status": status,
                                 "problems": problems[:10]}) + "\n")
        report.flush()
        kept.write(line)
        kept.flush()
        print(f"{key[0]}#{key[1]} {status} {problems[:2]}", flush=True)
    print(counts)


if __name__ == "__main__":
    main()
