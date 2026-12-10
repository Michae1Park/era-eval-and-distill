import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from conftest import ROOT, SFT_SAMPLE, TRAINING

PIPELINE = TRAINING / "pipeline_refine_dpo.sh"
TEACHER = TRAINING / "pipeline_teacher_core_test.sh"
TASKS = ROOT / "eval" / "bench" / "testcases" / "tasks"


@pytest.fixture(scope="module")
def script() -> str:
    return PIPELINE.read_text()


def variables(script: str) -> dict[str, str]:
    return dict(re.findall(r"^([A-Z_]+)=([^\s(][^\n]*)$", script, re.M))


def test_scripts_parse():
    for path in (PIPELINE, TEACHER):
        subprocess.run(["bash", "-n", str(path)], check=True)


def test_frozen_eval_files_are_clean():
    sys.path.insert(0, str(ROOT / "eval"))
    from freeze import require_frozen

    require_frozen()


def test_agent_worktree_is_clean():
    dirty = subprocess.run(["git", "-C", str(ROOT.parent / "equity-research-agent-2314fd7"), "status", "--porcelain",
                            "--untracked-files=no"], capture_output=True, text=True, check=True).stdout
    assert not dirty, "run.py refuses a dirty agent repo"


def test_inputs_exist(script):
    v = variables(script)
    for path in (TRAINING / "runs" / "core-sft" / "merged" / "config.json",
                 TRAINING / "data" / "refine-core-k8.jsonl",
                 TASKS / "core.tsv", TASKS / "core-test.tsv",
                 ROOT / v["SFT_EVAL"] / "scores.jsonl",
                 ROOT / "eval" / "core_report.py", TRAINING / "stats.py",
                 ROOT / "eval" / "scoring" / "score.py", ROOT / "eval" / "harness" / "run.py"):
        assert path.exists(), path


def test_no_stale_models_would_skip_training(script):
    v = variables(script)
    for name in (v["REFINE"], v["DPO"]):
        folder = ROOT / name
        if folder.exists():
            assert (folder / "train_log.json").exists(), f"{folder} exists without a finished training log"


def test_output_labels_are_new_or_from_this_pipeline(script):
    v = variables(script)
    labels = [v[k] for k in ("REFINE_EVAL", "SAMPLE", "TOPUP", "DPO_EVAL")]
    assert len(set(labels)) == 4
    for label in labels:
        run = next((ROOT / "results" / label).glob("*/run.json"), None)
        if run:
            config = json.loads(run.read_text())["config"]
            assert config.get("device") == "cuda", f"{label} exists from an earlier, different run"


def test_overrides_match_harness_config(script):
    config = yaml.safe_load((ROOT / "eval" / "harness" / "config.yaml").read_text())
    agent = [a.replace("$AGENT_REPO", variables(script)["AGENT_REPO"])
             for a in re.search(r"^AGENT=\((.*)\)$", script, re.M).group(1).split()]
    overrides = agent + ["generation.model=openai:x", "generation.base_url=http://localhost:8005/v1"]
    for item in overrides:
        path, _, _ = item.partition("=")
        node = config
        *parents, leaf = path.split(".")
        for key in parents:
            assert key in node, f"unknown config section {key}"
            node = node[key]
        assert leaf in node, f"--set {path} is not an existing config key"
    assert "device=cuda" in agent
    assert (ROOT / agent[0].split("=")[1]).resolve().is_dir()


def harness_subset_ids(path: Path) -> set[str]:
    _, *lines = path.read_text().splitlines()
    return {line.split("\t")[0] for line in lines if line}


def test_mixed_task_list_is_read_back_by_the_harness(script, tmp_path):
    code = next(c for c in re.findall(r"<<'PY'\n(.*?)\nPY\n", script, re.S) if "mixed" in c)
    scores = SFT_SAMPLE / "scores.jsonl"
    if not scores.exists():
        pytest.skip("SFT sample not present")
    out = tmp_path / "mixed.tsv"
    subprocess.run([sys.executable, "-c", code, str(scores), str(out)], check=True, capture_output=True)
    runs: dict[str, list[bool]] = {}
    for s in map(json.loads, scores.open()):
        if s["pass"] is not None:
            runs.setdefault(s["task_id"], []).append(bool(s["pass"]))
    expected = {t for t, v in runs.items() if any(v) and not all(v)}
    assert harness_subset_ids(out) == expected
    assert len(expected) == 53


def test_core_test_subset_has_200_tasks():
    assert len(harness_subset_ids(TASKS / "core-test.tsv")) == 200
    assert len(harness_subset_ids(TASKS / "core.tsv")) == 300


def test_sample_sizes_reach_k32(script):
    first = int(re.search(r"--label \$SAMPLE .*?--k (\d+)", script, re.S).group(1))
    topup = int(re.search(r"--label \$TOPUP .*?--k (\d+)", script, re.S).group(1))
    assert first + topup == 32


def test_sampling_writes_telemetry_where_the_pair_builder_reads_it(script):
    for var in ("SAMPLE", "TOPUP"):
        assert f"ERA_TELEMETRY=1 ERA_TELEMETRY_DB=$ROOT/results/${var}/telemetry.db" in script
    assert "build_rs_dpo.py ../results/$SAMPLE/dev ../results/$TOPUP/dev" in script


def test_rpo_uses_the_sft_term(script):
    assert re.search(r"dpo\.py data/dpo-refine-filtered\.jsonl.*--sft-weight 1\.0", script, re.S)
    assert "filter_dpo.py data/dpo-refine.jsonl --out data/dpo-refine-filtered.jsonl" in script


def test_servers_and_ports_are_consistent(script):
    assert script.count("--port 8005") == 1
    assert "generation.base_url=http://localhost:8005/v1" in script
    assert "stop_port 8001" in script
    assert script.index("stop_port 8001") < script.index("sft.py")


def cli_flags(command: str) -> set[str]:
    return set(re.findall(r"(--[a-z][a-z-]*)", command))


@pytest.mark.parametrize("tool", ["sft.py", "dpo.py", "build_rs_dpo.py", "filter_dpo.py"])
def test_flags_used_in_the_pipeline_exist(script, tool):
    commands = [c for c in re.split(r"\n(?=\S)", script) if tool in c]
    assert commands, tool
    help_text = subprocess.run([sys.executable, str(TRAINING / tool), "--help"], capture_output=True, text=True,
                               cwd=TRAINING, check=True).stdout
    for command in commands:
        used = cli_flags(command.split(tool, 1)[1].split(")")[0])
        assert used, command
        missing = {f for f in used if f not in help_text}
        assert not missing, f"{tool} does not accept {missing}"


def test_stats_and_report_run_on_existing_results(script):
    v = variables(script)
    sft = ROOT / v["SFT_EVAL"]
    base = ROOT / "results" / "core-test-4b-base-2314fd7" / "test"
    subprocess.run([str(TRAINING / ".venv" / "bin" / "python"), str(TRAINING / "stats.py"), str(base), str(sft)],
                   check=True, capture_output=True, timeout=600)
    subprocess.run(["uv", "run", "python", "eval/core_report.py", str(TASKS / "core-test.tsv"), str(sft)],
                   check=True, capture_output=True, cwd=ROOT, timeout=600)


def function(script: str, name: str) -> str:
    return re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", script, re.M | re.S).group(0)


def run_bash(body: str, tmp_path: Path) -> subprocess.CompletedProcess:
    path = tmp_path / "t.sh"
    path.write_text("set -euo pipefail\nstep() { echo \"$*\"; }\n" + body)
    return subprocess.run(["bash", str(path)], capture_output=True, text=True, timeout=120)


def test_wait_port_gives_up_when_no_server_runs(script, tmp_path):
    result = run_bash(function(script, "wait_port") + "wait_port 8999\necho REACHED\n", tmp_path)
    assert result.returncode == 1
    assert "REACHED" not in result.stdout
    assert "did not come up" in result.stdout


def test_check_traces_stops_on_gpu_errors_only(script, tmp_path):
    good = tmp_path / "good.jsonl"
    good.write_text("\n".join(json.dumps(t) for t in [
        {"task_id": "a", "status": "ok"}, {"task_id": "b", "status": "timeout"},
        {"task_id": "c", "status": "agent_error", "error": "ValueError: bad metric"}]) + "\n")
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"task_id": "d", "status": "infra_error",
                               "error": "OutOfMemoryError: CUDA out of memory"}) + "\n")
    helper = function(script, "check_traces")
    assert run_bash(helper + f"check_traces {good}\n", tmp_path).returncode == 0
    assert run_bash(helper + f"check_traces {bad}\n", tmp_path).returncode == 1


def test_every_sample_and_eval_is_checked_before_scoring(script):
    assert 'check_traces "results/$1/test/traces.jsonl"' in function(script, "evaluate")
    for var in ("SAMPLE", "TOPUP"):
        check = script.index(f"check_traces results/${var}/dev/traces.jsonl")
        assert check < script.index(f"score.py results/${var}/dev")


def test_retrieval_device_is_decided_once_before_the_first_eval(script):
    calls = [m.start() for m in re.finditer(r"^pick_retrieval_device$", script, re.M)]
    assert len(calls) == 1
    assert calls[0] < script.index("evaluate $REFINE_EVAL")
    assert calls[0] > script.index("serve $REFINE core-refine")


def test_reports_cannot_abort_the_pipeline(script):
    for line in script.splitlines():
        if "stats.py" in line or "core_report.py" in line:
            assert "|| step" in line, line


def test_gpu_retrieval_check_accepts_its_flags():
    help_text = subprocess.run([str(ROOT / ".venv" / "bin" / "python"), str(TRAINING / "check_gpu_retrieval.py"),
                                "--help"], capture_output=True, text=True, check=True).stdout
    for flag in ("--agent-repo", "--threads", "--passages", "--rounds"):
        assert flag in help_text


def test_dpo_refuses_to_train_on_no_pairs():
    source = (TRAINING / "dpo.py").read_text()
    assert "if not kept:" in source and "nothing to train" in source
