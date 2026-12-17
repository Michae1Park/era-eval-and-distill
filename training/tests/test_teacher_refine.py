import json
import re
import subprocess

import pytest
import torch
from conftest import ROOT, TRAINING
from safetensors import safe_open
from safetensors.torch import save_file

from merge_lora import merge
from retemplate_qwen36 import convert, retemplate

PIPELINE = TRAINING / "pipeline_teacher_refine.sh"


@pytest.fixture(scope="module")
def script() -> str:
    return PIPELINE.read_text()


def write_model(path, tensors):
    path.mkdir()
    save_file(tensors, path / "model-00001-of-00001.safetensors", metadata={"format": "pt"})
    (path / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}))
    (path / "config.json").write_text("{}")


def test_merge_adds_scaled_lora_delta_and_keeps_other_weights(tmp_path):
    torch.manual_seed(0)
    weight, other = torch.randn(6, 4, dtype=torch.bfloat16), torch.randn(3, dtype=torch.bfloat16)
    write_model(tmp_path / "base", {"model.layers.0.q_proj.weight": weight, "model.norm.weight": other})
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    a, b = torch.randn(2, 4), torch.randn(6, 2)
    save_file({"base_model.model.model.layers.0.q_proj.lora_A.weight": a,
               "base_model.model.model.layers.0.q_proj.lora_B.weight": b}, adapter / "adapter_model.safetensors")
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}))
    assert merge(tmp_path / "base", adapter, tmp_path / "out") == 1
    with safe_open(tmp_path / "out" / "model-00001-of-00001.safetensors", "pt") as f:
        merged, kept = f.get_tensor("model.layers.0.q_proj.weight"), f.get_tensor("model.norm.weight")
    expected = (weight.float() + 2 * (b @ a)).to(torch.bfloat16)
    assert torch.equal(merged, expected)
    assert torch.equal(kept, other)
    assert (tmp_path / "out" / "config.json").exists()


def test_merge_refuses_adapter_modules_missing_from_the_base(tmp_path):
    write_model(tmp_path / "base", {"model.norm.weight": torch.ones(2)})
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    save_file({"base_model.model.model.x.lora_A.weight": torch.ones(1, 2),
               "base_model.model.model.x.lora_B.weight": torch.ones(2, 1)}, adapter / "adapter_model.safetensors")
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 1, "lora_alpha": 2}))
    with pytest.raises(SystemExit):
        merge(tmp_path / "base", adapter, tmp_path / "out")


def test_merge_matches_the_unsloth_merge_of_the_refined_4b(tmp_path):
    out = tmp_path / "merged"
    merge(TRAINING / "runs/core-sft/merged", TRAINING / "runs/core-refine/adapter", out)
    reference = TRAINING / "runs/core-refine/merged"
    index = json.loads((reference / "model.safetensors.index.json").read_text())["weight_map"]
    mine = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(index) == set(mine)
    for key in [k for k in index if "language_model.layers.3." in k and k.endswith("proj.weight")]:
        with safe_open(reference / index[key], "pt") as f, safe_open(out / mine[key], "pt") as g:
            assert (f.get_tensor(key).float() - g.get_tensor(key).float()).abs().max() <= 4e-3, key


@pytest.mark.parametrize("before,after", [("True", "true"), ("False", "false"), ("None", "null")])
def test_retemplate_rewrites_python_literals_in_tool_parameters(before, after):
    text = f"<function=search>\n<parameter=exact>\n{before}\n</parameter>\n</function>"
    assert retemplate(text) == f"<function=search>\n<parameter=exact>\n{after}\n</parameter>\n</function>"


def test_retemplate_leaves_prose_and_strings_alone():
    text = "It is True that None of them.\n<parameter=query>\nTrue growth\n</parameter>"
    assert retemplate(text) == text
    row = {"prompt": "x", "messages": [{"content": "<parameter=a>\nTrue\n</parameter>"}], "sample": 1}
    assert convert(row)["messages"] == row["messages"]


def test_teacher_data_differs_from_the_4b_data_only_in_literals():
    old = [json.loads(line) for line in (TRAINING / "data/refine-core-k8.jsonl").open()]
    new = [json.loads(line) for line in (TRAINING / "data/refine-core-k8-qwen36.jsonl").open()]
    assert len(old) == len(new)
    undo = lambda s: re.sub(r"(<parameter=[^>\n]+>\n)(true|false|null)(\n</parameter>)",
                            lambda m: m.group(1) + {"true": "True", "false": "False", "null": "None"}[m.group(2)] + m.group(3), s)
    for a, b in zip(old, new):
        assert {k: undo(v) if isinstance(v, str) else v for k, v in b.items()} == a


def test_teacher_pipeline_parses_and_waits_for_the_other_pipelines(script):
    subprocess.run(["bash", "-n", str(PIPELINE)], check=True)
    assert "pipeline_refine_dpo.sh|pipeline_efficiency_rpo.sh|pipeline_teacher_rerun_timeouts.sh" in script


def test_teacher_pipeline_pins_every_python_call(script):
    for line in script.splitlines():
        if re.search(r"\bpython3? ", line) and "PIN" not in line and not line.lstrip().startswith("#"):
            assert "--set" in line or "evaluate" in line, line


def test_teacher_pipeline_trains_on_the_same_recipe_as_step_7(script):
    step7 = (TRAINING / "pipeline_refine_dpo.sh").read_text()
    for flag in ("--epochs 2", "--lr 1e-4"):
        assert flag in step7 and flag in script


def test_teacher_pipeline_serves_like_the_teacher_eval(script):
    teacher = (TRAINING / "pipeline_teacher_core_test.sh").read_text()
    for flag in ("--gpu-memory-utilization 0.92", "--max-num-seqs 16", "--max-model-len 32768", "--port 8001",
                 "--tool-call-parser qwen3_coder", "--reasoning-parser qwen3", "--k 4"):
        assert flag in teacher and flag in script, flag
    assert "device=cuda" not in script


def test_teacher_pipeline_flags_exist():
    sft_help = subprocess.run(["taskset", "-c", "16-31", str(TRAINING / ".venv/bin/python"), "sft.py", "--help"],
                              cwd=TRAINING, capture_output=True, text=True, check=True).stdout
    for flag in ("--load-in-4bit", "--max-steps", "--no-merge", "--max-len", "--base"):
        assert flag in sft_help
    quant_help = subprocess.run(["taskset", "-c", "16-31", str(TRAINING / "quant/.venv/bin/python"),
                                 str(TRAINING / "quant/quantize_awq.py"), "--help"],
                                capture_output=True, text=True, check=True, env={"CUDA_VISIBLE_DEVICES": ""}).stdout
    assert "--out" in quant_help


def test_teacher_output_label_is_new(script):
    assert not (ROOT / "results/core-test-teacher-refine-2314fd7").exists()
    assert not (TRAINING / "runs/teacher-refine").exists()


def test_bf16_base_and_teacher_template_are_cached():
    from huggingface_hub import snapshot_download

    base = snapshot_download("Qwen/Qwen3.6-27B", local_files_only=True)
    index = json.loads(open(f"{base}/model.safetensors.index.json").read())["weight_map"]
    assert all(__import__("os").path.exists(f"{base}/{shard}") for shard in set(index.values()))
    teacher = snapshot_download("cyankiwi/Qwen3.6-27B-AWQ-INT4", local_files_only=True)
    assert open(f"{teacher}/chat_template.jinja").read()
