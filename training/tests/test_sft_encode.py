import json
from pathlib import Path

import pytest
from conftest import ROOT, TRAINING, assistant, tool_call

from sft import SERVING_FILES, encode, serving_source

REFINE = TRAINING / "data" / "refine-core-k8.jsonl"
GENERATION_PROMPT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def targets(tokenizer, encoded: dict) -> str:
    return tokenizer.decode([t for t in encoded["labels"] if t != -100])


def test_conversation_row_trains_only_assistant_turns(tokenizer):
    row = {"messages": [{"role": "system", "content": "SYSTEM TEXT"},
                        {"role": "user", "content": "USER QUESTION"},
                        assistant("", tool_call("financials", company="UBER")),
                        {"role": "tool", "content": "TOOL RESULT 123"},
                        assistant("FINAL ANSWER")],
           "tools": []}
    text = targets(tokenizer, encode(tokenizer, row))
    assert "FINAL ANSWER" in text
    assert "financials" in text
    for hidden in ("SYSTEM TEXT", "USER QUESTION", "TOOL RESULT 123"):
        assert hidden not in text
    assert text.count("<|im_end|>") == 2


def test_prompt_completion_row_trains_exactly_the_completion(tokenizer):
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": "USER QUESTION"}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    assert prompt.endswith(GENERATION_PROMPT)
    completion = "The answer is 42.<|im_end|>"
    encoded = encode(tokenizer, {"prompt": prompt, "completion": completion})
    assert targets(tokenizer, encoded) == completion
    first = next(i for i, t in enumerate(encoded["labels"]) if t != -100)
    assert tokenizer.decode(encoded["input_ids"][:first]) == prompt


def test_prompt_completion_row_ignores_messages_key(tokenizer):
    row = {"prompt": "P", "completion": "C<|im_end|>", "messages": [{"role": "user", "content": "X"}], "tools": []}
    assert targets(tokenizer, encode(tokenizer, row)) == "C<|im_end|>"


@pytest.mark.skipif(not REFINE.exists(), reason="refinement data not built")
def test_every_refinement_row_encodes_with_correct_targets(tokenizer):
    rows = [json.loads(line) for line in REFINE.open()]
    assert rows
    too_long, mismatched, empty = [], [], []
    for i, row in enumerate(rows):
        encoded = encode(tokenizer, row)
        if len(encoded["input_ids"]) > 32768:
            too_long.append(i)
        labelled = [t for t in encoded["labels"] if t != -100]
        if not labelled:
            empty.append(i)
        elif "completion" in row and tokenizer.decode(labelled) != row["completion"]:
            mismatched.append(i)
    assert not empty, f"rows with no training tokens: {empty[:5]}"
    assert not too_long, f"rows over the 32k max length (dropped by sft.py): {too_long[:5]}"
    assert not mismatched, f"fix rows whose targets differ from the completion: {mismatched[:5]}"


def test_serving_source_uses_local_base_directory(tmp_path):
    assert serving_source(str(tmp_path)) == tmp_path


def test_sft_model_folder_has_the_files_the_refined_model_copies():
    merged = TRAINING / "runs" / "core-sft" / "merged"
    assert (merged / "config.json").exists()
    missing = [n for n in SERVING_FILES if not (merged / n).exists()]
    assert not missing, f"serving files missing from the SFT model: {missing}"


def test_local_base_resolves_from_the_training_directory(monkeypatch):
    monkeypatch.chdir(TRAINING)
    assert serving_source("runs/core-sft/merged") == Path("runs/core-sft/merged")
    assert ROOT.exists()


def test_mixed_rows_collate_with_padding_masked(tokenizer):
    from sft import collate

    short = encode(tokenizer, {"prompt": "P", "completion": " done<|im_end|>"})
    long = encode(tokenizer, {"messages": [{"role": "user", "content": "Q " * 50}, assistant("A " * 20)], "tools": []})
    batch = collate([short, long])
    width = max(len(short["input_ids"]), len(long["input_ids"]))
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape == (2, width)
    pad = width - len(short["input_ids"])
    assert batch["attention_mask"][0].sum().item() == len(short["input_ids"])
    assert (batch["labels"][0, -pad:] == -100).all()
    assert batch["attention_mask"][1].all()
