import os
import sys
from pathlib import Path

import pytest

TRAINING = Path(__file__).resolve().parents[1]
ROOT = TRAINING.parent
sys.path.insert(0, str(TRAINING))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

SFT_SAMPLE = ROOT / "results" / "core-4b-sft-k8-2314fd7" / "dev"


@pytest.fixture(scope="session")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")


def tool_call(name: str, **arguments) -> dict:
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


def assistant(content: str = "", *calls: dict) -> dict:
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = list(calls)
    return message


def conversation(*messages: dict, system: str = "sys", tools=None) -> dict:
    return {"system": system, "tools": tools or [], "messages": [{"role": "user", "content": "Q"}, *messages]}
