# Post-training

Train a small model against the failures found in [`evaluation.md`](evaluation.md#b-diagnose-and-verify), then measure it with the same tests.

- **Order:** cheapest training signal first, richest last.
- **Check:** each stage vs. the previous one on dev.

## Training data

| Data | What | Size |
|---|---|---|
| [`training/data/train.jsonl`](../training/data/train.jsonl) | Task prompts with gold, in the same schema as the test cases | 1,263 |

- **Disjoint from evaluation:** no task shared with dev or test.
- **Held-out companies:** no TRIP or CART, so test measures transfer to unseen companies.
- **Template overlap:** 54 tasks reuse a dev/test question's wording at an earlier date, so the gold differs.
- **Never scored:** built by [`build.py`](../eval/bench/src/build.py), but not a test case.

## Stages

| Target failures | Method | Training signal | Model | Success, measured in [`evaluation.md`](evaluation.md) |
|---|---|---|---|---|
| T1–T4: tool choice and args | SFT | 27B runs on train that pass tool orchestration | 7–8B LoRA | T1–T4 ↓ |
| T5–T6: ungrounded answers | DPO | Grounded vs. ungrounded answer pairs, split by [`rules.faithful`](../eval/scoring/rules.py) | 7–8B LoRA | T5–T6 ↓, groundedness ↑ |
| Numeric errors, T7–T8 | GRPO | Rewards from [`rules.numbers`](../eval/scoring/rules.py) and [`rules.trajectory`](../eval/scoring/rules.py) | 3–4B LoRA | Numeric accuracy ↑, T7–T8 ↓ |
| Forecast misses | GRPO | Backtest error on quarters before 2025Q3 ([`backtest.py`](../eval/forecast/backtest.py)) | 3–4B | MdAPE ↓ |

- **Between stages:** dev, with [`compare.py`](../eval/scoring/compare.py): paired Δ with bootstrap CI, McNemar p, fixed and broken tasks.
- **Final model:** test ([Verify](evaluation.md#b-diagnose-and-verify)).

## Status

Training code is **TODO**: it goes in [`training/`](../training/).
