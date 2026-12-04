# era-eval-and-post-training

Evaluate the [equity-research-agent](https://github.com/Michae1Park/equity-research-agent) (ERA), then distill its teacher model (Qwen3.6-27B) into a student of 8B or smaller with SFT and DPO, and show where the student closes the gap and at what cost.

The agent repo is the system under test and is never modified here. All eval code, results and docs live in this repo.

## Plan

The high-level TODO list is in [`docs/plan.md`](docs/plan.md): eval → data (SFT, DPO) → eval and shift analysis → decision and write-up. Day-to-day progress is in [`docs/action_items.md`](docs/action_items.md).

## Docs

| Doc | Contents |
|---|---|
| [`docs/plan.md`](docs/plan.md) | High-level TODO list: the 9 steps |
| [`docs/evaluation.md`](docs/evaluation.md) | What is measured: eval sets, checks, judge calibration, shift analysis, cost |
| [`docs/posttraining.md`](docs/posttraining.md) | Rejection-sampled SFT and on-policy DPO |
| [`docs/results.md`](docs/results.md) | Results, starting from the teacher baseline |
| [`docs/action_items.md`](docs/action_items.md) | Working log: current state, next steps, done |
| [`docs/harness.md`](docs/harness.md) | How to run, score and compare |
| [`docs/bench.md`](docs/bench.md) | ERA-Bench sources, splits, schema |
| [`docs/bench-coverage.md`](docs/bench-coverage.md) | Generated bench counts |

```
eval/       bench, harness, scoring, judge (never imports training/)
training/   rollouts, filtering, SFT, DPO
results/    run outputs (gitignored, never committed)
docs/
```
