# era-eval-and-post-training

Evaluate the [equity-research-agent](https://github.com/Michae1Park/equity-research-agent) (ERA), then distill its teacher model (Qwen3.6-27B) into a student of 8B or smaller with SFT and DPO, and show where the student closes the gap and at what cost.

The agent repo is the system under test and is never modified here. All eval code, results and docs live in this repo.

## Plan

| # | Step | Output | Status |
|---|---|---|---|
| **Eval** | | | |
| 1 | Baseline the teacher on full dev; extract a 50–300 task debug set, categorized | [Baseline](docs/results.md#1-teacher-baseline), [debug set](docs/results.md#2-debug-set) | Done |
| 2 | Small human calibration set for the judge | 50 labelled runs, Cohen's κ and % agreement | TODO |
| 3 | Lock the agent harness (improve first, then freeze) | Frozen harness commit and config hash | In progress |
| **Data** | | | |
| 4 | Rejection sampling: teacher rollouts on train, filtered by deterministic checks and rubric verifiers, then SFT | Rejection rates, data distribution, SFT checkpoint | TODO |
| 5 | On-policy rollouts from the SFT checkpoint; pair verified wins against real SFT failures, then DPO | Preference pairs, DPO checkpoint | TODO |
| **Analysis** | | | |
| 6 | Multi-seed eval: base → SFT → DPO | pass@1 and pass^k with CIs per checkpoint | TODO |
| 7 | Distribution-shift analysis across checkpoints | Tool calls, step cost, failure buckets | TODO |
| 8 | Judge calibration: deterministic checks first, LLM judge validated on the 50 human-verified runs | Agreement report | TODO |
| **Decision** | | | |
| 9 | Task success vs. latency and cost: small base → SFT → SFT + DPO → teacher | Pareto table and write-up | TODO |

## Docs

| Doc | Contents |
|---|---|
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
