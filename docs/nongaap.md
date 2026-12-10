# Non-GAAP EPS forecasts (design, 2026-12-10)

An optional forecast target, added on a separate path so the revenue and GAAP EPS forecasts and their results stay valid.

## What it is

- **A forecast toggle, not a mode.** Ask and Research are unchanged. Forecasting runs in Research with a forecast question; the toggle adds a target:
  - default: revenue + GAAP EPS;
  - toggle on: also non-GAAP EPS, with the bridge from GAAP.
- **Built on the GAAP model (mean ensemble).** Non-GAAP EPS = GAAP net income + adjustments − tax effect of the adjustments, over diluted shares. This is how analysts build it from a company's reconciliation table. Revenue and operations aren't re-researched; the bridge is.

## Separation from the GAAP path

| | Toggle off (default) | Toggle on |
|---|---|---|
| Model | Today's model, unchanged; no non-GAAP lines | Overlay template (e.g. `nongaap.yaml`) layered on `statements.yaml`: `adj_eps` and bridge drivers |
| What the agent sees | Identical to today | Also `adj_eps` and the bridge |
| Prompt | Current GAAP research prompt | Its own non-GAAP prompt |
| Drivers the agent may change | GAAP drivers | Bridge drivers only; GAAP drivers frozen at the base values |
| Outputs | `results/forecast/` | `results/forecast-nongaap/`; `agentic.py` and current results untouched |

Check: with the toggle off, regenerated defaults and the agent's tool outputs are byte-identical to before.

## The bridge

| Item | In non-GAAP | Notes |
|---|---|---|
| Stock-based compensation | added back | recurring; already a model line |
| Amortization of acquired intangibles | added back | recurring; not separated in the model today |
| Investment gains/losses, revaluations | excluded | unforecastable; lumped in `other_income` today, so a GAAP `other_income` change must be split, not copied |
| Restructuring, legal, impairments | excluded | one-offs |
| Tax effect of adjustments | subtracted | company-specific |

- **Start:** defaults from `adj_eps − eps` history plus SBC from the model; the agent reads the release reconciliation tables through search.
- **Escalate:** curate structured bridge-item history only if the first iteration shows the agent can't reconstruct the items.

## Scope

- **Companies:** only those that report non-GAAP EPS. Option 3 (user): BKNG, EXPE and TRIP (16 quarters of `adj_eps`), and UBER (since 2025Q4).
- **Left out:** ABNB, CART, DASH and LYFT report no non-GAAP EPS; the street's figure is each analyst's own, so there's no actual to anchor or score against.
- **History rule (same for every company):** at least 2 prior quarters of non-GAAP history. UBER 2026Q1 has one, so it's excluded.
- **Full set:** 11 forecasts (BKNG, EXPE, TRIP × 2026 Q1–Q3, plus UBER Q2–Q3).

## Run design

- **Votes and combiner:** 3 votes on the bridge, combined by the mean ensemble (each driver averaged; a vote that didn't change it counts as the default). The reconciler was dropped on 2026-12-10. Each case is combined as soon as its own 3 votes finish.
- **Budget:** 12 tool calls per vote.
- **Context:** the non-GAAP votes see the GAAP changes in the base (driver, default → value), not the GAAP traces.
- **GAAP base, reused:** the mean-ensemble changes saved in `results/forecast/full24-eb4a438/forecasts.csv` (`mean_changes`).
  - Rebuild = defaults at the as-of + kept changes (deterministic, no LLM).
  - Each case first checks that the rebuilt revenue and GAAP EPS match the saved `mean_ensemble` values exactly; on a mismatch, GAAP reruns fresh.
  - The base stays frozen through the non-GAAP iterations. It is regenerated once after any GAAP-path change.
- **Order:** non-GAAP first, then the GAAP post-mortem fix (unanimous cost-cut loophole), then regenerate the non-GAAP base once.

## Iteration plan

1. **Tune:** 4 cases, one random 2026 quarter per company (seeded, UBER from Q2–Q3). Iterate until reasonable.
2. **Validate:** 4 more cases, a different quarter per company. One more iteration if issues show.
3. **Full:** all 11.

## Scoring and pass criteria

- **Actual:** the company-reported non-GAAP diluted EPS (`kpi:adj_eps`).
- **Baseline:** the mean-ensemble GAAP model + the default bridge (no LLM).
- **Consensus:** compared only where Alpha Vantage's reported EPS is within 5% of the company's non-GAAP actual. Published only as aggregates and graded marks ([`results.md`](results.md) §8.1 data policy).
- **Pass:**
  - ballpark hits (within 10% or 0.05) ≥ same-basis consensus;
  - median % error ≤ the default bridge's;
  - no new big misses where the default bridge was in the band.
- **Answer:** reports revenue, GAAP EPS, non-GAAP EPS and the bridge item by item.
