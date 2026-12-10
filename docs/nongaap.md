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

## The bridge (as built, agent `219c37c`)

Top-down from the GAAP model, so the bridge never reads GAAP other income (investment gains and revaluations swing the GAAP-to-non-GAAP gap by hundreds of millions a quarter):

| Line | Forecast | History |
|---|---|---|
| `ng_other` | mean of the last two quarters + `@ng_other_adj` | non-GAAP pre-tax − (adj. EBITDA − D&A), implied at `@ng_tax_rate` |
| `adj_pretax` | adj. EBITDA − D&A + `ng_other` | non-GAAP net income / (1 − `@ng_tax_rate`) |
| `ng_tax` | `adj_pretax` × `@ng_tax_rate` | |
| `adj_net_income` | `adj_pretax` − `ng_tax` | `adj_eps` × diluted shares |
| `adj_eps` | `adj_net_income` / diluted shares | company-reported (`kpi:adj_eps`) |
| `gaap_other_income`, `ng_bridge` | shown for the item-by-item bridge to GAAP net income | |

- **Agent drivers (toggle on, only these):** `ng_tax_rate` (bounds 10–35%) and `ng_other_adj` (± 2 × the largest `ng_other` in 8 quarters).
- **Defaults:** `ng_tax_rate` = 1 − the slope of non-GAAP net income on adj. EBITDA − D&A over the last 8 quarters (≥ 4 points; else the GAAP default); `ng_other_adj` = 0. Changing the tax rate re-derives `ng_other`'s history at the new rate, so the two stay consistent.
- `ng_other` is stable (BKNG about −20 to −75, EXPE −10 to −30, TRIP −5 to −20, UBER about −450 to −550 USD M a quarter), while non-GAAP minus GAAP net income swings from −740 to +1,290 (UBER).
- **Data gaps:** Q4 uses Q3's diluted shares, and a quarter whose D&A isn't filed yet (Q4, or the latest quarter before its 10-Q) uses the latest earlier D&A.
- **Toggle off:** byte-identical models, drivers, `model_view` review and `run_scenario` for all 8 companies at two as-of dates. Unit tests show the same 19 failures as before the change.

**Baseline (GAAP mean ensemble + default bridge, no LLM): 7/11 within the band.** The big misses come from the frozen GAAP base: EXPE Q1 −35%, UBER Q2 +31%, TRIP Q1 (actual −0.11).

**Sets** (seed 20261210, `eval/forecast/corpus/nongaap-*.tsv`): tune BKNG Q3, EXPE Q2, TRIP Q1, UBER Q3; validate BKNG Q2, EXPE Q3, TRIP Q2, UBER Q2.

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
- **Reading a miss (user, 2026-12-10, same as GAAP):** closeness to the actual first, parity with consensus second. A large miss is acceptable when it is on par with or better than the same-basis consensus miss for that quarter: a miss shared with the street points to an unforecastable quarter, not to the agent. Where consensus is not same-basis, a miss is judged against the default bridge only.
- **Answer:** reports revenue, GAAP EPS, non-GAAP EPS and the bridge item by item.
