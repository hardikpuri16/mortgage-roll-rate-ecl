# Assumptions and decisions

Running log. Each entry: the decision, why, and where it is applied in code.
Sources: Freddie Mac SFLLD User Guide (`data/raw/docs/user_guide.pdf`, page numbers below) and file layout (`file_layout_july_2026.xlsx`).

## Environment
- Python 3.12 in `.venv` (uv-managed). The system Python 3.15 lacks wheels for some packages, and Homebrew's 3.13 install is broken.
- Rebuild: `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt`, then `.venv/bin/python run_phase1.py`.

## Data scope
- Freddie Mac standard **sample** files: a simple random sample of 50,000 loans per vintage year (guide p3). Files: `sample_YYYY.zip` → `sample_orig_YYYY.txt`, `sample_perf_YYYY.txt`.
- Training vintages: 2005-2008. Holdout vintages: 2012-2013 (2013 added for more default events in the backtest).
- Performance data runs to the 2026 release cutoff. The holdout loans' window includes COVID (2020-2021), so forbearance-era delinquency is in the holdout. Phase 5 must handle or flag this.
- Vintage = the year in the sample file name. One 2008-file loan has a `09Q1` loan id (first payment 2009-03); kept as vintage 2008.

## Schema (`src/creditmc/panel.py: build_schema`)
- Field order, names, and types come from the official layout xlsx and are written to `schema/*.csv`. No hardcoded positions.
- Names are snake_case of the official attribute names.
- Load fails if a file's column count differs from the schema (31 origination, 35 performance), or a numeric field holds non-numeric text.
- "Not Available" sentinels set to null, transcribed from the guide glossary with page numbers in `schema/*.csv` (e.g. credit score 9999 p4; LTV, CLTV, DTI 999 p5-6).
- Shortcut: all numeric fields are read as float64; codes are cast to int where used.

## States (`src/creditmc/panel.py: assign_state`)
The zero-balance code takes priority over delinquency status in the same month.

| State | Rule | Source |
|---|---|---|
| Current | delinquency status `00` | p10 |
| 30DPD | `01` | p10 |
| 60DPD | `02` | p10 |
| 90+DPD | `03` and above (capped at 99) | p10 |
| Default | zero-balance code 02 Third Party Sale, 03 Short Sale or Charge Off, 09 REO Disposition, 15 Whole Loan Sale | p11 |
| Default | delinquency status `RA` (REO Acquisition) | p10 |
| Prepaid | zero-balance code 01 Prepaid or Matured | p11 |
| censored (state null) | zero-balance code 16 Reperforming Loan Securitization, 96 Defect before credit event | p11, p17 |
| missing (state null) | delinquency status `XX` (not available); none in these vintages | p10 |

- **Default codes = the guide's Actual Loss codes** (02, 03, 09, 15; p13), so every Default has loss fields for Phase 4 LGD.
- **Deviation from the original spec, approved 2026-12-18: `RA` counts as Default.** RA means Freddie has acquired the property through foreclosure. The borrower cannot cure, and the ZB 09 disposition comes months later. Without this, REO loans would sit in 90+DPD after foreclosure. Effect: 7,853 of 14,296 defaults are dated at RA rather than at ZB 09. To revert, delete the `RA` line in `assign_state`.
- **Matured loans are counted as Prepaid** (code 01 does not separate them). Rare in these vintages.
- **ZB 16 is censored, not cured.** These loans were delinquent and then modified, so censoring them slightly understates default for that group. 3,880 loans (1.3%).
- **ZB 96 is censored.** The loan was repurchased for a defect before any credit event, so it never defaulted under Freddie. 1,367 loans.
- Defects confirmed *after* a default keep their default code and are counted as Default. Their loss fields are null (p12-13), so Phase 4 LGD must exclude them.
- Unknown codes raise an error at panel build (tested in `tests/test_states.py`).

## Panel (`build_panel_lazy`)
- One row per loan-month. Rows after the first absorbing state are dropped. (The raw data has none after the zero-balance row, but RA-then-ZB09 loans lose their later rows.)
- `prev_state` is null when the previous record is not exactly one month earlier (`gap_before`; 106 rows), so only true one-month transitions are counted.
- `ever_90` marks loans that have been 90+DPD at or before that month.
- **Default timing.** The median lag from first 90+DPD to Default is 14 months (IQR 7-31). 194 defaults (short sales, third-party sales) never reached 90+. Phase 4 should report ECL under both disposition default and a 90+DPD default (Basel / IFRS 9 rebuttable presumption) using `ever_90`.

## Phase 1 findings to carry forward
- **Odd jumps** (Current→60, Current→90+, 30→90+): 2,908 transitions, 0.014% of DPD→DPD transitions. Kept as reported. Likely servicer reporting timing, which the guide acknowledges (p16).
- **Cures from 90+DPD to Current**: 19,943 transitions. Of these, 23% have a modification flag (Y or P). Most others are likely reinstatements or payment deferrals, which are not modifications (p10). This is relevant to the Phase 5 Markov test: cure rates likely depend on modification history.
- **Reporting cycle change** in May 2019 and Oct 2025 (p16): month boundaries shifted slightly. Not adjusted.

## Phase 2: static chain (`src/creditmc/chain.py`, `run_phase2.py`)
- Estimated on training vintages 2005-2008 only. The 2012-2013 holdout is untouched.
- Monthly transition probabilities are row-normalised counts (the multinomial MLE), with standard errors sqrt(p(1-p)/n). The chain is time-homogeneous: one matrix for all months and loan ages.
- Lifetime PD and expected months to absorption come from the fundamental matrix N = (I-Q)^-1. The 12-month PD is (P^12)[start, Default].
- Segment bands: credit score <620 / 620-679 / 680-739 / 740+; original LTV <=60 / 60-80 / 80-90 / >90 (each band includes its upper bound). Levels with fewer than 1,000 loans are skipped (Missing credit score, 160 loans; Missing LTV, 13 loans).
- 27 cells have 0 < n < 30, all of them direct Current/30/60 -> Default (short sales and third-party sales before 90+). They are kept and flagged in `transition_matrices.csv`.

### Phase 2 findings to carry forward
- **The static chain gets the lifetime level roughly right but the timing wrong.** At 12 months it predicts a 0.27% PD against an actual 0.02-0.09%, because new loans rarely default (seasoning) and the pooled matrix is dominated by crisis-era seasoned loans. It also cannot separate 2007 (9.0% actual lifetime) from 2008 (4.3%). **Phase 3 needs loan age as a covariate**, alongside the macro variables.
- **Severity from 90+ is inverted by credit score.** Lifetime PD from 90+DPD is 35% for scores under 620 but 50% for 740+, and high-score loans reach an outcome faster. A plausible cause is that low-score borrowers cycle in and out of delinquency, while high-score delinquents are concentrated in hard-hit, high-balance markets. This is not verified. It is a candidate for the Phase 5 Markov test (does delinquency history matter?).

## Phase 3: macro-conditioned logit (`src/creditmc/macro.py`, `src/creditmc/logit.py`, `run_phase3.py`)

### Macro data (FRED, public CSV endpoint, cached in `data/raw/fred/`, 106 files)
- State unemployment `XXUR` (monthly, seasonally adjusted), FHFA all-transactions house price index `XXSTHPI` (quarterly), national `UNRATE`, `USSTHPI`, and `MORTGAGE30US` (weekly, averaged to monthly). The data runs to Sep 2026.
- The quarterly house price index is interpolated to monthly in logs.
- **Gaps in the source data, filled by linear interpolation within each state:** October 2025 for all states (BLS did not publish during the 2025 federal shutdown), and Puerto Rico March-April 2020 (BLS suspended collection during COVID).
- **Territories:** Puerto Rico uses its own unemployment series (`PRUR`) with the national house price index. Guam and the Virgin Islands (90 loans) use national series for both. The source of each component is recorded in `macro_source`.
- Publication lags are ignored: macro values for month t-1 are treated as known when predicting the move into month t.
- Beyond Sep 2026, macro is held flat. This only affects projections past the data end, and the comparison curves stop at 216 months.

### Covariates (for the move into month t, measured at t-1; one deterministic function shared by fitting and projection)
- `age` = months since the first payment date, in years, piecewise linear with knots at 12, 36 and 60 months. Months since first payment are used instead of Freddie's Loan Age, which resets on modification.
- `ltv` = **current LTV** = original LTV × scheduled balance share × HPI(month before first payment) / HPI(t-1), piecewise with knots at 0.8 and 1.0.
  - Shortcut: the balance is the scheduled amortising balance at the original rate and term. It ignores curtailments, missed payments and modifications, so LTV is understated for delinquent loans.
  - Loans past their scheduled maturity (still 90+ years later) have LTV 0.
- `refi_incentive` = original rate − 30-year mortgage rate (percentage points). It uses the original rate even for modified loans.
- `ur` = state unemployment / 10; `ur_chg12` = 12-month change in pp; `hpi_chg12` = 12-month % change × 10.
- `fico` = (score − 700)/100 and `dti` = (DTI − 35)/100. A missing score or DTI is set to the median and flagged.
- Dummies: cash-out refinance, other refinance (purchase is the base), investor, and second home (primary residence is the base).
- **Vintage dummies are deliberately excluded,** so the macro variables have to explain the vintage differences.
- 158 training-vintage loans (2005-08) have a first payment date 2 or more years after their vintage year. The guide (p4) says seller-modified loans report the first payment date as of the modification. They are kept, and their age counts from that date.
- **Covariates are capped at the edge of the training data** (`REFI_FLOOR`, `AGE_CAP_MONTHS` in `logit.py`; current values after the model revision below). Refinance incentive is floored at −1.5pp, the 1st percentile of the revised training window. Age is capped at 96 months, the oldest post-crisis loan in that window (see "Model revision" for why not the 99th percentile). `run_phase3.py` recomputes both and stops if they drift. *Original values: −1.25pp and 216 months.*
  - Why: the December 2025 book has 82% of loans below −1pp, because they locked low rates while the market was at 6.2%, and they project out to 30+ years of age. Uncapped, the logit extrapolated to near-zero prepayment and decades of survival. That pushed lifetime 90+ PD to 21%, against 3.6% ever-90+ to date for the 2012-13 loans.
  - Projections never extrapolate the logit beyond what it saw. LTV still uses the true, uncapped age for amortisation.
  - Refitting with the caps barely changed the coefficients or the held-out log-loss.

### Model
- One multinomial logit per origin state, with staying put as the reference outcome. Standard errors are clustered by loan.
- Fitted by L-BFGS, then Newton from that solution; plain Newton from zero overflowed on the 90+ origin.
- **Destinations with fewer than 1,000 events in the fitting sample get a fixed share from the static matrix,** and the modeled destinations are scaled to fill the rest. Current → {60, 90+, Default}, 30 → {90+, Default}, and 60 → {Prepaid, Default} are fixed. 90+ models all six destinations.
- **Train/test split by loan:** loans whose random 7-digit id is divisible by 5 (20%) are held out. Training uses a 1-in-4 simple random sample of Current-origin rows (a deterministic hash of loan and month) and all rows for the other origins. Random sampling is not outcome-based, so the estimates stay unbiased.
- The static benchmark is fitted on all rows of the same training loans.

### Phase 3 results
*These are the original model's numbers (2005-08 vintages, no history terms). The revised model's are under "Model revision".*

- **Held-out log-loss improvement over the static chain:** Current 4.5%, 30DPD 2.1%, 60DPD 2.5%, 90+DPD 2.3%. McFadden R² is 0.02-0.045, which is typical for monthly transition models.
- **Cumulative default from first payment at 216 months, using actual macro history (logit vs actual):**
  - 2005: 5.9% vs 5.7%. 2006: 7.9% vs 8.1%. 2007: 8.4% vs 9.0%. 2008: 5.0% vs 4.3%.
  - The static chain gives 7.0% for every vintage.
  - 12-month default is 0.05-0.12% against 0.02-0.09% actual, while the static chain gives 0.27%, so the seasoning miss is fixed.
  - The logit reproduces the vintage ranking 2007 > 2006 > 2005 > 2008, which the static chain cannot.
- **The crisis vintages come out about 5% too low.** 2006-07 lifetime is 16.2% modelled against 17.1% actual, and this ratio sets the Phase 4 overlay (1.057).
- **Correction, 2026-12-18 (Phase 5).** Before this date, `covariates` used polars joins that do not keep row order (`maintain_order` defaults to none in polars 2). Inside `project`, loan *i*'s state vector was therefore multiplied by another loan's transition matrix.
  - This affected every projection: the Phase 3 curves, the overlay ratio (then 1.283) and the Phase 4 ECL. Fitting and row-level scoring were not affected, because each row carries its own covariates.
  - The earlier finding that crisis vintages were "20% too low" was mostly this bug.
  - The fix is `maintain_order="left"` on the order-sensitive joins in `logit.py`, `macro.py` and `scenarios.py`, plus a guard in `project` that raises if covariate rows ever come back out of order. The macro panel turned out identical after the fix.
- **Coefficients to flag:**
  - The *level* of unemployment has a negative sign for Current→30, while the *12-month change* is positive. Levels are confounded with the post-crisis period, when survivors were higher quality. The change terms behave as expected.
  - From 90+, LTV raises Default (+1.99 per 1.0 of LTV) and lowers Prepaid.
  - Credit score raises Default from 90+ (matching the Phase 2 inversion).
- **COVID:** the Current→30 spike in April 2020 (about 7% actual) is predicted at about 2.7%. Forbearance is not modeled; that is the later extension.

## Phase 4: stress test and ECL (`src/creditmc/scenarios.py`, `src/creditmc/ecl.py`, `run_phase4.py`)

### Scenarios
- **Source:** Federal Reserve 2026 final supervisory scenarios, downloaded to `data/raw/fed/` from https://www.federalreserve.gov/supervisionreg/files/:
  - `2026_Final_Supervisory_Baseline_Domestic.csv`
  - `2026_Final_Supervisory_Severely_Adverse_Domestic.csv`
  - `2026_Final_Historic_Domestic.csv`
- **Variables used:** unemployment rate, House Price Index, and mortgage rate.
- **The Fed HPI is a different index from FHFA.** Only its growth rates are used, applied to our FHFA levels.
- **Timing:**
  - Quarters run Q1 2026 to Q1 2029.
  - The jump-off quarter (2025 Q4, from the Historic file) is pinned to **December 2025**, so both scenarios start from identical values: unemployment 4.5, mortgage rate 6.2.
  - Other quarters sit at their mid-month. Monthly values are linearly interpolated (HPI in logs).
- **After the scenario:** a 24-month linear reversion.
  - Unemployment goes to the baseline's last value (4.2).
  - HPI growth goes to 3% a year.
  - The mortgage rate is held flat at its last scenario value.
- **Severely adverse:** national unemployment peaks at 10.0% (August 2027) and house prices fall 30% to the trough.

### National to state
- **Method:**
  - `beta` is an OLS of each state's 12-month unemployment change on the national change (FRED UNRATE).
  - `gamma` is the same regression for 12-month log HPI growth against the national FHFA index.
  - Both are fitted on 1990-2025.
- **Translation:** state unemployment = its December 2025 level + beta × (national change since jump-off), floored at 0.5. State HPI growth = gamma × (national growth − 3%) + 3%.
- **Range:** beta runs from 0.36 (NE) to 1.81 (NV), mean 0.87. In severely adverse, NV unemployment reaches about 15%.
- **Limit:** one beta per state ignores state-specific shocks. That is fine for a supervisory scenario, which is national by design.

### Portfolio
- Every sample loan in a transient state (Current/30/60/90+) at December 2025, across all six vintages: 25,526 loans, $2.41bn UPB.
- Of these, 20.7k come from 2012-13 and 4.8k from 2005-08.
- Remaining term comes from the performance file's remaining-months field, falling back to the original term, clipped to 1-480.

### PD, LGD, EAD
- **PD:**
  - Each loan starts one-hot in its December 2025 state and is projected monthly through the Phase 3 logit with the scenario's state macro, for 360 months.
  - Marginal PD is the monthly increase in the probability of Default, counted only while the loan is within its remaining term.
  - **PD under the 90+ definition** reruns the projection with 90+ made absorbing (first 90+ = default). Both definitions are reported.
- **LGD:**
  - Loss severity = actual loss / UPB at removal, for 2005-08 dispositions with a default zero-balance code (2, 3, 9, 15), a reported loss, and no repurchase. n = 12,464, mean 0.53.
  - It is capped to [0, 1.5] for fitting and predictions are clipped to [0, 1].
  - OLS on piecewise current LTV plus mortgage-insurance coverage, R² 0.07.
  - **MI confounds LGD vs LTV.** High-LTV loans carry MI, which pays part of the loss, so LTV alone looked flat (R² 0.005). With MI coverage in the model, severity rises with LTV (no MI: 49% at LTV ≤ 60 to 64% above 100) and MI lowers it (43% vs 57% on average).
  - LGD is evaluated each month at that month's projected current LTV, so a house price fall raises LGD.
- **EAD:** scheduled annuity balance from the current UPB, current rate and remaining term.
  - `shortcut: delinquent loans don't amortise, so EAD for 30-90+ loans is slightly understated; upgrade by carrying the balance flat while delinquent.`

### ECL
- **IFRS 9:**
  - Stage 1 = Current, with 12-month ECL.
  - Stage 2 = 30/60 DPD, with lifetime ECL.
  - Stage 3 = 90+ DPD, with lifetime ECL.
  - There is no SICR test beyond delinquency, since we have no origination-PD comparison at the loan level.
  - Cash flows are discounted monthly at the loan's current note rate (the effective interest rate proxy).
- **CECL:** lifetime, undiscounted, all loans.
- **No probability-weighting** of scenarios. Each is reported on its own, since IFRS 9 weighting needs bank-chosen weights.
- **Post-model overlay:** severely adverse PD is multiplied by the Phase 3 backtest ratio, actual / model lifetime default for the 2006-07 vintages = 1.283. This is computed in code from `reports/phase3/vintage_curves.csv` and reported alongside the model ECL, not instead of it.

### Phase 4 results ($2.41bn book)
*Original model. Revised numbers are under "Model revision".*

| | Baseline | Severely adverse | SA + overlay |
|---|---|---|---|
| 12-month PD (disposition) | 0.15% | 0.17% | 0.17% |
| 12-month PD (first 90+) | 1.9% | 3.2% | 3.2% |
| Lifetime PD (disposition) | 1.7% | 2.6% | 2.8% |
| Lifetime PD (first 90+) | 14.2% | 17.9% | 17.9% |
| IFRS 9 ECL | $1.9m (0.08%) | $2.5m (0.10%) | $2.7m (0.11%) |
| CECL lifetime | $11.2m (0.47%) | $20.3m (0.84%) | $21.5m (0.89%) |

Figures as of the 2026-12-18 order fix; the overlay is now ×1.057.

- **The stress shows up in 90+ and lifetime, not in 12-month disposition PD.** Disposition lags first 90+ by about 14 months (median, Phase 1), so most stressed defaults land after month 12. Stage 1 12-month ECL therefore barely moves; Stage 2 migration (not modelled as a staging change here) would carry the impact in practice.
- **Stage 3 (144 loans, $15m) holds 43% of baseline IFRS 9 ECL** ($0.80m of $1.86m).
- **The 2005-08 survivors are riskier per dollar** than 2012-13: baseline lifetime PD 2.8% vs 1.5%.
- **Backtest, January-June 2026, baseline vs actual loan shares:**
  - Delinquency is projected too high: 30DPD 1.22% against 1.08% actual, and 90+ 0.70% against 0.55%.
  - **Prepayment is still about 2× too low:** 2.6% projected against 5.9% actual, cumulative by June, even with the cap. The training-era floor bucket prepaid about 0.55% a month; this book prepays about 1% a month, likely home sales rather than refinancing.
  - Because loans survive longer, lifetime PD and CECL are somewhat **overstated**. Phase 5 confirms that the overstatement is large for post-crisis vintages, which are 84% of this book.

## Phase 5: validation (`src/creditmc/validation.py`, `run_phase5.py`)
*This section records the first validation, of the original model, which led to the revision. `run_phase5.py` now runs the revised validation described under "Model revision".*

### Method
- **Holdout:** the 2012-13 vintages, never seen in fitting. They are scored under the actual macro history through June 2026.
- **Same sampling as Phase 3:** 1-in-4 Current-origin rows (random, not outcome-based) and all delinquent-origin rows.
- **COVID:** every log-loss and year table is also shown excluding March 2020 to December 2021. Forbearance isn't modelled.
- **Vintage curves:** run on a random 20% of holdout loans (about 10k per vintage) for the models, against actuals for all holdout loans. The horizon is 144 months, which every on-time loan reaches by mid-2026.
- **Discrimination:** loans Current at each January from 2014 to 2025. The target is reaching 90+ or Default within 12 months; prepaid loans are non-events. The score is the model's projected 12-month probability, with 90+ made absorbing.
- **Calibration ratio:** actual / predicted, with a 95% Wilson interval on the actual rate. Segments with fewer than 20 events are hidden in the chart but kept in the CSV.
- **Markov test:** time in state (dummies for 2-3, 4-6, 7-12 and 13+ months; the base is 1) plus `prior_90` (was 90+ before the origin month), added to the logit for the 30, 60 and 90+ origins.
  - The test is a joint Wald test with loan-clustered covariance, plus held-out log-loss on the 2005-08 test loans.
  - A reporting gap starts a new run when counting time in state.
- **GBM:** `HistGradientBoostingClassifier`, one per origin.
  - Same covariates (the design matrix without the constant), same training rows and same split as the logit.
  - Settings: up to 400 trees, 31 leaves, at least 200 rows per leaf, L2 = 1, early stopping on a random 10% of rows.
  - It models every destination directly; the logit uses fixed shares for rare ones.
  - Rows are sorted before fitting, because the early-stopping split depends on row order.
  - `shortcut: the early-stopping split is by row, not by loan, so it leaks slightly; split by loan if the GBM is ever used for decisions.`

### Results
- **Out-of-time log-loss improvement over the static chain:** Current 9.2%, 30DPD 5.9%, 60DPD 3.2%, 90+ 4.4%.
  - This is larger than in-time (2-4%), because the static matrix is fitted on crisis-era data.
  - **The GBM is no better than the logit:** it beats the logit only for Current (9.6% vs 9.2%) and is worse for every delinquent origin. The logit gives up essentially nothing for its interpretability.
- **Discrimination (12-month first 90+ from Current):** pooled AUC 0.80 for the logit and 0.79 for the GBM (Gini 0.60). By snapshot, the logit runs from 0.83 in 2014 to about 0.70 in 2022-25.
  - Later snapshots are survivors with only 56-93 events each, so the intervals are wide.
  - The logit beats the GBM in most later years.
- **Calibration, monthly rates on 2012-13:**
  - **Current→30 is over-predicted by about 37%** (actual/predicted 0.63). The miss is worst in 2012-16 (about 0.45) and close to 1 from 2022.
    - Cause: post-crisis underwriting was tighter on things the model can't see, such as documentation and verified income. The covariates only see credit score, DTI and LTV.
    - The model deliberately has no vintage effect.
  - **Current→Prepaid** is too high in 2012-16 (0.4-0.75) and too low from 2022 (1.4-2.3). The low-incentive buckets confirm the Phase 4 problem: for incentive below −2pp the ratio is 1.65.
    - The training data has no period of rates rising from historic lows, so the model learns neither the burn-out of early refinancing nor today's prepayment from home sales.
    - The GBM goes the other way from 2023 (0.6-0.7). Neither model holds up outside the training range.
  - **30→Current** is about 10% under-predicted by the logit and well calibrated for the GBM.
  - **90+→Default** is over-predicted (0.63). Post-crisis servicing (modifications, longer foreclosure timelines) slows disposition; 2022 is the extreme case after the foreclosure moratoria.
- **Vintage curves at 12 years (logit / GBM / actual / static):**
  - Default, 2012: 1.86% / 1.05% / 0.75% / 6.4%. 2013: 1.76% / 1.03% / 0.61% / 6.4%.
  - First 90+, 2012: 5.8% / 3.8% / 3.3% / 16.1%. 2013: 5.9% / 4.2% / 3.7% / 16.1%.
  - Prepaid, 2012: 77% / 78% / 76%. The model is too fast early and the curves converge late.
  - **The logit over-states post-crisis lifetime default by about 2.5× (disposition) and 1.6-1.7× (first 90+).** The static chain is off by 8×.
- **Markov assumption: rejected.** Wald p < 1e-300 for every delinquent origin. Adding history improves held-out log-loss by 5.6% (30DPD), 3.9% (60DPD) and 5.6% (90+), as much as the macro variables added over the static chain.
  - The longer a loan sits in 30DPD, the less likely it is to cure. The cure rate falls from 42% after 1 month to 7% after 13+ months, and the odds ratio for 13+ months is 0.07.
  - From 90+, cures fall and defaults rise with time in state, which is the foreclosure pipeline.
  - A prior 90+ episode raises re-default.

### What this means for Phase 4 (not acted on; for discussion)
- **Baseline ECL on the 2012-13 part of the book (84% of UPB) is likely overstated** by roughly 1.5-2.5×. The causes are Current→30 over-prediction and 90+→Default over-prediction, partly offset by prepayment being too slow.
- **The crisis-vintage overlay of ×1.06 points the other way, and is small.**
- **Candidate fixes, if wanted:**
  1. Add time in state and `prior_90` to the delinquent-origin models. This is a semi-Markov extension, and the Markov test supports it.
  2. Refit on 2005-08 plus 2012-13, keeping a later vintage as holdout. This would teach the model post-crisis underwriting and the low-rate prepayment regime.
  3. A turnover floor for prepayment.
- These are modelling changes. They need a decision before they are made.

## Model revision (after Phase 5; decided 2026-12-18/19)

Phase 5 rejected the Markov assumption and found the post-crisis loans badly calibrated. Three changes were approved and made, then Phases 3-5 were rerun.

### What changed
1. **Semi-Markov history terms** (`panel.history`, `logit.HISTORY`).
   - Delinquent origins get time-in-state dummies (2-3, 4-6, 7-12, 13+ months; base 1) and `prior_90` (was 90+ before the origin month). Current gets `prior_90` only.
   - **Projection runs on an expanded state space** (`logit.project`, 82 states): Current × prior flag, each of 30/60/90+ × months in state 1-13+ × prior flag, plus Prepaid and Default. Results collapse back to the six reporting states. Jump-off books start from each loan's actual months in state and prior flag.
2. **Refit on all six vintages using months up to December 2019,** with a `post_crisis` dummy (vintage ≥ 2009).
   - The holdout is now calendar time: January 2022 to June 2026, after the fitting window and after COVID forbearance. The 20% loan holdout is kept for in-time checks.
   - The dummy is a fixed effect, not a vintage effect per year: it carries the underwriting change the covariates can't see.
3. **Prepayment fixes,** because the refit still missed 2022+ prepayment by 2-3.5× (the trigger was 25%):
   - **Age cap lowered to 96 months** (from 146, the new window's 99th percentile). Post-crisis loans reach at most 96 months by December 2019. Older ages were seen only in 2005-08 loans that had survived the crisis without refinancing, and the burnout slope learned from them was being applied to 2012-13 loans aged 9-14 years. In 2022+, every Current row is past 60 months and 74% are past 120.
   - **Turnover floor on Current → Prepaid** for loans older than 5 years: 0.81% a month. It is measured in Phase 3 on training rows only, as the prepay rate of seasoned, out-of-the-money Current loans in 2015-19 (`logit.turnover_rate`). The floor stands for home sales, which happen whatever the rate incentive. The mass comes from staying Current, and the GBM benchmark is left unfloored.
   - `shortcut: the floor is one national rate; segment it by LTV or region if prepayment matters more than default.`

### Before and after
| | Original | + history, refit | + age cap | + turnover floor (final) |
|---|---|---|---|---|
| 2022+ Current→Prepaid, actual/predicted | 1.4-2.3 (2012-13 only) | 2.0-3.5 | 1.8-2.4 | **0.93-1.25** (overall 1.07) |
| 2022+ Current→30DPD, actual/predicted | ~1 | 1.4-1.8 | 1.4-1.8 | 1.4-1.8 |
| Jan 2022 book, cumulative prepaid at Jun 2026 (actual 37.2%) | – | 16.6% | 20.2% | **36.1%** |
| Out-of-time log-loss gain vs static, Current | 9.2%* | −0.5% | 0.7% | 3.4% |
| Pooled AUC, 12-month first 90+ | 0.80* | 0.79 | 0.79 | 0.79 |
| Baseline lifetime PD (disposition / first 90+) | 1.7% / 14.2% | 0.86% / 7.9% | 0.80% / 7.3% | **0.63% / 5.4%** |
| IFRS 9 ECL: baseline / SA / SA + overlay | $1.9m / 2.5m / 2.7m | $1.9m / 2.9m / 3.1m | $1.9m / 2.9m / 3.1m | **$1.8m / 2.9m / 3.1m** |
| CECL: baseline / SA / SA + overlay | $11.2m / 20.3m / 21.5m | $6.0m / 13.5m / 14.5m | $5.7m / 13.1m / 14.1m | **$4.9m / 11.9m / 12.8m** |

\* Original numbers are on the 2012-13 vintage holdout over 2012-26, so they are not the same test as the later columns (all loans, 2022-26).

### Revised results (final model)
- **History terms:** joint Wald p ≈ 0 for every origin (df 2, 15, 15, 25). Within the fitting window, held-out log-loss improves on the static chain by 6.8% (Current), 8.0% (30), 6.1% (60) and 7.7% (90+), against 2-4.5% for the original model.
- **Vintage curves, cumulative default (logit vs actual):**
  - At 216 months: 2005 5.4% vs 5.7%, 2006 7.7% vs 8.1%, 2007 8.2% vs 9.0%, 2008 5.0% vs 4.3%.
  - At 144 months: 2012 1.1% vs 0.75%, 2013 1.0% vs 0.61%. The original model gave 1.86% vs 0.75% for 2012, so the post-crisis overstatement went from 2.5× to about 1.5×.
  - The 2006-07 actual/model ratio sets the overlay, now ×1.079.
- **Out of time (2022-26):**
  - Log-loss beats the static chain for every origin (Current 3.4%, 30 10.2%, 60 5.8%, 90+ 10.1%). Out of time the logit edges the GBM for Current, 30 and 90+, and the GBM wins for 60DPD. In time the GBM is slightly better everywhere (0.1-1.8%).
  - Pooled AUC is 0.79 (GBM 0.78). The predicted 12-month first-90+ rate is 0.37% against 0.41% actual. The GBM predicts 0.79%.
- **Phase 4 (final):**
  - 12-month PD (disposition): 0.12% baseline, 0.14% SA, 0.15% SA + overlay. 12-month first 90+: 1.5%, 2.4% and 2.4%.
  - Stage 3 now holds 70% of baseline IFRS 9 ECL ($1.30m of $1.84m), up from 43%: once a loan has sat in 90+ for months, the history terms raise its default rate.
  - Baseline lifetime PD is 1.8% for the 2005-08 survivors and 0.41% for 2012-13.
  - Backtest at June 2026: 30DPD 0.77% vs 1.08% actual, 90+ 0.49% vs 0.55%, cumulative prepaid 4.9% vs 5.9%. The original model gave 1.22%, 0.70% and 2.6%.

### Known weaknesses that remain
- **Current → 30DPD is underpredicted by about 1.6× in 2022+** (the original model overpredicted it on 2012-13). In the January 2022 backtest, the 30 and 60 shares come out about half of actual. In aggregate the GBM is close (0.75), so something the logit's functional form misses is changing, not missing data. Likely causes: `post_crisis` lowers the odds of Current→30 by about 40% (odds ratio 0.59), calibrated on 2012-19 when post-crisis loans were young and the economy strong, and the deeply negative refinance incentive pushes the same way. Neither was tested.
- **90+ → Default is overpredicted** (actual/predicted 0.62), because post-crisis servicing is slow. This offsets part of the delinquency miss in lifetime PD: cumulative default in the backtest is 0.59% projected against 0.45% actual.
- **Lifetime ECL is therefore not clearly biased in one direction.** Fewer loans enter delinquency than in reality, but more of those that do go on to default.
- The floor and the age cap are judgement calls justified by the holdout, so the holdout no longer judges them independently: 2022-26 was used to decide *that* prepayment needed fixing, though not to set the floor's value.

### Operational note
- FRED began returning 403 to scripted requests on 2026-12-19. Every series that exists was already cached. Series FRED doesn't have (GUUR, GUSTHPI, PRSTHPI, VIUR, VISTHPI) are now cached as `.missing` markers, so reruns make no network calls. The rebuilt macro panel was checked identical to the previous one.
