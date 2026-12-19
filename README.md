# Mortgage losses under a Fed stress test: lifetime loss more than doubles, and delinquency has a memory

A macro-conditioned roll-rate model of 300,000 Freddie Mac mortgages, built from the raw loan files through to IFRS 9 and CECL expected credit loss under the Federal Reserve's 2026 scenarios.
**[Read the paper (PDF, 15 pp.)](paper/paper.pdf)** · [Code](src/creditmc/) · [Decision log](ASSUMPTIONS.md) · [Validation reports](reports/)

**Bottom line:** Under the Fed's 2026 severely adverse scenario, expected lifetime loss on a $2.4bn mortgage book rises from **$4.9m to $11.9m** (0.20% to 0.49% of balance). The 12-month IFRS 9 allowance rises much less, from $1.8m to $2.9m, because loans reach default about 14 months after they first go 90 days late. To get there I had to drop the standard Markov assumption: how long a loan has already been late changes its next move six-fold.

<img src="paper/figures/F5_ecl_by_stage.png" width="760" alt="Bar charts of expected credit loss by IFRS 9 stage under baseline, severely adverse and severely adverse plus overlay. Stage 1 lifetime (CECL) loss roughly triples under stress; under IFRS 9, loans already 90+ days late hold most of the allowance.">

*Severe stress roughly triples lifetime loss on loans that are current today (right), while the 12-month IFRS 9 allowance (left) is dominated by the few loans already 90+ days late.*

## Key findings

- **Stress hits lifetime loss, not 12-month loss.** Lifetime (CECL) loss rises 2.4×. The 12-month probability of default barely moves (0.12% to 0.14%), but the 12-month probability of a first 90-day delinquency rises from 1.5% to 2.4%. The stress shows up as delinquency first and default later.
- **Delinquency has a memory.** A loan 30 days late for one month returns to current 44% of the time the next month; one that has been 30 days late for a year or more returns 7% of the time. A Wald test rejects the Markov model for every state (p < 0.001), and adding this history improves out-of-sample accuracy (log-loss) by 6–8% over a static transition matrix.
- **The economy explains the crisis vintages, without vintage dummies.** The model reproduces 18-year cumulative default for the 2005–2008 vintages to within 0.8 percentage points. Out of time (2022–26) it ranks loans with an AUC of 0.79 and predicts a 0.37% one-year serious-delinquency rate against 0.41% actual.

## Why it matters

IFRS 9 (used by Canadian banks under OSFI) and CECL (US) require loan-loss allowances that look forward over a loan's life and respond to economic scenarios. Most retail mortgage models roll loans month by month through delinquency states and assume only today's state matters. This project shows that the assumption does not hold. It also shows that the gap between 12-month and lifetime loss under stress is driven by how quickly delinquent loans reach default, which is the part of the model most sensitive to servicing practice.

## What I did

- **Built the pipeline from raw loan files**: 21.3 million loan-months across six origination years. I read the field layout from Freddie Mac's official spreadsheet and transcribed every "not available" code with its user-guide page, rather than hard-coding column positions.
- **Defined default at foreclosure (REO acquisition) rather than at the final property sale**, because the borrower can no longer cure at that point. This moves 7,853 of 14,296 defaults earlier. I also report every result under the regulatory "first 90 days late" definition.
- **Left out vintage dummies on purpose**, so unemployment, house prices, rates and loan characteristics must explain why 2007 loans defaulted at twice the rate of 2008 loans.
- **Tested the Markov assumption and replaced it** with time-in-state and prior-delinquency terms, projected on an 82-state expanded chain so the history is tracked exactly.
- **Turned the Fed's national scenarios into state paths** by regressing each state's unemployment and house prices on the national series (Nevada moves 1.8× the national change in unemployment, Nebraska 0.4×).
- **Computed PD × LGD × EAD** with IFRS 9 staging and CECL. Along the way I found that mortgage insurance hides the link between loan-to-value and loss severity unless the model controls for it.
- **Validated out of time against a gradient-boosted benchmark** and kept the logit, which did as well while staying interpretable.

## Data

- **Loans**: [Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset), sample files. That is 50,000 random loans per origination year for 2005–2008 and 2012–2013, followed monthly to June 2026. The data are free but need registration and cannot be redistributed, so they are not in this repository.
- **Economy**: state unemployment and FHFA house price indexes from FRED (committed), and the 30-year mortgage rate (Freddie Mac's survey, copyrighted, so you download it yourself).
- **Scenarios**: Federal Reserve 2026 supervisory baseline and severely adverse scenarios (committed).

See [`data/README.md`](data/README.md) for exactly what to download and where to put it.

## Approach

**In plain English:** each month every loan is current, 30, 60 or 90+ days late, paid off, or defaulted. For each starting state I estimate how likely each next state is, given the borrower's credit score, how much equity they have at today's house prices, whether refinancing would save them money, local unemployment, and how long they have already been late. Chaining these monthly steps under a recession scenario gives each loan's probability of default at any horizon. Multiplying by the expected loss if it defaults and by the balance gives the expected credit loss.

**Technically:** one multinomial logit per origin state (staying is the reference), fitted on loan-months to December 2019 with loan-clustered standard errors. The covariates are piecewise-linear age, current LTV and refinance incentive, state unemployment level and 12-month change, 12-month HPI growth, FICO, DTI, purpose, occupancy and a post-crisis dummy, plus time-in-state dummies and a prior-90+ flag. Rare destinations get fixed shares from the static matrix. Age is capped and refinance incentive floored at the edge of the training data, and a 0.81% monthly turnover floor applies to seasoned prepayment. LGD is OLS on piecewise current LTV and mortgage-insurance coverage. ECL is discounted at the note rate for IFRS 9 and undiscounted lifetime for CECL. The equations are in the [paper](paper/paper.pdf), §3.

## Results

| December 2025 book: 25,526 loans, $2.41bn | Baseline | Severely adverse | Severely adverse + overlay |
|---|---:|---:|---:|
| 12-month probability of first 90+ days late | 1.5% | 2.4% | 2.4% |
| Lifetime probability of default | 0.63% | 1.36% | 1.47% |
| IFRS 9 expected credit loss | $1.84m | $2.85m | $3.08m |
| CECL lifetime expected credit loss | $4.86m (0.20%) | $11.85m (0.49%) | $12.79m (0.53%) |

The overlay scales default probabilities by 1.079, the model's shortfall on the 2006–07 crisis vintages. Full tables are in the paper (Tables 1–5) and the CSVs in [`reports/`](reports/).

## What could be wrong (and what I checked)

- **Two out-of-time biases that offset each other.** From 2022 to 2026 the model under-predicts the flow from current to 30 days late by 1.65× and over-predicts the flow from 90+ days late to default (actual ÷ predicted 0.62), because post-crisis servicing and foreclosure moratoria slowed disposition. For the January 2022 book, projected cumulative default is 0.59% against 0.45% actual; a static chain projects 3.1%. If disposition speeds up again, lifetime loss here is understated.
- **The prepayment fixes were chosen after seeing the 2022–26 window**, so that window is not an independent test of them. The floor's value (0.81% a month) is measured on 2015–19 data only.
- **I caught a silent bug in my own projections.** A data-frame join that does not preserve row order meant each loan was being projected with another loan's transition probabilities. It made the crisis-vintage miss look like 20% instead of 5%. I fixed the join and added a guard that stops the projection if rows ever come back out of order.
- **Not modelled:** COVID forbearance (2020–21 is excluded from the out-of-time window rather than explained), the stop in amortisation while a loan is delinquent (EAD slightly understated), and a significant-increase-in-credit-risk test for staging (staging uses delinquency only). The loss-severity model has an R² of 0.07.
- **Scope:** this is Freddie Mac's random sample of conforming fixed-rate loans, not a bank's portfolio.

## Decisions and dead ends

- **The first model failed out of time.** It was fitted on the crisis vintages only and had no history terms. It overstated post-crisis lifetime default 2.5× and projected 16.6% cumulative prepayment for the January 2022 book against 37.2% actual: it had learned "old loans that haven't refinanced never will" from crisis survivors. I evaluated **four specifications** on the 2022–26 window, in this order: refit on all vintages to 2019 with history terms (default overstatement down to about 1.5×), age capped at 96 months (prepayment 20.2%), and a turnover floor (36.1%).
- **Uncapped covariates extrapolated badly.** In December 2025, 82% of the book carried a rate more than a point below the market, and the loans project out to 30+ years of age, both far outside the training data. Uncapped, the model predicted almost no prepayment, and lifetime 90+ probability for the 2012–13 loans came out at 21%, against 3.6% that have been 90+ days late so far. So no covariate is now allowed outside its training range.
- **A gradient-boosted model was not better out of time**, so the interpretable logit stays as the main model and the GBM is the benchmark.
- **Every judgement call is logged** with its reason and the code location in [`ASSUMPTIONS.md`](ASSUMPTIONS.md).

## Reproduce

Python 3.12, about 10–15 minutes on a laptop (phases 3–5 take 2–4 minutes each).

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

Put the Freddie Mac sample zips and `MORTGAGE30US.csv` where [`data/README.md`](data/README.md) says, then run the phases in order:

```bash
for p in 1 2 3 4 5; do .venv/bin/python run_phase$p.py; done
```

Rebuild the paper's figures, tables and PDF (needs a TeX install):

```bash
.venv/bin/python paper/make_figures.py && .venv/bin/python paper/make_tables.py && (cd paper && latexmk -pdf paper.tex)
```

Run the tests (22 checks on state assignment, the chain algebra, the logit projection, ECL and validation metrics):

```bash
.venv/bin/python -m pytest -q
```

## Repository map

```
run_phase1.py … run_phase5.py   one entry point per stage: data → static chain → macro logit → stress & ECL → validation
src/creditmc/                   the library: panel building, chain, logit, macro, scenarios, ECL, validation
tests/                          pytest checks for each module
schema/                         Freddie Mac field layout with "not available" codes and user-guide pages
reports/phaseN/                 every stage's summary, CSV tables and diagnostic charts
paper/                          paper.tex, paper.pdf, and the scripts that build its figures and tables from reports/
data/                           inputs (see data/README.md); licensed files are not committed
ASSUMPTIONS.md                  decision log: every modelling choice, why, and where it lives in the code
```

## AI use

I wrote the analysis code with AI assistance (Claude, Anthropic) and reviewed it. The research design, modelling decisions, the choices recorded in the decision log, and the interpretation are mine.

---

Hardik Puri · Code: [MIT licence](LICENSE) · Paper text and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Cite this repository](CITATION.cff)
