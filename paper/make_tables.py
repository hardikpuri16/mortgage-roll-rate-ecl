"""Write the paper's LaTeX tables (booktabs, Style A) from the pipeline's report CSVs, so no number is typed by hand.
Usage: .venv/bin/python paper/make_tables.py   -> paper/tables/T*.tex"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP, OUT = ROOT / "reports", ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def num(v, d=0):
    """Thousands separators and a true minus sign."""
    s = f"{v:,.{d}f}"
    return s.replace("-", "$-$")


def pc(v, d=2):
    return num(100 * v, d)


def write(name, colspec, header, rows):
    body = "\n".join(r if r == "\\midrule" else r + r" \\" for r in rows)
    tex = f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
    (OUT / f"{name}.tex").write_text(tex)


# T1: sample by vintage
lv = pd.read_csv(REP / "phase1" / "loans_per_vintage.csv")
le = pd.read_csv(REP / "phase1" / "loan_endings_by_vintage.csv")
t = lv.merge(le, on="vintage")
rows = [f"{r.vintage} & {num(r.orig_loans)} & {num(r.loan_months)} & {pc(r.Prepaid / r.orig_loans, 1)} & "
        f"{pc(r.Default / r.orig_loans, 1)} & {pc((r.Censored_ZB16 + r.Censored_ZB96) / r.orig_loans, 1)} & "
        f"{pc(r.Active_at_cutoff / r.orig_loans, 1)}" for r in t.itertuples()]
rows.append("\\midrule")
tot = t.sum(numeric_only=True)
rows.append(f"All & {num(tot.orig_loans)} & {num(tot.loan_months)} & {pc(tot.Prepaid / tot.orig_loans, 1)} & "
            f"{pc(tot.Default / tot.orig_loans, 1)} & {pc((tot.Censored_ZB16 + tot.Censored_ZB96) / tot.orig_loans, 1)} & "
            f"{pc(tot.Active_at_cutoff / tot.orig_loans, 1)}")
write("T1_sample", "lrrrrrr",
      "Vintage & Loans & Loan-months & Prepaid (\\%) & Defaulted (\\%) & Censored (\\%) & Active (\\%)", rows)

# T2: log-loss against the static chain and the GBM, in time and out of time
ll = pd.read_csv(REP / "phase5" / "logloss.csv")
rows = []
for k, (sample, label) in enumerate( [("in time", "Panel A: in time (held-out 20\\% of loans, months to December 2019)"),
                      ("out of time", "Panel B: out of time (all loans, January 2022 to June 2026)")]):
    rows += ["\\midrule"] if k else []
    rows += [f"\\multicolumn{{6}}{{l}}{{\\textit{{{label}}}}}"]
    for r in ll[ll["sample"].str.startswith(sample)].itertuples():
        rows.append(f"\\quad {r.origin.replace('DPD', ' days late').replace('+ days', '+ days')} & {num(r.rows)} & "
                    f"{num(r.logloss_static, 4)} & {num(r.logloss_logit, 4)} & {pc(r.logit_vs_static, 1)} & "
                    f"{pc(r.gbm_vs_static, 1)}")
write("T2_logloss", "lrrrrr",
      "Origin state & Rows & \\multicolumn{2}{c}{Log-loss} & \\multicolumn{2}{c}{Gain over static (\\%)} \\\\\n"
      "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n & & Static & Logit & Logit & GBM", rows)

# T3: joint Wald test of the history terms and the in-time gain they bring
wd = pd.read_csv(REP / "phase3" / "history_terms_wald.csv")
fv = pd.read_csv(REP / "phase3" / "fit_vs_static.csv")
t = wd.merge(fv, on="origin")
rows = [f"{r.origin.replace('DPD', ' days late')} & {num(r.train_rows)} & {num(r.wald, 0)} & {r.df} & "
        f"$<$0.001" for r in t.itertuples()]
assert (t.p_value < 0.001).all()
write("T3_markov", "lrrrr", "Origin state & Fitting rows & Wald $\\chi^2$ & df & $p$", rows)

# T4: out-of-time calibration (actual / predicted) and discrimination
cal = pd.read_csv(REP / "phase5" / "calibration_by_segment.csv")
cal = cal[cal.dimension == "year"].assign(pl_=lambda d: d.pred_logit * d.n, pg=lambda d: d.pred_gbm * d.n)
g = cal.groupby("transition", sort=False)[["n", "events", "pl_", "pg"]].sum()
rows = ["\\multicolumn{5}{l}{\\textit{Panel A: calibration, monthly transition rates, 2022--26 (actual / predicted)}}"]
for tr, r in g.iterrows():
    act = r.events / r.n
    rows.append(f"\\quad {tr.replace('→', '$\\to$').replace('DPD', ' days late')} & {num(r.events)} & "
                f"{pc(act, 2)} & {num(act / (r.pl_ / r.n), 2)} & {num(act / (r.pg / r.n), 2)}")
dc = pd.read_csv(REP / "phase5" / "discrimination.csv")
rows.append("\\midrule")
rows.append("\\multicolumn{5}{l}{\\textit{Panel B: discrimination, 90+ days late within 12 months, loans current each January}}")
for snap in dc.snapshot.unique():
    lo, gb = (dc[(dc.snapshot == snap) & (dc.model == m)].iloc[0] for m in ("logit", "gbm"))
    rows.append(f"\\quad {snap[:4] if snap != 'pooled' else 'Pooled 2022--25'} & {num(lo.events)} & "
                f"{pc(lo.actual_rate, 2)} & {num(lo.auc, 2)} & {num(gb.auc, 2)}")
write("T4_validation", "lrrrr", " & Events & Actual rate (\\%) & Logit & GBM", rows)

# T5: PD, LGD and ECL by scenario
et = pd.read_csv(REP / "phase4" / "ecl_total.csv").set_index("scenario")
ev = pd.read_csv(REP / "phase4" / "ecl_by_vintage_group.csv")
sc = list(et.index)
line = lambda lab, f: f"{lab} & " + " & ".join(f(et.loc[s]) for s in sc)
rows = ["\\multicolumn{4}{l}{\\textit{Panel A: whole book}}",
        line("\\quad 12-month PD, default at disposition (\\%)", lambda r: pc(r.pd_12m)),
        line("\\quad Lifetime PD, default at disposition (\\%)", lambda r: pc(r.pd_life)),
        line("\\quad 12-month PD, first 90+ days late (\\%)", lambda r: pc(r.pd90_12m)),
        line("\\quad Lifetime PD, first 90+ days late (\\%)", lambda r: pc(r.pd90_life)),
        line("\\quad PD-weighted LGD (\\%)", lambda r: pc(r.lgd, 1)),
        line("\\quad IFRS 9 ECL (\\$ millions)", lambda r: num(r.ecl_ifrs9_m, 2)),
        line("\\quad IFRS 9 ECL (\\% of balance)", lambda r: pc(r.ifrs9_pct, 3)),
        line("\\quad CECL lifetime ECL (\\$ millions)", lambda r: num(r.ecl_cecl_m, 2)),
        line("\\quad CECL lifetime ECL (\\% of balance)", lambda r: pc(r.cecl_pct, 3)),
        "\\midrule",
        "\\multicolumn{4}{l}{\\textit{Panel B: CECL lifetime ECL by vintage group (\\% of balance)}}"]
for vg in ev.vintage_group.unique():
    d = ev[ev.vintage_group == vg].set_index("scenario")
    rows.append(f"\\quad {vg.replace('-', '--')} ({num(d.loans.iloc[0])} loans, \\${num(d.upb_m.iloc[0], 0)}m) & "
                + " & ".join(pc(d.loc[s, "cecl_pct"], 3) for s in sc))
write("T5_ecl", "lrrr", " & Baseline & Severely adverse & \\shortstack{Severely adverse\\\\+ overlay}", rows)

assert len(list(OUT.glob("T*.tex"))) == 5
print("tables written to", OUT)
