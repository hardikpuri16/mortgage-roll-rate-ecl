"""Draw the paper's figures from the pipeline's report CSVs (no model rerun needed).
Usage: .venv/bin/python paper/make_figures.py   -> paper/figures/F*.pdf (paper) and F*.png (README)."""
import subprocess
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP, OUT = ROOT / "reports", ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
matplotlib.use("Agg")
plt.style.use(ROOT / "paper" / "paper.mplstyle")
lm = subprocess.run(["kpsewhich", "lmroman10-regular.otf"], capture_output=True, text=True).stdout.strip()
if lm:  # chart text in the paper's body font (Latin Modern) when TeX is installed
    matplotlib.font_manager.fontManager.addfont(lm)
    plt.rcParams["font.serif"] = ["Latin Modern Roman"]
NAVY, TEAL, ORANGE, GREY = "#00008B", "#1B9E77", "#FF7F0E", "#7F7F7F"


def pct(v, d=1):
    return f"{100 * v:.{d}f}%".replace("-", "−")


def end_labels(ax, items, gap_pt=11):
    """Label line ends in the line's colour, pushed at least gap_pt points apart."""
    ax.autoscale_view()
    to_pt = lambda y: ax.transData.transform((0, y))[1] * 72 / ax.figure.dpi
    to_y = lambda p: ax.transData.inverted().transform((0, p * ax.figure.dpi / 72))[1]
    prev = None
    for x, y, text, color in sorted(items, key=lambda t: t[1]):
        if prev is not None and to_pt(y) - to_pt(prev) < gap_pt:
            y = to_y(to_pt(prev) + gap_pt)
        prev = y
        ax.annotate(text, (x, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, color=color)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


# F1: Fed 2026 supervisory scenarios, national unemployment and house prices (quarterly, from the jump-off)
fed = ROOT / "data" / "raw" / "fed"
hist = pd.read_csv(fed / "2026_Final_Historic_Domestic.csv")
jump = hist[hist["Date"] == "2025 Q4"].iloc[0]
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.9), layout="constrained")
for name, ls, color in [("Baseline", "--", TEAL), ("Severely_Adverse", "-", NAVY)]:
    s = pd.read_csv(fed / f"2026_Final_Supervisory_{name}_Domestic.csv")
    q = ["2025 Q4"] + list(s["Date"])
    x = range(len(q))
    ur = [jump["Unemployment rate"]] + list(s["Unemployment rate"])
    hpi = [100.0] + list(100 * s["House Price Index (Level)"] / jump["House Price Index (Level)"])
    label = name.replace("_", " ").replace("Adverse", "adverse")
    a.plot(x, ur, ls, color=color, label=label)
    b.plot(x, hpi, ls, color=color, label=label)
for ax in (a, b):
    ticks = [i for i, v in enumerate(q) if v.endswith("Q1")]
    ax.set_xticks(ticks, [q[i][:4] for i in ticks])
a.set_ylabel("Unemployment rate (%)")
b.set_ylabel("House prices (2025 Q4 = 100)")
fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncol=2)
save(fig, "F1_scenarios")

# F2: in-sample cumulative default at 18 years by vintage: actual vs macro logit vs static chain
vc = pd.read_csv(REP / "phase3" / "vintage_curves.csv")
end = vc[(vc.h == vc.h.max()) & vc.vintage.between(2005, 2008)].sort_values("vintage")
fig, ax = plt.subplots(figsize=(5.5, 3.2))
xs = range(len(end))
ax.plot(xs, 100 * end.actual, "o", color="black", ms=6, label="Actual")
ax.plot(xs, 100 * end.logit, "D", color=NAVY, ms=5, label="Macro-conditioned model")
ax.plot(xs, 100 * end.static, "_", color=GREY, ms=14, mew=2, label="Static Markov chain")
ax.set_xticks(list(xs), end.vintage.astype(str))
ax.set_xlim(-0.5, len(end) - 0.5)
ax.set_ylim(0, 10)
ax.set_xlabel("Origination year (vintage)")
ax.set_ylabel(f"Cumulative default at {vc.h.max() // 12} years (%)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
save(fig, "F3_vintage_fit")

# F3: next-month rates by months already spent in the state (fitting window): the Markov property fails
md = pd.read_csv(REP / "phase5" / "markov_by_duration.csv")
order = ["1", "2-3", "4-6", "7-12", "13+"]
md["k"] = md.dur_bucket.map({b: i for i, b in enumerate(order)})
md = md.sort_values("k")
fig, ax = plt.subplots(figsize=(5.5, 3.4))
items = []
for origin, dest, ls, color, name in [("30DPD", "Current", "-", NAVY, "30 days late: cure"),
                                      ("60DPD", "Current", "--", TEAL, "60 days late: cure"),
                                      ("90+DPD", "Default", ":", ORANGE, "90+ days late: default")]:
    d = md[md.prev_state == origin]
    y = 100 * d[dest]
    ax.plot(d.k, y, ls, marker="o", color=color)
    items.append((d.k.iloc[-1], y.iloc[-1], name, color))
end_labels(ax, items)
ax.set_xticks(range(len(order)), [o.replace("-", "–") for o in order])
ax.set_xlim(-0.2, len(order) + 1.3)
ax.spines["bottom"].set_bounds(0, len(order) - 1)
ax.set_xlabel("Months already spent in the delinquency state")
ax.set_ylabel("Next-month transition rate (%)")
save(fig, "F2_duration")

# F4: out of time: the January 2022 book projected with actual macro to June 2026 (after the Dec 2019 fit window)
jb = pd.read_csv(REP / "phase5" / "jumpoff_backtest.csv")
jb["grp"] = jb.state.map({"30DPD": "Delinquent", "60DPD": "Delinquent", "90+DPD": "Delinquent",
                          "Prepaid": "Prepaid", "Default": "Default"})
jb = jb.dropna(subset=["grp"]).groupby(["grp", "h"])[["actual", "logit", "gbm", "static"]].sum().reset_index()
fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.7), layout="constrained")
for ax, grp, ylab in zip(axes, ["Delinquent", "Prepaid", "Default"],
                         ["Share 30+ days late (%)", "Share prepaid (%)", "Share defaulted (%)"]):
    d = jb[jb.grp == grp]
    for col, ls, color, name in [("static", "-", "#BFBFBF", "Static chain"), ("gbm", ":", TEAL, "GBM"),
                                 ("logit", "--", NAVY, "Logit (this paper)"), ("actual", "-", "black", "Actual")]:
        ax.plot(d.h / 12, 100 * d[col], ls, color=color, marker="o", label=name)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("Years after Jan 2022")
    ax.set_ylabel(ylab)
    ax.set_ylim(bottom=0)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
save(fig, "F4_out_of_time")

# F5 (headline): ECL by IFRS 9 stage under each scenario, IFRS 9 and CECL
st = pd.read_csv(REP / "phase4" / "ecl_by_stage.csv")
scen = [("Baseline", TEAL), ("Severely adverse", NAVY), ("Severely adverse + overlay", "#7F7FC5")]
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8), layout="constrained")
w = 0.27
for ax, col, lab in [(axes[0], "ecl_ifrs9_m", "IFRS 9 ECL ($ millions)"),
                     (axes[1], "ecl_cecl_m", "CECL lifetime ECL ($ millions)")]:
    for i, (s, color) in enumerate(scen):
        d = st[st.scenario == s].sort_values("stage")
        ax.bar(d.stage + (i - 1) * w, d[col], w, color=color, label=s)
    ax.set_xticks([1, 2, 3], ["Stage 1", "Stage 2", "Stage 3"])
    ax.set_ylabel(lab)
    ax.margins(y=0.12)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
save(fig, "F5_ecl_by_stage")

# self-check: every figure written in both formats
missing = [f"{n}.{e}" for n in ["F1_scenarios", "F3_vintage_fit", "F2_duration", "F4_out_of_time",
                                "F5_ecl_by_stage"] for e in ("pdf", "png") if not (OUT / f"{n}.{e}").exists()]
assert not missing, missing
print("figures written to", OUT)
