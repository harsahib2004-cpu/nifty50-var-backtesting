# Figures for the paper
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
df = pd.read_csv("../data/nifty50_returns.csv", index_col=0, parse_dates=True)
f = pd.read_csv("../results/var_forecasts.csv", index_col=0, parse_dates=True)
r = df["log_ret"]

# Fig 1: returns + volatility clustering
fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
ax[0].plot(r, lw=0.6, color="#33415c"); ax[0].set_ylabel("Daily log return")
ax[0].set_title("NIFTY 50 daily returns and 60-day rolling volatility (2015-2025)")
ax[1].plot(r.rolling(60).std() * np.sqrt(252) * 100, color="#c0392b", lw=1)
ax[1].set_ylabel("Annualised vol (%)")
plt.tight_layout(); plt.savefig("../figures/fig1_returns_vol.png", dpi=200); plt.close()

# Fig 2: QQ plot vs normal + histogram
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
stats.probplot(r, dist="norm", plot=ax[0]); ax[0].set_title("Normal Q-Q plot of returns")
ax[0].get_lines()[0].set_markersize(3)
ax[1].hist(r, bins=120, density=True, color="#8d99ae")
x = np.linspace(r.min(), r.max(), 400)
ax[1].plot(x, stats.norm.pdf(x, r.mean(), r.std()), color="#c0392b", label="Normal fit")
ax[1].set_xlim(-0.06, 0.06); ax[1].legend(); ax[1].set_title("Return distribution")
plt.tight_layout(); plt.savefig("../figures/fig2_fat_tails.png", dpi=200); plt.close()

# Fig 3: 99% VaR of every model vs returns
colors = {"HS": "#8d99ae", "Normal": "#e07a5f", "EWMA": "#3d405b", "GARCH_t": "#81b29a", "FHS": "#c0392b"}
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(f["actual"], color="lightgrey", lw=0.5, label="Return")
for m in ["HS", "EWMA", "FHS"]:
    ax.plot(-f[f"{m}_99"], color=colors[m], lw=1, label=f"-VaR99 {m}")
ax.set_ylim(-0.16, 0.09); ax.legend(ncol=4, fontsize=8, loc="lower right")
ax.set_title("99% one-day VaR: HS reacts slowly, EWMA/FHS adapt quickly")
plt.tight_layout(); plt.savefig("../figures/fig3_var_comparison.png", dpi=200); plt.close()

# Fig 4: 2020 zoom with exceptions for HS vs FHS
z = f.loc["2020-01-01":"2020-12-31"]
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(z["actual"], color="grey", lw=0.8, label="Return")
for m in ["HS", "FHS"]:
    ax.plot(-z[f"{m}_99"], color=colors[m], label=f"-VaR99 {m}")
    e = z["actual"] < -z[f"{m}_99"]
    ax.scatter(z.index[e], z["actual"][e], color=colors[m], s=25, zorder=3)
ax.legend(); ax.set_title("COVID-19 crash (2020): exceptions are the dots")
plt.tight_layout(); plt.savefig("../figures/fig4_covid_zoom.png", dpi=200); plt.close()

# Fig 5: exception rate vs target
t = pd.read_csv("../results/backtest_summary.csv")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for a, lv, tgt in zip(ax, ["95%", "99%"], [5, 1]):
    d = t[t.Level == lv]
    a.bar(d.Model, d["Rate_%"], color=[colors[m] for m in d.Model])
    a.axhline(tgt, color="black", ls="--", lw=1); a.set_title(f"Exception rate, {lv} VaR (target {tgt}%)")
plt.tight_layout(); plt.savefig("../figures/fig5_exception_rates.png", dpi=200); plt.close()
print("done")
