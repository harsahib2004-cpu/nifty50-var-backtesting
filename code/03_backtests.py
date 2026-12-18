# Backtest all five models: Kupiec (POF), Christoffersen (independence + joint), Basel traffic light
import numpy as np
import pandas as pd
from scipy.stats import chi2, binom
from scipy.special import xlogy

f = pd.read_csv("../results/var_forecasts.csv", index_col=0, parse_dates=True)
models = ["HS", "Normal", "EWMA", "GARCH_t", "FHS"]
levels = {"95": 0.05, "99": 0.01}

def kupiec(exc, p):
    T, x = len(exc), exc.sum()
    phat = x / T
    ll_model = xlogy(T - x, 1 - p) + xlogy(x, p)
    ll_data = xlogy(T - x, 1 - phat) + xlogy(x, phat)
    lr = -2 * (ll_model - ll_data)
    return lr, 1 - chi2.cdf(lr, 1)

def christoffersen(exc):
    e = exc.astype(int).values
    prev, curr = e[:-1], e[1:]
    n00 = np.sum((prev == 0) & (curr == 0)); n01 = np.sum((prev == 0) & (curr == 1))
    n10 = np.sum((prev == 1) & (curr == 0)); n11 = np.sum((prev == 1) & (curr == 1))
    pi01 = n01 / (n00 + n01)
    pi11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll_indep = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll_markov = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    lr = -2 * (ll_indep - ll_markov)
    return lr, 1 - chi2.cdf(lr, 1), pi01, pi11

def traffic_light(exc99):
    # Basel: count 99% exceptions in the last 250 days (green 0-4, yellow 5-9, red 10+)
    x = exc99.iloc[-250:].sum()
    return int(x), "Green" if x <= 4 else ("Yellow" if x <= 9 else "Red")

rows = []
for m in models:
    for lv, p in levels.items():
        var = f[f"{m}_{lv}"]
        exc = f["actual"] < -var                      # loss bigger than VaR
        lr_pof, p_pof = kupiec(exc, p)
        lr_ind, p_ind, pi01, pi11 = christoffersen(exc)
        lr_cc = lr_pof + lr_ind
        p_cc = 1 - chi2.cdf(lr_cc, 2)
        last250, zone = traffic_light(exc) if lv == "99" else ("", "")
        rows.append([m, lv + "%", len(exc), exc.sum(), round(exc.mean() * 100, 2), round(var.mean() * 100, 2),
                     round(lr_pof, 2), round(p_pof, 3), round(lr_ind, 2), round(p_ind, 3),
                     round(lr_cc, 2), round(p_cc, 3), round(pi01, 3), round(pi11, 3), last250, zone])
cols = ["Model", "Level", "T", "Exceptions", "Rate_%", "AvgVaR_%", "LR_pof", "p_pof", "LR_ind", "p_ind",
        "LR_cc", "p_cc", "P(exc|calm)", "P(exc|exc)", "Last250_exc", "Basel_zone"]
tab = pd.DataFrame(rows, columns=cols)
tab["Verdict"] = np.where(tab.p_cc < 0.05, "REJECT", "pass")   # decision on the joint (conditional coverage) test
tab.to_csv("../results/backtest_summary.csv", index=False)
print(tab.drop(columns=["T", "LR_pof", "LR_ind", "LR_cc"]).to_string(index=False))

# Sub-period robustness: exception counts by year at 99%
by_year = pd.DataFrame({m: (f["actual"] < -f[f"{m}_99"]).groupby(f.index.year).sum() for m in models})
by_year["days"] = f.groupby(f.index.year).size()
by_year.to_csv("../results/exceptions_by_year_99.csv")
print(by_year)

# Quantile (tick) loss: a second yardstick. Lower = better. q = -VaR is the forecast p-quantile of returns.
ql = []
for m in models:
    row = [m]
    for lv, p in levels.items():
        q = -f[f"{m}_{lv}"]
        loss = (p - (f["actual"] < q).astype(float)) * (f["actual"] - q)
        row.append(round(loss.mean() * 1e4, 3))       # in basis points of return
    ql.append(row)
ql = pd.DataFrame(ql, columns=["Model", "QL_95_bp", "QL_99_bp"])
ql.to_csv("../results/quantile_loss.csv", index=False)
print(ql)
