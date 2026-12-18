# Five rolling one-day VaR models on NIFTY 50. Every model uses the same 500-day window,
# so all five are tested on exactly the same days.
import numpy as np
import pandas as pd
from scipy.stats import norm, t
from arch import arch_model

df = pd.read_csv("../data/nifty50_returns.csv", index_col=0, parse_dates=True)
r = df["log_ret"].values
dates = df.index
W = 500            # window length
REFIT = 20         # re-estimate GARCH every 20 days (parameters held fixed in between)
LAMBDA = 0.94      # RiskMetrics decay factor
levels = {"95": 0.05, "99": 0.01}

n_test = len(r) - W
out = {}
for m in ["HS", "Normal", "EWMA", "GARCH_t", "FHS"]:
    for lv in levels:
        out[f"{m}_{lv}"] = np.full(n_test, np.nan)

# ---------- 1-3: HS, Normal, EWMA (one day at a time) ----------
for i in range(W, len(r)):
    past = r[i - W:i]
    k = i - W
    # Historical simulation: empirical quantile of the past window
    for lv, p in levels.items():
        out[f"HS_{lv}"][k] = -np.percentile(past, 100 * p)
    # Variance-covariance (normal): sample mean and std of the window
    mu, sd = past.mean(), past.std(ddof=1)
    for lv, p in levels.items():
        out[f"Normal_{lv}"][k] = -(mu + sd * norm.ppf(p))
    # EWMA: sigma2_t = lambda*sigma2_{t-1} + (1-lambda)*r_{t-1}^2, started at the window variance
    s2 = past[:50].var()
    for x in past:
        s2 = LAMBDA * s2 + (1 - LAMBDA) * x ** 2
    for lv, p in levels.items():
        out[f"EWMA_{lv}"][k] = -(np.sqrt(s2) * norm.ppf(p))

# ---------- 4-5: GARCH(1,1)-t and Filtered Historical Simulation ----------
for start in range(W, len(r), REFIT):
    window = r[start - W:start] * 100                       # in percent, helps the optimiser
    res = arch_model(window, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    mu, omega, alpha, beta, nu = (res.params["mu"], res.params["omega"], res.params["alpha[1]"],
                                  res.params["beta[1]"], res.params["nu"])
    # standardised residuals z_t = (r_t - mu) / sigma_t  -> used by FHS
    z = (window - mu) / res.conditional_volatility
    # last in-window variance and shock, then roll the recursion forward with fixed parameters
    s2 = res.conditional_volatility[-1] ** 2
    e = window[-1] - mu
    for i in range(start, min(start + REFIT, len(r))):
        s2 = omega + alpha * e ** 2 + beta * s2             # sigma2 for day i
        sd = np.sqrt(s2)
        k = i - W
        for lv, p in levels.items():
            q_t = t.ppf(p, nu) * np.sqrt((nu - 2) / nu)     # unit-variance Student-t quantile
            out[f"GARCH_t_{lv}"][k] = -(mu + sd * q_t) / 100
            out[f"FHS_{lv}"][k] = -(mu + sd * np.percentile(z, 100 * p)) / 100
        e = r[i] * 100 - mu                                 # today's realised shock for tomorrow

res_df = pd.DataFrame(out, index=dates[W:])
res_df["actual"] = r[W:]
res_df.to_csv("../results/var_forecasts.csv")
print(res_df.describe().T[["mean", "min", "max"]])
