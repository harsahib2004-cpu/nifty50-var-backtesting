# Which VaR Model Survives Backtesting? NIFTY 50, 2017-2025

A like-for-like comparison of five one-day Value-at-Risk models on the NIFTY 50, tested out-of-sample on the same 2,207 trading days (19 Jan 2017 to 31 Dec 2025) at 95% and 99%.

**Paper:** [`paper/NIFTY50_VaR_Backtesting_Paper.pdf`](paper/NIFTY50_VaR_Backtesting_Paper.pdf) (LaTeX source: `paper/var_paper.tex`)

## Models
| # | Model | Idea |
|---|-------|------|
| 1 | Historical simulation (HS) | Empirical quantile of the last 500 returns |
| 2 | Normal variance-covariance | Window mean and std, normal quantile |
| 3 | EWMA (RiskMetrics, lambda = 0.94) | Fast-moving variance, normal quantile |
| 4 | GARCH(1,1)-t | Mean-reverting variance, Student-t innovations |
| 5 | Filtered historical simulation (FHS) | GARCH volatility x empirical standardised residuals |

## Backtests
Kupiec proportion-of-failures, Christoffersen independence and conditional coverage, Basel traffic light, and quantile (tick) loss.

## Headline results (decision on conditional coverage, 5% level)
| Model | 95% VaR | 99% VaR | Avg 99% VaR |
|-------|---------|---------|-------------|
| HS | Reject | Reject | 2.81% |
| Normal | Reject | Reject | 2.30% |
| EWMA | Pass | Reject | 2.09% |
| GARCH-t | Reject | Reject | 2.15% |
| **FHS** | **Pass** | **Pass** | 2.34% |

Full tables are in `results/backtest_summary.csv`. Caveats: one index, one window length, only about 22 expected exceptions at 99% (low test power), no Expected Shortfall. "Pass" means not rejected, not proven correct. See the paper's limitations section.

## Reproduce
```bash
pip install -r requirements.txt
cd code
python 01_data.py          # optional, the CSV is already in data/
python 02_var_models.py    # five rolling VaR models -> results/var_forecasts.csv
python 03_backtests.py     # tests -> results/backtest_summary.csv, quantile_loss.csv
python 04_figures.py       # figures/
```

## Structure
```
code/      scripts, run in numeric order
data/      NIFTY 50 closes and log returns, 2015-2025
results/   forecasts and backtest tables
figures/   charts used in the paper
paper/     LaTeX source and compiled PDF
```

## Author
Harsahib, B.A. (Hons.) Economics, SGGSCC, University of Delhi.
