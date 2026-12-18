# Turns the CSV results into LaTeX table rows (table_*.tex); these were pasted into paper/var_paper.tex
import pandas as pd
t = pd.read_csv("../results/backtest_summary.csv")
name = {"HS": "Historical Sim.", "Normal": "Normal (var-cov)", "EWMA": "EWMA ($\\lambda=0.94$)",
        "GARCH_t": "GARCH(1,1)-$t$", "FHS": "Filtered HS"}
for lv in ["95%", "99%"]:
    d = t[t.Level == lv]
    lines = []
    for _, r in d.iterrows():
        v = "\\textbf{Reject}" if r.Verdict == "REJECT" else "Pass"
        lines.append(f"{name[r.Model]} & {r.Exceptions} & {r['Rate_%']:.2f} & {r['AvgVaR_%']:.2f} & "
                     f"{r.p_pof:.3f} & {r.p_ind:.3f} & {r.p_cc:.3f} & {v} \\\\")
    open(f"../paper/table_{lv[:2]}.tex", "w").write("\n".join(lines) + "\n")
y = pd.read_csv("../results/exceptions_by_year_99.csv")
lines = [" & ".join(str(int(x)) for x in row) + " \\\\" for row in y[["Date", "HS", "Normal", "EWMA", "GARCH_t", "FHS", "days"]].values]
tot = y[["HS", "Normal", "EWMA", "GARCH_t", "FHS", "days"]].sum()
lines.append("\\midrule\nTotal & " + " & ".join(str(int(v)) for v in tot) + " \\\\")
open("../paper/table_year.tex", "w").write("\n".join(lines) + "\n")

ql = pd.read_csv("../results/quantile_loss.csv")
lines = [f"{name[r.Model]} & {r.QL_95_bp:.3f} & {r.QL_99_bp:.3f} \\\\" for _, r in ql.iterrows()]
open("../paper/table_ql.tex", "w").write("\n".join(lines) + "\n")
