"""Turns results/ into the report's figures and results/summary.json (every number quoted in the text)."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from battery import Site, tariff, schedule
from common import load_demand, RESULTS, FIGURES, MATLAB

BLUE, ORANGE, AQUA, INK, INK2, GRID, GRAY = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e7e7e7", "#b4b4b4"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "lines.linewidth": 2,
                     "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})
SVRN = "SVR (our interior point)"


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)


ST = json.load(open(RESULTS / "study.json"))
FJ = {z: json.load(open(RESULTS / f"forecast_zone{z}.json")) for z in (1, 2, 3)}
F = {z: pd.read_csv(RESULTS / f"forecast_zone{z}.csv", parse_dates=["TIMESTAMP"], index_col="TIMESTAMP") for z in (1, 2, 3)}
acc = pd.concat([pd.DataFrame(FJ[z]["rows"]) for z in FJ])
T = json.load(open(RESULTS / "timing_python.json"))
S = {}

# 1 pipeline
fig, ax = plt.subplots(figsize=(12.5, 2.3)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 20)
for i, (a, b) in enumerate([("Weather forecast", "ECMWF, 22 features"), ("SVR", "convex QP"), ("PV forecast", "24 hourly values"),
                            ("Battery schedule", "linear program"), ("Actual bill", "settled on measured PV")]):
    x = i*20.6; c = BLUE if i in (1, 3) else "#f3f3f3"; tc = "white" if i in (1, 3) else INK
    ax.add_patch(plt.matplotlib.patches.FancyBboxPatch((x + .5, 4), 16, 12, boxstyle="round,pad=0,rounding_size=1", fc=c, ec="none"))
    ax.text(x + 8.5, 11.5, a, ha="center", va="center", color=tc, weight="bold", fontsize=11.5)
    ax.text(x + 8.5, 7.5, b, ha="center", va="center", color=tc, fontsize=9)
    if i < 4: ax.annotate("", (x + 20.7, 10), (x + 16.9, 10), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.5))
save(fig, "fig1_pipeline")

# 2 forecast week
# the five consecutive days whose daily energy changes most, so the figure shows mixed weather
de = F[1]["actual"].resample("D").sum(); i0 = int(de.diff().abs().rolling(4).sum().shift(-4).argmax())
w = F[1][de.index[i0]:de.index[i0] + pd.Timedelta(hours=119)]; S["fig2_start"] = str(de.index[i0].date())
fig, ax = plt.subplots(figsize=(9, 3.2)); h = np.arange(len(w))
ax.plot(h, w["Persistence"], color=GRAY, lw=1.6, label="Persistence (yesterday)")
ax.plot(h, w["actual"], color=INK, label="Measured"); ax.plot(h, w[SVRN], color=BLUE, label="SVR forecast")
ax.set_xticks(np.arange(12, len(w), 24), [d.strftime("%a %d %b") for d in w.index[12::24]]); ax.set_ylabel("PV output (share of capacity)")
ax.set_ylim(0); ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.16)); save(fig, "fig2_forecast_days")

# 3 monthly RMSE against Abuella & Chowdhury (2016), Table I, fixed parameters
pub = [.0872, .0827, .0751, .0743, .0670, .0583, .0557, .0739, .0817, .0644, .0553]           # Jul 2013 - May 2014
months = pd.period_range("2013-07", "2014-05", freq="M")
mon = {z: [float(np.sqrt(((F[z][SVRN] - F[z]["actual"])[F[z].index.to_period("M") == m]**2).mean())) for m in months] for z in F}
fig, ax = plt.subplots(figsize=(9, 3.2)); x = np.arange(11)
ax.plot(x, pub, color=ORANGE, marker="o", ms=6, label="Abuella & Chowdhury SVR (published)")
ax.plot(x, mon[1], color=BLUE, marker="o", ms=6, label="Our SVR, site 1")
ax.set_xticks(x, [m.strftime("%b %Y" if m.month in (1, 7) else "%b") for m in months]); ax.set_ylim(0, .11); ax.set_ylabel("Monthly RMSE")
ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(0, 1.16)); save(fig, "fig3_monthly_rmse")
S["monthly"] = dict(published_mean=float(np.mean(pub)), **{f"ours_site{z}": float(np.mean(v)) for z, v in mon.items()}, site1=mon[1])

# 4 solver time and convergence
t = pd.DataFrame(T["svr"]); M = MATLAB / "results" / "timing_matlab_svr.csv"
ml = pd.read_csv(M if M.exists() else RESULTS / "timing_matlab_svr.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(wspace=.28, width_ratios=[1.35, 1]))
for name, q, c, ls in [("SMO (LIBSVM)", t[t.solver == "SMO (LIBSVM)"], AQUA, "-"), ("Our interior point", t[t.solver == "Our interior point"], BLUE, "-"),
                       ("quadprog interior point", ml[ml.solver == "quadprog interior point"], BLUE, "--"),
                       ("SciPy SQP", t[t.solver.str.startswith("SQP")], ORANGE, "-"), ("fmincon SQP", ml[ml.solver == "fmincon SQP"], ORANGE, "--")]:
    a.loglog(q.n, q.seconds, color=c, ls=ls, marker="o", ms=5, label=name)
a.set_xticks([50, 100, 200, 400, 800, 1600, 3200], [50, 100, 200, 400, 800, "1600", "3200"]); a.minorticks_off()
a.set_xlabel("Training points n"); a.set_ylabel("Seconds"); a.set_title("Training time"); a.legend(fontsize=9, loc="lower right", handlelength=4, bbox_to_anchor=(1.02, 0))
a.set_ylim(2e-6, 30)
hh = np.array(FJ[1]["svr"]["history"]); b.semilogy(hh[:, 0], hh[:, 3], color=BLUE, marker="o", ms=5)
b.set_xlabel("Iteration"); b.set_xticks(range(0, 14, 2)); b.set_title("Complementarity gap μ, n = %d" % FJ[1]["svr"]["n_train"]); save(fig, "fig4_solvers")

# 5 one day
s, (p, fd) = Site(), tariff(); day = "2014-01-15"; q = F[1].loc[day]
L = load_demand(q.index)*s.load_kw; r = schedule(L, q[SVRN].to_numpy()*s.pv_kw, p, fd, s, "ipm"); hr = np.arange(24)
fig, ax = plt.subplots(3, 1, figsize=(9, 6), sharex=True, gridspec_kw=dict(hspace=.42, height_ratios=[1.3, 1.2, 1]))
ax[0].plot(hr, q[SVRN]*s.pv_kw, color=BLUE, label="PV forecast"); ax[0].plot(hr, q["actual"]*s.pv_kw, color=INK, lw=1.4, ls=":", label="PV measured")
ax[0].plot(hr, L, color=ORANGE, label="Load"); ax[0].legend(ncol=3, fontsize=9, loc="upper left"); ax[0].set_title("Power (kW)"); ax[0].set_ylim(0, 10.5)
ax[1].bar(hr, r["c"], color=BLUE, width=.8, label="Charge"); ax[1].bar(hr, -r["d"], color=ORANGE, width=.8, label="Discharge")
ax[1].axhline(0, color="#c2c2c2", lw=1); ax[1].legend(ncol=2, fontsize=9, loc="upper left"); ax[1].set_title("Planned battery power (kW)")
ax[2].plot(np.arange(-1, 24), np.r_[s.e0, r["e"]], color=BLUE); ax[2].set_ylim(0, 11); ax[2].set_title("Stored energy (kWh)"); ax[2].set_xlabel("Hour of day")
for k in ax:
    k.axvspan(14.5, 20.5, color="#f3f3f3", zorder=0); k.set_xticks(range(0, 24, 3)); k.set_xlim(-1.2, 23.6)
ax[0].text(17.5, 9.6, "peak price", ha="center", color=INK2, fontsize=9); save(fig, "fig5_day")

# 6 yearly bill, mean of three sites, centred against corner plans
PL = {k: pd.DataFrame({z: ST[k][z]["plans"] for z in ST[k]}) for k in ST}; mean = {k: v.mean(axis=1) for k, v in PL.items()}
order = ["No battery", "Physical", "Persistence", "Linear regression", "Greedy rule", "SVR", "Random forest", "SVR, re-planned hourly", "Perfect forecast"]
fig, ax = plt.subplots(figsize=(9, 5)); single = ("No battery", "Greedy rule", "Perfect forecast")
for i, k in enumerate(order):
    if k in single:
        ax.barh(i, mean["centred"][k], color="#8a8a8a", height=.42); ax.text(mean["centred"][k] + 15, i, f"${mean['centred'][k]:,.0f}", va="center", fontsize=10)
    else:
        for y, kind, c in ((i + .2, "centred", BLUE), (i - .2, "corner", ORANGE)):
            ax.barh(y, mean[kind][k], color=c, height=.36, label={"centred": "Centred plan (our interior point)", "corner": "Corner plan (simplex)"}[kind] if k == "SVR" else None)
            ax.text(mean[kind][k] + 15, y, f"${mean[kind][k]:,.0f}", va="center", fontsize=9)
ax.set_yticks(range(len(order)), [{"Greedy rule": "Greedy rule (no forecast)", "Physical": "Physical (PVWatts-style)"}.get(k, k) for k in order])
ax.grid(axis="y", visible=False); ax.set_xlim(0, 2250); ax.set_xlabel("Yearly electricity bill, mean of three sites ($)"); ax.legend(loc="upper right", bbox_to_anchor=(1, .84), fontsize=9)
save(fig, "fig6_yearly_bill")

# 7 forecast error -> cost
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw=dict(wspace=.25)); C = ST["centred"]
for z, c in (("1", BLUE), ("2", ORANGE), ("3", AQUA)):
    q = pd.DataFrame(C[z]["scale"]); a.plot(q.rmse, q.cost - q.cost[0], color=c, marker="o", ms=5, label=f"Site {z}")
B = {k: sum(pd.DataFrame(ST[k][z]["bias"]).set_index("factor").cost for z in ST[k])/3 for k in ST}; B = {k: v - v[1.0] for k, v in B.items()}
for k, c, n in (("centred", BLUE, "Centred plan"), ("corner", ORANGE, "Corner plan")):
    b.plot(100*(B[k].index - 1), B[k], color=c, marker="o", ms=5, label=n)
a.set_xlabel("Forecast RMSE (share of capacity)"); a.set_ylabel("Extra cost against perfect forecast ($/yr)"); a.set_title("SVR error scaled up and down")
b.set_xlabel("Constant forecast bias (%)"); b.set_title("Always too low or too high, mean of sites"); a.legend(); b.legend()
for k in (a, b): k.set_ylim(0, 380)
save(fig, "fig7_error_cost")

S["accuracy_mean"] = acc.groupby("model")[["RMSE_all", "MAE_all", "R2_day"]].mean().round(4).to_dict("index")
S["bill"] = {k: v.round(1).to_dict("index") for k, v in PL.items()}
nb, pf = PL["centred"].loc["No battery"], PL["centred"].loc["Perfect forecast"]
S["saving_pct"] = {k: (100*(nb - v)/nb).mean(axis=1).round(1).to_dict() for k, v in PL.items()}
S["share_of_possible"] = {k: (100*(nb - v)/(nb - pf)).mean(axis=1).round(1).to_dict() for k, v in PL.items()}
S["per_0.01_rmse"] = {k: {z: round((ST[k][z]["scale"][2]["cost"] - ST[k][z]["scale"][0]["cost"])/ST[k][z]["scale"][2]["rmse"]/100, 1) for z in ST[k]} for k in ST}
S["bias"] = {k: v.round(1).to_dict() for k, v in B.items()}
S["shrink"] = {k: {z: {q["factor"]: round(q["cost"], 1) for q in ST[k][z]["shrink"]} for z in ST[k]} for k in ST}
S["sens"] = {k: {n: pd.DataFrame([ST[k][z][n] for z in ST[k]]).drop(columns="case").mean().round(0).to_dict() for n in ("sens1", "sens2", "sens3", "sens4")} for k in ST}
short = {"Persistence": "Persistence", "Physical (PVWatts)": "Physical", "Linear regression": "Linear regression", "Random forest": "Random forest", SVRN: "SVR"}
r = [(q.RMSE_all, PL[k][str(q.zone)][short[q.model]] - pf[str(q.zone)], k) for k in ST for q in acc.itertuples() if q.model in short]
S["corr_rmse_extra_cost"] = {k: round(float(np.corrcoef([x[0] for x in r if x[2] == k], [x[1] for x in r if x[2] == k])[0, 1]), 2) for k in ST}
json.dump(S, open(RESULTS / "summary.json", "w"), indent=1); print(json.dumps({k: v for k, v in S.items() if k not in ("monthly",)}))