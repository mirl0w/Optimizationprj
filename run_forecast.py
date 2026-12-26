"""Stage 1b: train every forecaster on Apr 2012 - Jun 2013, test on Jul 2013 - Jun 2014.
Usage: python run_forecast.py <zone>     (one process per zone)"""
import json, sys, time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR as SkSVR
from common import load_zone, split, feature_names, metrics, RESULTS
from svr import SVR

zone = int(sys.argv[1])
best = json.load(open(RESULTS / "tuning.json"))[0]
d = load_zone(zone); tr, te = split(d); trd, ted = tr[tr.daylight], te[te.daylight]
f = feature_names(d)
X, y, Xt = trd[f].to_numpy(), trd.POWER.to_numpy(), ted[f].to_numpy()
mu, sd = X.mean(0), X.std(0)
Z, Zt = (X - mu)/sd, (Xt - mu)/sd
pred, sec = {}, {}

pred["Persistence"] = ted.persistence.to_numpy(); sec["Persistence"] = 0.0


def physical(q):
    """PVWatts-style: P = k*G*(1 + g*(Tcell - 25)), Tcell = Tair + 0.03*G, G averaged over the hour's two stamps."""
    G = (q.ghi + q.ghi_next).to_numpy()/2
    return G/1000*(1 - 0.004*(q.temp_K.to_numpy() - 273.15 + 0.03*G - 25))
q = physical(trd)
k = (q @ y)/(q @ q)                                     # single gain, least squares
pred["Physical (PVWatts)"] = k*physical(ted); sec["Physical (PVWatts)"] = 0.0

t = time.perf_counter()
w = np.linalg.lstsq(np.c_[np.ones(len(Z)), Z], y, rcond=None)[0]
pred["Linear regression"] = np.c_[np.ones(len(Zt)), Zt] @ w; sec["Linear regression"] = time.perf_counter() - t

t = time.perf_counter()
pred["Random forest"] = RandomForestRegressor(300, min_samples_leaf=3, max_features=0.5, n_jobs=4,
                                              random_state=0).fit(X, y).predict(Xt)
sec["Random forest"] = time.perf_counter() - t

t = time.perf_counter()
m = SVR(best["C"], best["eps"], best["gamma"]).fit(X, y)
sec["SVR (our interior point)"] = time.perf_counter() - t
pred["SVR (our interior point)"] = m.predict(Xt)

t = time.perf_counter()
sk = SkSVR(C=best["C"], epsilon=best["eps"], gamma=best["gamma"], cache_size=1000, tol=1e-4).fit(Z, y)
sec["SVR (LIBSVM)"] = time.perf_counter() - t
pred["SVR (LIBSVM)"] = sk.predict(Zt)

rows, full = [], pd.DataFrame({"actual": te.POWER}, index=te.index)
for name, p in pred.items():
    col = pd.Series(0.0, index=te.index); col[ted.index] = np.clip(p, 0, 1)   # night = 0
    full[name] = col
    june = te.index >= "2014-06-01"
    rows.append(dict(zone=zone, model=name, seconds=sec[name],
                     **{f"{a}_all": v for a, v in metrics(te.POWER, col).items()},
                     **{f"{a}_day": v for a, v in metrics(ted.POWER, col[ted.index]).items()},
                     RMSE_june14=metrics(te.POWER[june], col[june])["RMSE"],
                     MAE_june14=metrics(te.POWER[june], col[june])["MAE"]))
full.to_csv(RESULTS / f"forecast_zone{zone}.csv")
info = dict(n_train=len(y), n_test_day=len(ted), n_test_all=len(te), n_features=len(f), iterations=m.info["iterations"],
            support_vectors=len(m.beta), libsvm_support=len(sk.support_), history=m.info["history"],
            max_gap_libsvm=float(np.abs(pred["SVR (our interior point)"] - pred["SVR (LIBSVM)"]).max()), **best)
json.dump(dict(rows=rows, svr=info), open(RESULTS / f"forecast_zone{zone}.json", "w"), indent=1)
print(pd.DataFrame(rows)[["model", "RMSE_all", "MAE_all", "RMSE_day", "R2_day", "bias_day", "RMSE_june14", "MAE_june14", "seconds"]].round(4).to_string())
print({k: v for k, v in info.items() if k != "history"})
