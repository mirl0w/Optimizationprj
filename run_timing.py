"""Solver benchmark: SVR dual (several sizes) and battery LP (30 days). Run alone, nothing else busy.
Also writes the same problems to ../matlab/data so that run_benchmarks.m solves identical ones."""
import json, time
import numpy as np
import pandas as pd
from sklearn.svm import SVR as SkSVR
from battery import Site, tariff, schedule
from common import load_zone, split, feature_names, load_demand, RESULTS, MATLAB
from svr import rbf, solve_ipm, solve_sqp, dual_objective

B = MATLAB / "data" if MATLAB.exists() else RESULTS / "bench"; B.mkdir(exist_ok=True)
C, eps, g = 0.3, 0.02, 0.03
tr, _ = split(load_zone(1)); tr = tr[tr.daylight]; f = feature_names(tr)
idx = np.random.default_rng(0).permutation(len(tr))[:3200]
X = tr[f].to_numpy()[idx]; y = tr.POWER.to_numpy()[idx]; X = (X - X.mean(0))/X.std(0)
np.savetxt(B / "svr_X.csv", X, delimiter=","); np.savetxt(B / "svr_y.csv", y, delimiter=",")


def best_of(fn, reps):
    t = []
    for _ in range(reps):
        a = time.perf_counter(); r = fn(); t.append(time.perf_counter() - a)
    return float(np.median(t)), r


rows = []
for n in (50, 100, 200, 400, 800, 1600, 3200):
    K, yn = rbf(X[:n], X[:n], g), y[:n]; reps = 5 if n <= 800 else 3
    t, (a, s, b, i) = best_of(lambda: solve_ipm(K, yn, C, eps, tol=1e-8), reps)
    rows.append(dict(solver="Our interior point", n=n, seconds=t, obj=dual_objective(K, yn, eps, a, s), it=i["iterations"]))
    if n <= 200:
        t, (a, s, b, i) = best_of(lambda: solve_sqp(K, yn, C, eps), 1 if n == 200 else 3)
        rows.append(dict(solver="SQP (SciPy SLSQP)", n=n, seconds=t, obj=dual_objective(K, yn, eps, a, s), it=i["iterations"]))
    t, m = best_of(lambda: SkSVR(kernel="precomputed", C=C, epsilon=eps, tol=1e-6).fit(K, yn), reps)
    be = np.zeros(n); be[m.support_] = m.dual_coef_[0]
    rows.append(dict(solver="SMO (LIBSVM)", n=n, seconds=t, obj=dual_objective(K, yn, eps, np.maximum(be, 0), np.maximum(-be, 0)), it=int(np.max(m.n_iter_))))
print(pd.DataFrame(rows).to_string())

s = Site(); p, fd = tariff()
F = pd.read_csv(RESULTS / "forecast_zone1.csv", parse_dates=["TIMESTAMP"], index_col="TIMESTAMP")
d = np.arange(0, 360, 12)
L = (load_demand(F.index)*s.load_kw).reshape(-1, 24)[d]; V = (F["SVR (our interior point)"].to_numpy()*s.pv_kw).reshape(-1, 24)[d]
np.savetxt(B / "lp_load.csv", L, delimiter=","); np.savetxt(B / "lp_pv.csv", V, delimiter=",")
lp = []
for name, m in (("Our simplex", "simplex"), ("Our interior point", "ipm"), ("HiGHS dual simplex", "highs-ds"), ("HiGHS interior point", "highs-ipm")):
    schedule(L[0], V[0], p, fd, s, m)
    q = [best_of(lambda: schedule(L[i], V[i], p, fd, s, m), 3) for i in range(30)]
    lp.append(dict(solver=name, ms=1000*float(np.median([x[0] for x in q])), total=sum(x[1]["cost"] for x in q), it=float(np.mean([x[1]["iterations"] for x in q]))))
print(pd.DataFrame(lp).to_string())
json.dump(dict(svr=rows, lp=lp), open(RESULTS / "timing_python.json", "w"), indent=1)
