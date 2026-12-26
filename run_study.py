"""Stage 2: schedule the battery for every test day with every forecast, then settle at the measured PV.

The daily LP usually has many optimal plans with the same planned cost. Two solvers are compared:
  centred = our interior-point method, which ends near the centre of the optimal set
  corner  = HiGHS dual simplex, which returns a vertex of it
Usage: python run_study.py      (all sites and both plan types, 10 processes)"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
import json, os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from battery import Site, tariff, schedule, realised_cost, greedy
from common import load_demand, RESULTS

METHOD = {"centred": "ipm", "corner": "highs-ds"}
MODELS = {"Persistence": "Persistence", "Physical (PVWatts)": "Physical", "Linear regression": "Linear regression",
          "Random forest": "Random forest", "SVR (our interior point)": "SVR"}
site, (price, feed) = Site(), tariff()


def job(a):
    zone, kind, part = a; m = METHOD[kind]
    F = pd.read_csv(RESULTS / f"forecast_zone{zone}.csv", parse_dates=["TIMESTAMP"], index_col="TIMESTAMP")
    L = (load_demand(F.index)*site.load_kw).reshape(-1, 24); days = len(L)
    assert days == 365 and not np.isnan(L).any()
    V = {c: F[c].to_numpy().reshape(-1, 24)*site.pv_kw for c in F.columns}
    act, svr = V["actual"], V["SVR (our interior point)"]

    def year(pv, s=site, p=price, f=feed):
        c = 0.0
        for i in range(days):
            r = schedule(L[i], pv[i], p, f, s, m)
            c += realised_cost(L[i], act[i], p, f, r["c"] - r["d"])
        return c

    def year_greedy(s=site, p=price, f=feed):
        e, c = s.e0, 0.0
        for i in range(days):
            n, e = greedy(L[i], act[i], s, e); c += realised_cost(L[i], act[i], p, f, n)
        return c

    def no_battery(p=price, f=feed):
        return sum(realised_cost(L[i], act[i], p, f, np.zeros(24)) for i in range(days))

    if part == "plans":
        out = {"No battery": no_battery(), "Greedy rule": year_greedy(), "Perfect forecast": year(act)}
        out.update({short: year(V[c]) for c, short in MODELS.items()})
    elif part == "scale":      # forecast = actual + lam*(SVR - actual): the error keeps its real shape
        out = []
        for lam in (0, .5, 1, 1.5, 2):
            p = np.maximum(act + lam*(svr - act), 0)
            out.append(dict(lam=lam, rmse=float(np.sqrt(np.mean((p - act)**2))/site.pv_kw), cost=year(p)))
    elif part == "bias":       # the right shape, always too low or too high
        out = [dict(factor=k, cost=year(act*k)) for k in (.6, .7, .8, .9, 1, 1.1, 1.2, 1.3, 1.4)]
    elif part == "shrink":     # plan with a deliberately cautious SVR forecast
        out = [dict(factor=k, cost=year(svr*k)) for k in (.7, .75, .8, .85, .9, .95, 1)]
    elif part.startswith("sens"):
        flat = np.full(24, float(price.mean()))
        name, s, p, f = {"sens1": ("5 kWh battery", replace(site, E=5., P=2.5, e_min=.5, e0=.5), price, feed),
                         "sens2": ("20 kWh battery", replace(site, E=20., P=10., e_min=2., e0=2.), price, feed),
                         "sens3": ("Flat tariff", site, flat, feed),
                         "sens4": ("Feed-in $0.12/kWh", site, price, np.full(24, .12))}[part]
        nb = no_battery(p, f)
        out = dict(case=name, greedy=nb - year_greedy(s, p, f), svr=nb - year(svr, s, p, f), perfect=nb - year(act, s, p, f))
    else:                      # re-solve every hour: current PV measured, rest of the day from SVR
        half = range(0, 183) if part == "rolling1" else range(183, 365); out = 0.0
        for i in half:
            e, net = site.e0, np.zeros(24)
            for t in range(24):
                r = schedule(L[i, t:], np.r_[act[i, t], svr[i, t + 1:]], price[t:], feed[t:], site, m, e_start=e)
                net[t] = r["c"][0] - r["d"][0]; e = min(max(r["e"][0], site.e_min), site.E)
            out += realised_cost(L[i], act[i], price, feed, net)
    return a, out


if __name__ == "__main__":
    parts = ["rolling1", "rolling2", "bias", "shrink", "scale", "plans", "sens1", "sens2", "sens3", "sens4"]
    jobs = list(product((1, 2, 3), METHOD, parts)); jobs.sort(key=lambda j: (parts.index(j[2]), j[1]))
    res = {}
    with ProcessPoolExecutor(10) as ex:
        for (z, k, p), out in ex.map(job, jobs):
            res.setdefault(k, {}).setdefault(str(z), {})[p] = out
    for k in res:
        for z in res[k]:
            r = res[k][z]; r["plans"]["SVR, re-planned hourly"] = r.pop("rolling1") + r.pop("rolling2")
    json.dump(res, open(RESULTS / "study.json", "w"), indent=1)
    for k in res:
        print(k); print(pd.DataFrame({z: res[k][z]["plans"] for z in res[k]}).assign(mean=lambda d: d.mean(axis=1)).round(1).to_string())
