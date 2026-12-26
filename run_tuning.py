"""Stage 1a: choose C, epsilon, gamma by blocked cross-validation on the TRAINING period only (site 1)."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import numpy as np
from sklearn.svm import SVR
from common import load_zone, split, feature_names, RESULTS


def job(args):
    C, eps, gamma = args
    tr, _ = split(load_zone(1)); tr = tr[tr.daylight]
    X, y = tr[feature_names(tr)].to_numpy(), tr.POWER.to_numpy()
    # Folds are whole weeks, dealt out in turn, so every fold sees every season.
    week = ((tr.index - tr.index[0]).days // 7) % 4
    e = []
    for k in range(4):
        a, b = week != k, week == k
        m, s = X[a].mean(0), X[a].std(0)
        p = SVR(C=C, epsilon=eps, gamma=gamma, cache_size=500).fit((X[a] - m)/s, y[a]).predict((X[b] - m)/s)
        e.append(np.mean((np.clip(p, 0, 1) - y[b])**2))
    return dict(C=C, eps=eps, gamma=gamma, cv_rmse=float(np.sqrt(np.mean(e))))


if __name__ == "__main__":
    grid = list(product([0.1, 0.3, 1.0, 3.0], [0.02, 0.05], [0.003, 0.01, 0.03, 0.1]))
    with ProcessPoolExecutor(8) as ex:
        out = sorted(ex.map(job, grid), key=lambda r: r["cv_rmse"])
    json.dump(out, open(RESULTS / "tuning.json", "w"), indent=1)
    for r in out[:6] + out[-2:]:
        print(r)
