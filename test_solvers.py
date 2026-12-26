"""Checks against hand-derived answers and against library solvers.  Run: python test_solvers.py"""
import numpy as np
from sklearn.svm import SVR as SkSVR
from svr import solve_ipm, solve_sqp, dual_objective, rbf
from battery import Site, tariff, schedule, realised_cost


def test_svr_two_points():
    # Points (0,0), (1,1), linear kernel, eps=0.1, C=10. By hand: w = 1-2eps = 0.8, b = eps = 0.1
    x, y = np.array([0., 1.]), np.array([0., 1.])
    for solver in (solve_ipm, solve_sqp):
        a, s, b, _ = solver(np.outer(x, x), y, 10.0, 0.1)
        assert abs((a - s) @ x - 0.8) < 1e-5 and abs(b - 0.1) < 1e-5, solver.__name__
    # C = 0.5 < 0.8, so both multipliers sit at the bound: w = C = 0.5
    a, s, b, _ = solve_ipm(np.outer(x, x), y, 0.5, 0.1)
    assert abs((a - s) @ x - 0.5) < 1e-5


def test_svr_against_libsvm():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 5)); y = np.sin(X[:, 0]) + 0.1*rng.normal(size=150)
    K = rbf(X, X, 0.2); C, eps = 2.0, 0.05
    a, s, b, _ = solve_ipm(K, y, C, eps)
    m = SkSVR(kernel="precomputed", C=C, epsilon=eps, tol=1e-8).fit(K, y)
    beta = np.zeros(150); beta[m.support_] = m.dual_coef_[0]
    ref = dual_objective(K, y, eps, np.maximum(beta, 0), np.maximum(-beta, 0))
    assert abs(dual_objective(K, y, eps, a, s) - ref) < 1e-6*abs(ref)
    assert np.abs(K @ (a - s) + b - m.predict(K)).max() < 1e-4
    a2, s2, _, _ = solve_sqp(K, y, C, eps)
    assert abs(dual_objective(K, y, eps, a2, s2) - ref) < 1e-4*abs(ref)


def test_battery_two_hours():
    # Load only in hour 2 (3 kW), prices 0.10 then 0.40, no PV. By hand: serve all of hour 2 from
    # the battery, d = 3, c = d/eta^2, cost = 0.10*3/0.9025
    s = Site(E=10, P=5, eta=0.95, e_min=0, e0=0)
    load, pv, p, f = np.array([0., 3.]), np.zeros(2), np.array([.10, .40]), np.zeros(2)
    for m in ("simplex", "ipm", "highs-ds", "highs-ipm"):
        r = schedule(load, pv, p, f, s, m)
        assert abs(r["cost"] - 0.10*3/0.9025) < 1e-6 and abs(r["d"][1] - 3) < 1e-5, m
        # prices closer together than the round-trip loss: the battery must stay idle
        assert abs(schedule(load, pv, np.array([.37, .40]), f, s, m)["cost"] - 1.2) < 1e-6, m
        # power limit binds: P = 2 charges 2 kWh, delivers 2*0.9025
        r = schedule(load, pv, p, f, Site(E=10, P=2, eta=.95, e_min=0, e0=0), m)
        assert abs(r["cost"] - (0.10*2 + 0.40*(3 - 2*0.9025))) < 1e-6, m


def test_battery_random_days():
    rng = np.random.default_rng(1); p, f = tariff(); s = Site()
    for _ in range(25):
        load = rng.uniform(.5, 4, 24)
        pv = 10*np.maximum(0, np.sin((np.arange(24) - 6)/12*np.pi))*rng.uniform(.1, 1, 24)
        ref = schedule(load, pv, p, f, s)
        assert abs(ref["cost"] - realised_cost(load, pv, p, f, ref["c"] - ref["d"])) < 1e-7
        assert np.minimum(ref["c"], ref["d"]).max() < 1e-7      # never charges and discharges at once
        for m in ("simplex", "ipm", "highs-ipm"):
            assert abs(schedule(load, pv, p, f, s, m)["cost"] - ref["cost"]) < 1e-6, m


def test_battery_every_real_day():
    """Every test day, site and three battery sizes: our interior point must converge to HiGHS's optimum
    with a feasible plan. (One such day once failed silently.)"""
    import pandas as pd
    from common import load_demand, RESULTS
    p, f = tariff(); worst = 0
    for z in (1, 2, 3):
        F = pd.read_csv(RESULTS / f"forecast_zone{z}.csv", parse_dates=["TIMESTAMP"], index_col="TIMESTAMP")
        L = (load_demand(F.index)*4).reshape(-1, 24)
        for i in range(365):
            s = (Site(), Site(E=5., P=2.5, e_min=.5, e0=.5), Site(E=20., P=10., e_min=2., e0=2.))[i % 3]
            for c in ("actual", "SVR (our interior point)"):
                pv = F[c].to_numpy()[24*i:24*i + 24]*10
                r = schedule(L[i], pv, p, f, s, "ipm"); ref = schedule(L[i], pv, p, f, s)["cost"]
                e = np.r_[s.e0, r["e"]]
                worst = max(worst, abs(r["cost"] - ref), np.abs(np.diff(e) - s.eta*r["c"] + r["d"]/s.eta).max(),
                            np.abs(r["imp"] - r["exp"] - r["c"] + r["d"] - L[i] + pv).max(), r["e"].max() - s.E, s.e_min - r["e"].min())
    assert worst < 1e-5, worst


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
