"""Battery scheduling as a linear program, with our own simplex and interior-point solvers.

Variables per hour t: imp (grid import), exp (export), c (charge), d (discharge), e (stored energy).
    min  sum  price*imp - feed_in*exp
    s.t. imp - exp - c + d = load - pv                  (energy balance)
         e_t - e_{t-1} - eta*c_t + d_t/eta = 0          (storage dynamics)
         0 <= c,d <= P,  e_min <= e <= E,  e_T = e_0,  imp, exp >= 0
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linprog


@dataclass
class Site:
    pv_kw: float = 10.0       # PV capacity
    load_kw: float = 4.0      # peak load
    E: float = 10.0           # battery capacity, kWh
    P: float = 5.0            # charge/discharge limit, kW
    eta: float = 0.95         # one-way efficiency
    e_min: float = 1.0        # minimum stored energy, kWh
    e0: float = 1.0           # stored energy at midnight, kWh


def tariff():
    """Assumed time-of-use tariff, $/kWh: (import price for 24 h, feed-in rate)."""
    p = np.full(24, 0.25)            # shoulder
    p[:7] = 0.15; p[22:] = 0.15      # off-peak 22:00-07:00
    p[15:21] = 0.40                  # peak 15:00-21:00
    return p, np.full(24, 0.05)


def build(load, pv, price, feed, s: Site, e_start=None):
    T = len(load); I = np.eye(T); Z = np.zeros((T, T))
    e_start = s.e0 if e_start is None else e_start
    c = np.concatenate([price, -feed, np.zeros(3*T)])
    A = np.vstack([np.hstack([I, -I, -I, I, Z]),
                   np.hstack([Z, Z, -s.eta*I, I/s.eta, I - np.eye(T, k=-1)])])
    b = np.concatenate([load - pv, np.zeros(T)]); b[T] = e_start
    lo = np.concatenate([np.zeros(4*T), np.full(T, s.e_min)])
    hi = np.concatenate([np.full(2*T, np.inf), np.full(2*T, s.P), np.full(T, s.E)])
    lo[-1] = hi[-1] = s.e0           # finish the day where it started
    return c, A, b, lo, hi


def standard_form(c, A, b, lo, hi):
    """Shift lower bounds to zero, drop fixed variables (an interior-point method needs an interior),
    and turn upper bounds into equalities with slacks. Also returns the indices of the free variables."""
    b2 = b - A @ lo; free = np.where(hi > lo)[0]
    c, A, lo, hi = c[free], A[:, free], lo[free], hi[free]
    ub = np.where(np.isfinite(hi))[0]; m, n = A.shape; k = len(ub)
    A2 = np.zeros((m + k, n + k)); A2[:m, :n] = A
    A2[m + np.arange(k), ub] = 1; A2[m + np.arange(k), n + np.arange(k)] = 1
    return np.concatenate([c, np.zeros(k)]), A2, np.concatenate([b2, (hi - lo)[ub]]), free


def simplex(c, A, b, tol=1e-9, max_iter=20000):
    """Two-phase tableau simplex for min c'x, Ax=b, x>=0.
    Dantzig's rule, switching to Bland's rule on degenerate stalls so it cannot cycle."""
    A, b = A.copy(), b.copy(); neg = b < 0; A[neg] *= -1; b[neg] *= -1
    m, n = A.shape
    T = np.hstack([A, np.eye(m), b[:, None]]); basis = np.arange(n, n + m); its = 0

    def run(cost, ncol):
        nonlocal its
        z = np.append(cost, 0.0) - cost[basis] @ T; stall = 0
        while True:
            cand = np.where(z[:ncol] < -tol)[0]
            if len(cand) == 0:
                return
            j = cand[0] if stall > 20 else cand[np.argmin(z[cand])]
            col = T[:, j]; pos = np.where(col > tol)[0]
            if len(pos) == 0:
                raise ValueError("unbounded")
            ratio = T[pos, -1]/col[pos]; r = ratio.min()
            ties = pos[ratio <= r + 1e-12]; i = ties[np.argmin(basis[ties])]
            stall = stall + 1 if r < 1e-12 else 0
            T[i] /= T[i, j]
            f = T[:, j].copy(); f[i] = 0
            T[:] -= np.outer(f, T[i]); z -= z[j]*T[i]
            basis[i] = j; its += 1
            if its > max_iter:
                raise RuntimeError("iteration limit")
    run(np.concatenate([np.zeros(n), np.ones(m)]), n + m)
    if T[basis >= n, -1].sum() > 1e-7:
        raise ValueError("infeasible")
    for i in np.where(basis >= n)[0]:                      # pivot artificials out
        j = np.where(np.abs(T[i, :n]) > 1e-7)[0]
        if len(j):
            T[i] /= T[i, j[0]]; f = T[:, j[0]].copy(); f[i] = 0
            T[:] -= np.outer(f, T[i]); basis[i] = j[0]
    T[:, n:n + m] = 0
    run(np.concatenate([c, np.zeros(m)]), n)
    x = np.zeros(n + m); x[basis] = T[:, -1]
    return x[:n], its


def interior_point(c, A, b, tol=1e-8, max_iter=100):
    """Mehrotra predictor-corrector for min c'x, Ax=b, x>=0 (normal equations)."""
    AAt = cho_factor(A @ A.T + 1e-12*np.eye(len(b)))
    x = A.T @ cho_solve(AAt, b); y = cho_solve(AAt, A @ c); s = c - A.T @ y
    x += max(-1.5*x.min(), 0); s += max(-1.5*s.min(), 0)
    xs = x @ s
    x += 0.5*xs/s.sum(); s += 0.5*xs/x.sum()
    best = (np.inf, x, 0)
    for it in range(max_iter):
        rp, rd, mu = b - A @ x, c - A.T @ y - s, x @ s/len(x)
        if np.abs(rp).max() < 1e-6*(1 + np.abs(b).max())/10 and max(np.abs(rd).max(), mu) < tol:
            return x, it
        err = max(np.abs(rp).max(), np.abs(rd).max(), mu)
        if err < best[0]:
            best = (err, x, it)
        elif it > best[2] + 5:                  # rounding stops further progress
            break
        d = x/s
        M = (A*d) @ A.T
        cf = cho_factor(M + np.diag(1e-13*np.diag(M)))

        def newton(rc):
            h = rp + A @ (d*rd - rc/s); dy = cho_solve(cf, h)
            dy += cho_solve(cf, h - M @ dy); ds = rd - A.T @ dy
            return rc/s - d*ds, dy, ds

        def step(v, dv):
            k = dv < 0
            return min(1.0, 0.995*np.min(-v[k]/dv[k])) if k.any() else 1.0
        dx, dy, ds = newton(-x*s)
        mu_a = (x + step(x, dx)*dx) @ (s + step(s, ds)*ds)/len(x)
        dx, dy, ds = newton((mu_a/mu)**3*mu - x*s - dx*ds)
        ap, ad = step(x, dx), step(s, ds)
        x = x + ap*dx; y = y + ad*dy; s = s + ad*ds
    if best[0] < 1e-5:
        return best[1], best[2]
    raise RuntimeError("interior point did not converge")


def schedule(load, pv, price, feed, s: Site, method="highs-ds", e_start=None):
    """Optimal plan for one horizon -> dict(cost, imp, exp, c, d, e, iterations)."""
    c, A, b, lo, hi = build(load, pv, price, feed, s, e_start)
    if method in ("simplex", "ipm"):
        c2, A2, b2, free = standard_form(c, A, b, lo, hi)
        z, it = (simplex if method == "simplex" else interior_point)(c2, A2, b2)
        x = lo.copy(); x[free] += z[:len(free)]
    else:
        r = linprog(c, A_eq=A, b_eq=b, bounds=np.c_[lo, hi], method=method)
        if r.status != 0:
            raise RuntimeError(r.message)
        x, it = r.x, r.nit
    T = len(load)
    return dict(cost=float(c @ x), iterations=int(it),
                **{k: x[i*T:(i + 1)*T] for i, k in enumerate(("imp", "exp", "c", "d", "e"))})


def realised_cost(load, pv, price, feed, net_charge):
    """Bill when the battery follows the plan and the grid absorbs every PV surprise."""
    g = load - pv + net_charge
    return float(np.sum(price*np.maximum(g, 0) - feed*np.maximum(-g, 0)))


def greedy(load, pv, s: Site, e):
    """Forecast-free rule: store surplus PV, discharge on any deficit. -> net charge, final energy"""
    out = np.zeros(len(load))
    for t, net in enumerate(pv - load):
        if net > 0:
            c = min(net, s.P, (s.E - e)/s.eta); e += s.eta*c; out[t] = c
        else:
            d = min(-net, s.P, (e - s.e_min)*s.eta); e -= d/s.eta; out[t] = -d
    return out, e
