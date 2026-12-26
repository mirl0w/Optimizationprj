"""Epsilon-SVR trained by solving its dual QP with our own primal-dual interior-point method.

Dual (a = alpha, s = alpha*):
    min  1/2 (a-s)'K(a-s) + eps*sum(a+s) - y'(a-s)
    s.t. sum(a-s) = 0,   0 <= a, s <= C
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


def rbf(A, B, gamma):
    d2 = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2*A @ B.T
    return np.exp(-gamma*np.maximum(d2, 0))


def dual_objective(K, y, eps, a, s):
    b = a - s
    return 0.5*b @ K @ b + eps*np.sum(a + s) - y @ b


def solve_ipm(K, y, C, eps, tol=1e-8, max_iter=100):
    """Mehrotra predictor-corrector. The 2n x 2n Newton system is reduced to one
    n x n Cholesky factorisation of (K + S), S diagonal, per iteration.
    Returns alpha, alpha*, b, info."""
    n = len(y)
    x = np.full(2*n, C/2.0)                 # [alpha, alpha*], strictly inside the box
    t = C - x                               # slack of the upper bound
    zl = np.ones(2*n); zu = np.ones(2*n)    # multipliers of x>=0 and x<=C
    nu = 0.0                                # multiplier of the equality (= bias b)
    c = np.concatenate([eps - y, eps + y])
    sgn = np.concatenate([np.ones(n), -np.ones(n)])
    hist = []
    for it in range(max_iter):
        Kb = K @ (x[:n] - x[n:])
        rd = np.concatenate([Kb, -Kb]) + c + nu*sgn - zl + zu
        rp = x[:n].sum() - x[n:].sum()
        mu = (x @ zl + t @ zu)/(4*n)
        hist.append((it, float(np.abs(rd).max()), abs(float(rp)), float(mu)))
        if np.abs(rd).max() < tol and abs(rp) < tol*max(1, C) and mu < tol:
            break
        D = zl/x + zu/t
        i1, i2 = 1/D[:n], 1/D[n:]
        S = 1/(i1 + i2)
        M = K.copy(order="F"); M.flat[::n + 1] += S
        cf = cho_factor(M, lower=True, overwrite_a=True, check_finite=False)
        q = cho_solve(cf, S*(i1 + i2), check_finite=False)

        def newton(rcl, rcu):
            # rcl, rcu: right-hand sides of the complementarity equations
            r = -rd + rcl/x - rcu/t
            g = i1*r[:n] - i2*r[n:]
            u0 = cho_solve(cf, S*g, check_finite=False)
            # u = u0 - dnu*q and sum(u) = -rp
            dnu = (u0.sum() + rp)/q.sum()
            Ku = K @ (u0 - dnu*q)
            dx = np.concatenate([i1*(r[:n] - Ku - dnu), i2*(r[n:] + Ku + dnu)])
            return dx, dnu, (rcl - zl*dx)/x, (rcu + zu*dx)/t

        def step(dx, dl, du):
            v = np.concatenate([x, t, zl, zu]); dv = np.concatenate([dx, -dx, dl, du])
            neg = dv < 0
            return min(1.0, 0.995*np.min(-v[neg]/dv[neg])) if neg.any() else 1.0

        dx, dnu, dl, du = newton(-x*zl, -t*zu)                      # predictor
        a = step(dx, dl, du)
        mu_aff = ((x + a*dx) @ (zl + a*dl) + (t - a*dx) @ (zu + a*du))/(4*n)
        sig = (mu_aff/mu)**3
        dx, dnu, dl, du = newton(sig*mu - x*zl - dx*dl, sig*mu - t*zu + dx*du)   # corrector
        a = step(dx, dl, du)
        x = x + a*dx; t = t - a*dx; zl = zl + a*dl; zu = zu + a*du; nu += a*dnu
    return x[:n], x[n:], float(nu), dict(iterations=it, history=hist)


def solve_sqp(K, y, C, eps, tol=1e-10, max_iter=1000):
    """SciPy's SLSQP (sequential least-squares QP) on the same dual; small n only."""
    n = len(y)
    f = lambda v: dual_objective(K, y, eps, v[:n], v[n:])

    def g(v):
        Kb = K @ (v[:n] - v[n:])
        return np.concatenate([Kb + eps - y, -Kb + eps + y])
    A = np.concatenate([np.ones(n), -np.ones(n)])
    r = minimize(f, np.zeros(2*n), jac=g, method="SLSQP", bounds=[(0, C)]*(2*n),
                 constraints=[dict(type="eq", fun=lambda v: A @ v, jac=lambda v: A)],
                 options=dict(ftol=tol, maxiter=max_iter))
    return r.x[:n], r.x[n:], bias_from_kkt(K, y, C, eps, r.x[:n], r.x[n:]), \
        dict(iterations=r.nit, success=bool(r.success))


def bias_from_kkt(K, y, C, eps, a, s, tol=1e-5):
    """b = y_i - (K beta)_i -/+ eps at any free support vector (averaged)."""
    f = K @ (a - s)
    m1 = (a > tol*C) & (a < C*(1 - tol)); m2 = (s > tol*C) & (s < C*(1 - tol))
    v = np.concatenate([(y - f - eps)[m1], (y - f + eps)[m2]])
    return float(v.mean()) if len(v) else float(np.median(y - f))


class SVR:
    """RBF epsilon-SVR with standardised inputs, trained with solve_ipm."""
    def __init__(self, C=1.0, eps=0.02, gamma=0.05):
        self.C, self.eps, self.gamma = C, eps, gamma

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        Z = (X - self.mu)/self.sd
        a, s, self.b, self.info = solve_ipm(rbf(Z, Z, self.gamma), y, self.C, self.eps, tol=1e-9)
        beta = a - s
        keep = np.abs(beta) > 1e-4*self.C     # interior-point iterates never reach zero exactly
        self.sv, self.beta = Z[keep], beta[keep]
        return self

    def predict(self, X):
        return rbf((X - self.mu)/self.sd, self.sv, self.gamma) @ self.beta + self.b
