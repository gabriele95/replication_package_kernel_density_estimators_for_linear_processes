"""
Generalized Covariance (GCov) estimator of the MAR(r, s) (Gourieroux and Jasiak, 2023, JBES).

    gamma_hat = argmin sum_{h=1}^{H} Tr( C(h) C(0)^{-1} C(h)' C(0)^{-1} ),

with C(h) the sample autocovariance at lag h of z_t = (g_1(eta_t), ..., g_J(eta_t))' and eta_t the
residuals at the parameter value gamma = (phi, theta).  Transformations (MOMENTS):

    "bounded"   g = (u, u^2 / (9 + u^2)),    J = 2:  simulation study (Section 6)
    "powers"    g = (u, u^2, u^3, u^4),      J = 4:  application (Section 7)

The transformations are applied to the residuals divided by their standard deviation, so that the
objective does not depend on the scale of the series.  For "powers" this does not change the
objective, because (u, ..., u^4) and the powers of a multiple of u span the same space.

Minimisation.  The objective has several local minima (allocations of the roots to the causal and
non-causal polynomials).  It is minimised by BFGS from the best n_keep of the starting values of
mar.mar_starts and from the Student-t MLE; parameters with a root of modulus <= 1.005 are excluded.
"""
import numpy as np
import scipy.optimize as opt

from .mar import mar_residuals, mar_starts, roots_outside
from .mle import mar_mle

MARGIN = 1.005


def moment_matrix(u, moments):
    """The J x n matrix of the transformations of u, each centred at its sample mean."""
    if moments == "bounded":
        g = np.vstack([u, u * u / (9.0 + u * u)])
    elif moments == "powers":
        g = np.vstack([u, u * u, u ** 3, u ** 4])
    else:
        raise ValueError(moments)
    return g - g.mean(axis=1, keepdims=True)


def gcov_objective(par, y, r, moments, H):
    """The objective at par = (phi_1, ..., phi_r, theta_1, ..., theta_s)."""
    eta = mar_residuals(y, par[:r], par[r:])[1]
    n, sd = eta.size, eta.std()
    if not sd > 0:
        return np.inf
    g = moment_matrix(eta / sd, moments)
    try:
        C0inv = np.linalg.inv(g @ g.T / n)
    except np.linalg.LinAlgError:
        return np.inf
    total = 0.0
    for h in range(1, H + 1):
        Ch = g[:, h:] @ g[:, :n - h].T / n
        total += np.trace(Ch @ C0inv @ Ch.T @ C0inv)
    return float(total)


def gcov(y, r, s, moments, H, n_random=10, n_keep=4):
    """GCov estimate of the MAR(r, s): dict with phi, theta and the value of the objective."""
    y = np.asarray(y, dtype=float)

    def f(par):
        if not (roots_outside(par[:r], MARGIN) and roots_outside(par[r:], MARGIN)):
            return 1e12
        val = gcov_objective(par, y, r, moments, H)
        return val if np.isfinite(val) else 1e12

    def minimise(x0):
        res = opt.minimize(f, x0, method="BFGS", options=dict(gtol=1e-7, maxiter=500))
        if res.fun < f(x0):
            return res
        return opt.minimize(f, x0, method="Nelder-Mead",       # when BFGS does not improve on the start
                            options=dict(maxiter=4000 * (r + s), maxfev=4000 * (r + s), xatol=1e-6, fatol=1e-10,
                                         adaptive=(r + s) > 2))

    starts = [mar_mle(y, r, s)] + mar_starts(y, r, s, n_random=n_random)
    cand = []
    for st in starts:
        x0 = np.concatenate((st["phi"], st["theta"]))
        cand.append((f(x0), x0, st["kind"]))
    cand.sort(key=lambda c: c[0])
    keep = cand[:n_keep] + [c for c in cand[n_keep:] if c[2] == "mle"]      # the MLE is always used
    fits = [minimise(x0) for _, x0, _ in keep]
    best = min(fits, key=lambda res: float(res.fun))
    par, value = best.x, float(best.fun)
    res = opt.minimize(f, par, method="BFGS", options=dict(gtol=1e-8, maxiter=500))      # restart from the best point
    if res.fun < value:
        par, value = res.x, float(res.fun)
    return dict(phi=par[:r], theta=par[r:], objective=value)


def gcov_se(y, phi, theta, moments, H, step=1e-5):
    """
    Asymptotic standard errors of the GCov estimates under i.i.d. innovations (Gourieroux and
    Jasiak, 2023): the square roots of the diagonal of (D' W D)^{-1} / n, where D is the derivative
    of (vec C(1)', ..., vec C(H)')' at the estimate (central differences) and W is block diagonal with
    H blocks C(0)^{-1} (x) C(0)^{-1}.
    """
    par, r = np.concatenate((phi, theta)), len(phi)

    def autocovariances(x):
        eta = mar_residuals(y, x[:r], x[r:])[1]
        n = eta.size
        g = moment_matrix(eta / eta.std(), moments)
        return np.stack([(g[:, h:] @ g[:, :n - h].T / n).ravel() for h in range(1, H + 1)]), g @ g.T / n, n

    _, C0, n = autocovariances(par)
    D = []
    for k in range(par.size):
        e = np.zeros(par.size)
        e[k] = step * max(1.0, abs(par[k]))
        D.append((autocovariances(par + e)[0] - autocovariances(par - e)[0]) / (2 * e[k]))
    D = np.stack(D, axis=-1)                                   # H x J^2 x number of parameters
    C0inv = np.linalg.inv(C0)
    W = np.kron(C0inv, C0inv)
    B = sum(Dh.T @ W @ Dh for Dh in D)
    return np.sqrt(np.diag(np.linalg.inv((B + B.T) / 2)) / n)
