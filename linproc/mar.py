"""
The mixed causal/non-causal autoregression MAR(r, s),

    Phi(L) Theta(L^{-1}) y_t = eta_t,     Phi(z)   = 1 - phi_1 z - ... - phi_r z^r,
                                         Theta(z) = 1 - theta_1 z - ... - theta_s z^s,

with the roots of both polynomials outside the unit circle.  With v_t = Phi(L) y_t the
residuals are eta_t = Theta(L^{-1}) v_t.  A causal AR(p) is the MAR(p, 0).
"""
import itertools

import numpy as np
from scipy.signal import lfilter


# ----------------------------------------------------------------------------- simulation and residuals
def mar_simulate(T, phi, theta, innovations, rng, burn=300):
    """
    Sample y_1, ..., y_T.  The innovations are drawn on a window of length T + 2 burn, the
    forward-looking recursion v_t = sum_j theta_j v_{t+j} + eta_t and then the backward-looking one
    y_t = sum_j phi_j y_{t-j} + v_t are run from zero, and `burn` observations are dropped at both ends.
    """
    eta = np.asarray(innovations.rvs(T + 2 * burn, rng), dtype=float)
    v = lfilter([1.0], np.concatenate(([1.0], -np.asarray(theta, float))), eta[::-1])[::-1]
    y = lfilter([1.0], np.concatenate(([1.0], -np.asarray(phi, float))), v)
    return y[burn:burn + T].copy(), eta[burn:burn + T].copy()


def mar_residuals(y, phi, theta):
    """(v, eta): v = Phi(L) y, of length T - r, and eta = Theta(L^{-1}) v, of length T - r - s."""
    y = np.asarray(y, dtype=float)
    phi, theta = np.atleast_1d(np.asarray(phi, dtype=float)), np.atleast_1d(np.asarray(theta, dtype=float))
    r, s, T = phi.size, theta.size, y.size
    v = y[r:].copy()
    for j in range(1, r + 1):
        v -= phi[j - 1] * y[r - j:T - j]
    n = T - r - s
    eta = v[:n].copy()
    for j in range(1, s + 1):
        eta -= theta[j - 1] * v[j:n + j]
    return v, eta


# ----------------------------------------------------------------------------- causal AR(p) by OLS
def ar_ols(y, p, start=None):
    """
    OLS of y_t on (y_{t-1}, ..., y_{t-p}), no intercept (y is demeaned), for t > start (default p).
    Returns the coefficients, the residuals and sigma = sqrt(mean of the squared residuals).
    """
    y = np.asarray(y, dtype=float)
    start = p if start is None else start
    X = np.column_stack([y[start - j:y.size - j] for j in range(1, p + 1)])
    coef = np.linalg.lstsq(X, y[start:], rcond=None)[0]
    resid = y[start:] - X @ coef
    return coef, resid, float(np.sqrt(np.mean(resid ** 2)))


def ar_ols_se(y, coef, sigma):
    """OLS standard errors of ar_ols(), with the degrees-of-freedom correction n - p."""
    p = coef.size
    X = np.column_stack([y[p - j:y.size - j] for j in range(1, p + 1)])
    n = X.shape[0]
    return np.sqrt(np.diag(sigma ** 2 * n / (n - p) * np.linalg.inv(X.T @ X)))


def ar_aicc(y, p_max):
    """
    Corrected AIC of the AR(p), p = 1, ..., p_max, all estimated on the same observations t > p_max:
    -2 loglik + 2k + 2k(k+1)/(n-k-1), with k = p + 1 (coefficients and innovation variance).
    """
    n = y.size - p_max
    out = {}
    for p in range(1, p_max + 1):
        sigma = ar_ols(y, p, start=p_max)[2]
        loglik = -0.5 * n * (np.log(2 * np.pi * sigma ** 2) + 1)
        k = p + 1
        out[p] = -2 * loglik + 2 * k + 2 * k * (k + 1) / (n - k - 1)
    return out


# ----------------------------------------------------------------------------- roots
def poly_roots(coef):
    """Roots of 1 - c_1 z - ... - c_k z^k."""
    coef = np.asarray(coef, dtype=float)
    return np.roots(np.concatenate(([1.0], -coef))[::-1]) if coef.size else np.array([], dtype=complex)


def roots_outside(coef, margin):
    """True if all the roots of 1 - c_1 z - ... - c_k z^k have modulus larger than `margin`."""
    z = poly_roots(coef)
    return bool(z.size == 0 or np.min(np.abs(z)) > margin)


def coef_from_roots(roots):
    """Coefficients c_1, ..., c_k of prod_i (1 - z / z_i) = 1 - c_1 z - ... - c_k z^k."""
    p = np.array([1.0 + 0j])
    for z in np.asarray(roots, dtype=complex):
        p = np.convolve(p, np.array([1.0, -1.0 / z]))
    return -np.real(p[1:])


# ----------------------------------------------------------------------------- starting values of the estimators
def mar_starts(y, r, s, n_random=10, seed=0):
    """
    Starting values (phi, theta) for GCov and the MLE.  They never use the true parameters:
      1. the AR(r+s) polynomial estimated by OLS is Phi(z) Theta(z), so its roots are those of Phi and
         Theta pooled: every way of giving s of them to Theta (conjugate pairs together) is a candidate;
      2. n_random random stationary points, with a fixed seed.
    """
    roots = poly_roots(ar_ols(y, r + s)[0])
    roots = np.where(np.abs(roots) <= 1.0, 1.0 / np.conj(roots) * 1.0001, roots)    # reflect explosive roots
    groups = _conjugate_groups(roots)
    out = []
    for k in range(len(groups) + 1):
        for chosen in itertools.combinations(range(len(groups)), k):
            theta_roots = [z for i in chosen for z in groups[i]]
            phi_roots = [z for i in range(len(groups)) if i not in chosen for z in groups[i]]
            if len(theta_roots) == s:
                out.append(dict(kind="roots", phi=coef_from_roots(phi_roots), theta=coef_from_roots(theta_roots)))
    rng = np.random.default_rng(seed)
    for _ in range(n_random):
        out.append(dict(kind="random", phi=_random_stationary(r, rng), theta=_random_stationary(s, rng)))
    return out


def _conjugate_groups(roots):
    """Real roots alone, complex roots in conjugate pairs."""
    roots, used, groups = list(roots), set(), []
    for i, z in enumerate(roots):
        if i in used:
            continue
        used.add(i)
        partner = next((j for j in range(i + 1, len(roots)) if j not in used
                        and abs(roots[j] - np.conj(z)) < 1e-6 * max(1.0, abs(z))), None) if abs(z.imag) >= 1e-8 else None
        if partner is None:
            groups.append([complex(z.real, 0.0)])
        else:
            used.add(partner)
            groups.append([z, np.conj(z)])
    return groups


def _random_stationary(k, rng):
    """AR(k) coefficients from partial autocorrelations uniform on (-0.9, 0.9) (Durbin-Levinson recursion)."""
    coef = np.array([], dtype=float)
    for _ in range(k):
        a = rng.uniform(-0.9, 0.9)
        coef = np.concatenate((coef - a * coef[::-1], [a]))
    return coef
