"""
Student-t approximate maximum likelihood of the MAR(r, s) (Lanne and Saikkonen, 2011).

    loglik(phi, theta, sigma, df) = sum_t [ log t_df(eta_t / sigma) - log sigma ].

It is used only as one of the starting values of the GCov minimisation (gcov.py); no number of
the paper is an MLE.
"""
import numpy as np
import scipy.optimize as opt
from scipy.special import gammaln

from .mar import mar_residuals, mar_starts, roots_outside

DF_LO, DF_HI = 0.2, 200.0       # bounds of the degrees of freedom (logistic transform)
MARGIN = 1.001                  # the roots of Phi and Theta must have modulus larger than this


def _loglik(phi, theta, sigma, df, y):
    eta = mar_residuals(y, phi, theta)[1]
    z = eta / sigma
    logpdf = (gammaln(0.5 * (df + 1)) - gammaln(0.5 * df) - 0.5 * np.log(df * np.pi)
              - 0.5 * (df + 1) * np.log1p(z * z / df))
    return float(np.sum(logpdf) - eta.size * np.log(sigma))


def mar_mle(y, r, s, n_random=20, n_keep=10):
    """Estimates (phi, theta) as a dict; the likelihood is maximised by BFGS from several starts."""
    k = r + s

    def unpack(x):
        return x[:r], x[r:k], np.exp(x[k]), DF_LO + (DF_HI - DF_LO) / (1.0 + np.exp(-x[k + 1]))

    def nll(x):
        phi, theta, sigma, df = unpack(x)
        if not (roots_outside(phi, MARGIN) and roots_outside(theta, MARGIN)):
            return 1e12
        val = -_loglik(phi, theta, sigma, df, y)
        return val if np.isfinite(val) else 1e12

    # starting points: the coefficients of mar_starts, df = 5 and the scale implied by the residuals
    df0 = 5.0
    u0 = (df0 - DF_LO) / (DF_HI - DF_LO)
    cand = []
    for st in mar_starts(y, r, s, n_random=n_random):
        sd = mar_residuals(y, st["phi"], st["theta"])[1].std() * np.sqrt((df0 - 2) / df0)
        x0 = np.concatenate((st["phi"], st["theta"], [np.log(max(sd, 1e-12)), np.log(u0 / (1 - u0))]))
        cand.append((nll(x0), x0, st["kind"]))
    cand.sort(key=lambda c: c[0])
    keep = cand[:n_keep] + [c for c in cand[n_keep:] if c[2] == "roots"]

    fits = []
    for value0, x0, _ in keep:
        res = opt.minimize(nll, x0, method="BFGS", options=dict(gtol=1e-7, maxiter=1000))
        if not res.fun < value0:
            res = opt.minimize(nll, x0, method="Nelder-Mead",
                               options=dict(maxiter=4000 * (k + 2), xatol=1e-7, fatol=1e-10))
        fits.append((float(res.fun), res.x))
    fits.sort(key=lambda f: f[0])
    value, x = fits[0]
    res = opt.minimize(nll, x, method="BFGS", options=dict(gtol=1e-8, maxiter=1000))    # restart from the best point
    x = res.x if res.fun < value else x
    return dict(kind="mle", phi=x[:r], theta=x[r:k])
