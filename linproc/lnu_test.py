"""
The L_nu specification test of H_0: f_eta = f_0.

    T_n(f_0) = [ (n h)^(nu/2) int |f_hat(x) - f_0(x)|^nu dx - m(f_0) ] / sqrt(sigma^2(f_0) h),

with n residuals and the bandwidth h = c n^(-alpha), 1/4 < alpha < 1/2 - 1/(beta nu).  Under H_0 the
statistic is asymptotically N(0,1); the test is one-sided and rejects for large values.  The centring
and scaling constants (m(f) is written varpi(f) in the paper) are

    m(f)        = E|Z|^nu (int K^2)^(nu/2) int f^(nu/2),                      Z ~ N(0,1),
    sigma^2(f)  = sigma_1^2 (int K^2)^nu int f^nu,
    sigma_1^2   = int [ E|X Y_u|^nu - (E|Z|^nu)^2 ] du,

where (X, Y_u) is bivariate standard normal with correlation r(u) = int K(a) K(a+u) da / int K^2.
"""
from functools import lru_cache

import numpy as np
import scipy.stats as sts
from numpy.polynomial.legendre import leggauss

from .kernel import INT_K2, KDE, bandwidth, triweight

POINTS_PER_BANDWIDTH = 20       # resolution of the grid on which the integral is computed


# ----------------------------------------------------------------------------- constants
def kernel_correlation(u):
    """r(u) = int K(a) K(a + u) da / int K^2 (exact: the integrand is a polynomial)."""
    nodes, weights = leggauss(80)
    out = np.zeros_like(u)
    for i, ui in enumerate(u):
        a, b = max(-1.0, -1.0 - ui), min(1.0, 1.0 - ui)
        if a < b:
            s = 0.5 * (a + b) + 0.5 * (b - a) * nodes
            out[i] = 0.5 * (b - a) * np.sum(weights * triweight(s) * triweight(s + ui)) / INT_K2
    return out


def abs_moment(nu):
    """E|Z|^nu for nu = 1, 2."""
    return {1: np.sqrt(2.0 / np.pi), 2: 1.0}[nu]


@lru_cache(maxsize=None)
def sigma1_squared(nu):
    """sigma_1^2, with E|XY| = 2/pi (sqrt(1 - r^2) + r arcsin r) and E[X^2 Y^2] = 1 + 2 r^2."""
    nodes, weights = leggauss(400)
    r = np.clip(kernel_correlation(2.0 * nodes), -1 + 1e-12, 1 - 1e-12)            # r(u) = 0 for |u| > 2
    moment = 2.0 / np.pi * (np.sqrt(1.0 - r * r) + r * np.arcsin(r)) if nu == 1 else 1.0 + 2.0 * r * r
    return float(np.sum(2.0 * weights * (moment - abs_moment(nu) ** 2)))


def centring(nu, f0):
    """m(f_0)."""
    return abs_moment(nu) * INT_K2 ** (nu / 2.0) * f0.int_power(nu / 2.0)


def variance(nu, f0):
    """sigma^2(f_0)."""
    return sigma1_squared(nu) * INT_K2 ** nu * f0.int_power(float(nu))


# ----------------------------------------------------------------------------- statistic
def lnu_integral(resid, nu, f0, h):
    """int |f_hat - f_0|^nu dx: a fine grid where f_hat > 0, and the integral of f_0^nu outside."""
    kde = KDE(resid, h)
    lo, hi = kde.support
    x = np.linspace(lo, hi, int(np.ceil((hi - lo) * POINTS_PER_BANDWIDTH / h)) + 1)
    inside = np.trapezoid(np.abs(kde.pdf(x) - f0.pdf(x)) ** nu, x)
    return float(inside + f0.int_power_on(nu, -np.inf, lo) + f0.int_power_on(nu, hi, np.inf))


def statistic(resid, f0, nu, c, alpha):
    """T_n(f_0) for a vector of residuals."""
    n = len(resid)
    h = bandwidth(n, c, alpha)
    return float(((n * h) ** (nu / 2.0) * lnu_integral(resid, nu, f0, h) - centring(nu, f0))
                 / np.sqrt(variance(nu, f0) * h))


def critical_value(level=0.05):
    return float(sts.norm.ppf(1.0 - level))


def p_value(t):
    """One-sided asymptotic p-value."""
    return float(sts.norm.sf(t))
