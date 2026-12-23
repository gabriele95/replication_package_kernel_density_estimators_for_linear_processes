"""Checks of the library against direct or closed-form computations.  Run:  python tests/test_linproc.py"""
import os
import sys

import numpy as np
import scipy.stats as sts

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))

from linproc.density import gaussian, skew_t, student_t
from linproc.gcov import gcov, gcov_objective, moment_matrix
from linproc.imputation import gaussian_ar_imputation, imputation_density
from linproc.kernel import INT_K2, KDE, triweight
from linproc.lnu_test import centring, kernel_correlation, lnu_integral, sigma1_squared
from linproc.mar import ar_ols, mar_residuals, mar_simulate
from linproc.predictive import predictive_density

T45 = student_t(4.5)


def test_kernel_and_kde():
    u = np.linspace(-1, 1, 200001)
    assert abs(np.trapezoid(triweight(u), u) - 1) < 1e-9 and abs(np.trapezoid(triweight(u) ** 2, u) - INT_K2) < 1e-9
    rng = np.random.default_rng(0)
    for n, h in ((397, 0.17), (5000, 0.5), (3, 0.5)):          # fast evaluation = direct double sum
        x = T45.rvs(n, rng)
        grid = np.concatenate((np.linspace(x.min() - 2, x.max() + 2, 1001), x[:300], [-1e6, 1e6]))
        direct = np.array([np.mean(triweight((g - x) / h)) / h for g in grid])
        assert np.max(np.abs(KDE(x, h).pdf(grid) - direct)) < 1e-10


def test_densities_are_standardized():
    x = np.linspace(-300, 300, 1200001)
    for f in (T45, skew_t(4.5, 1.0), gaussian()):
        p = f.pdf(x)
        assert abs(np.trapezoid(p, x) - 1) < 1e-6
        assert abs(np.trapezoid(x * p, x)) < 1e-3 and abs(np.trapezoid(x * x * p, x) - 1) < 2e-3
        assert abs(f.int_power(2.0) - np.trapezoid(p ** 2, x)) < 1e-8
    assert np.max(np.abs(skew_t(4.5, 0.0).pdf(x) - T45.pdf(x))) < 1e-12


def test_residuals_recover_innovations():
    y, eta = mar_simulate(800, [0.5, 0.2], [0.6], T45, np.random.default_rng(7))
    assert np.max(np.abs(mar_residuals(y, [0.5, 0.2], [0.6])[1] - eta[2:-1])) < 1e-9


def test_gcov():
    y, _ = mar_simulate(4000, [0.7], [0.8], T45, np.random.default_rng(2))
    e = mar_residuals(y, [0.6], [0.7])[1]
    g = moment_matrix(e / e.std(), "bounded")
    n, C0i = e.size, np.linalg.inv(np.cov(g, bias=True))
    direct = sum(np.trace((C := g[:, h:] @ g[:, :n - h].T / n) @ C0i @ C.T @ C0i) for h in range(1, 11))
    assert abs(gcov_objective(np.array([0.6, 0.7]), y, 1, "bounded", 10) - direct) < 1e-10
    fit = gcov(y, 1, 1, "bounded", 10)                         # phi + theta and phi theta are precisely estimated
    assert abs(fit["phi"][0] + fit["theta"][0] - 1.5) < 0.02 and abs(fit["phi"][0] * fit["theta"][0] - 0.56) < 0.02


def test_lnu_constants():
    u = np.linspace(-2, 2, 4001)
    r = np.clip(kernel_correlation(u), 0, 1)
    assert abs(sigma1_squared(2) - 2 * np.trapezoid(r * r, u)) < 1e-6
    assert abs(centring(2, T45) - INT_K2) < 1e-8
    x = T45.rvs(500, np.random.default_rng(1))                 # the integral on a wide uniform grid
    g = np.linspace(-60, 60, 600001)
    assert abs(lnu_integral(x, 2, T45, 0.2) - np.trapezoid((KDE(x, 0.2).pdf(g) - T45.pdf(g)) ** 2, g)) < 1e-6


def test_predictive_density_integrates_to_one():
    y, _ = mar_simulate(3000, [0.7], [0.8], T45, np.random.default_rng(4))
    v, _ = mar_residuals(y, [0.7], [0.8])
    x0 = np.linspace(-40, 40, 8001)
    d = predictive_density(x0, np.array([-2.0, 0.0, 2.0]), v, 0.8, T45.pdf)
    assert np.all(np.abs(np.trapezoid(d, x0, axis=0) - 1) < 0.05)


def test_imputation_density():
    y, _ = mar_simulate(400, [0.6], [0.7], T45, np.random.default_rng(8))
    t, g = 200, np.linspace(-25, 25, 4001)
    e = lambda x, k: mar_residuals(np.concatenate((y[:t], [x], y[t + 1:])), [0.6], [0.7])[1][k]  # noqa: E731
    direct = np.array([np.prod([T45.pdf(e(x, k)) for k in (t - 2, t - 1, t)]) for x in g])    # residuals t-1, t, t+1
    assert np.max(np.abs(imputation_density(g, y[:t], y[t + 1:], [0.6], [0.7], T45.pdf) - direct / np.trapezoid(direct, g))) < 1e-10
    # Gaussian AR(3): closed form of the supplement, Section D.3
    phi, _, sigma = ar_ols(y, 3)
    mu, sd = gaussian_ar_imputation(y[:t], y[t + 1:], phi, sigma)
    f1, f2, f3 = phi
    S = 1 + f1 ** 2 + f2 ** 2 + f3 ** 2
    paper = ((f1 - f1 * f2 - f2 * f3) * (y[t - 1] + y[t + 1]) + (f2 - f1 * f3) * (y[t - 2] + y[t + 2]) + f3 * (y[t - 3] + y[t + 3])) / S
    assert abs(mu - paper) < 1e-10 and abs(sd - sigma / np.sqrt(S)) < 1e-12
    numerical = imputation_density(g, y[:t], y[t + 1:], phi, [], lambda z: sts.norm.pdf(z, scale=sigma))
    assert np.max(np.abs(numerical - sts.norm.pdf(g, mu, sd))) < 1e-8


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
