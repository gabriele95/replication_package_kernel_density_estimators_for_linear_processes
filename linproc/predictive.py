"""
Predictive density of v_t given v_{t-1} in the MAR(r, 1) model (Section 4).

    f(v_t = x_0 | v_{t-1} = x_1) = f_eta(x_1 - theta x_0) f_v(x_0) / f_v(x_1),

where the marginal density of v_t = theta v_{t+1} + eta_t is replaced by the sample average

    f_v(x) = 1/n sum_t f_eta(x - theta v_t).

With f_eta the KDE of the residuals and theta the GCov estimate this is the feasible estimator; with
the true f_eta and theta it is the benchmark ("true" density) of Table 2.
"""
import numpy as np


def marginal_v(x, v, theta, pdf, chunk=2_000_000):
    """f_v at the points x."""
    out = np.empty(x.size)
    step = max(1, chunk // v.size)
    for i in range(0, x.size, step):
        out[i:i + step] = pdf(x[i:i + step, None] - theta * v[None, :]).mean(axis=1)
    return out


def predictive_density(x0, x1, v, theta, pdf):
    """Matrix len(x0) x len(x1): column j is the density of v_t given v_{t-1} = x1[j]."""
    f0, f1 = marginal_v(x0, v, theta, pdf), marginal_v(x1, v, theta, pdf)
    with np.errstate(divide="ignore", invalid="ignore"):       # 0/0 if the KDE-based f_v(x1) is zero
        return pdf(x1[None, :] - theta * x0[:, None]) * f0[:, None] / f1[None, :]
