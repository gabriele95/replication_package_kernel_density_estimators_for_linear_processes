"""
Imputation density of a missing y_t in the MAR(r, s) (Section 5 and Section D of the supplement).

    f(x | observations)  proportional to  prod_{j=-s}^{r} f_eta( eta_{t+j}(x) ),

with eta_{t+j}(x) the residual at t + j computed with y_t replaced by x.  Only these r + s + 1
residuals depend on y_t, and they involve the p = r + s observations on each side of the gap.  A
causal AR(p) is the case s = 0.
"""
import numpy as np

from .mar import mar_residuals


def imputation_density(grid, y_before, y_after, phi, theta, pdf):
    """
    The density on `grid` (equally spaced, wide enough to contain all the mass), normalised by the
    trapezoid rule.  y_before = (..., y_{t-1}), y_after = (y_{t+1}, ...); pdf is the density of eta_t.
    """
    p = len(phi) + len(theta)
    window = lambda x: np.concatenate((y_before[-p:], [x], y_after[:p]))  # noqa: E731
    # the residuals of the window are linear in the missing value: eta(x) = a + b x
    a = mar_residuals(window(0.0), phi, theta)[1]
    b = mar_residuals(window(1.0), phi, theta)[1] - a
    dens = np.prod(pdf(a[:, None] + b[:, None] * grid[None, :]), axis=0)
    return dens / np.trapezoid(dens, grid)


def gaussian_ar_imputation(y_before, y_after, phi, sigma):
    """
    Closed form for the Gaussian AR(p) (Section D.3 of the supplement): mean and standard deviation of
    the normal imputation density, obtained by completing the square in sum_j eps_{t+j}(x)^2.
    """
    p = len(phi)
    window = lambda x: np.concatenate((y_before[-p:], [x], y_after[:p]))  # noqa: E731
    d = mar_residuals(window(0.0), phi, [])[1]
    c = mar_residuals(window(1.0), phi, [])[1] - d              # c = (1, -phi_1, ..., -phi_p)
    S = np.sum(c * c)
    return float(-np.sum(c * d) / S), float(sigma / np.sqrt(S))
