"""
Triweight kernel, bandwidth rules and kernel density estimator (KDE).

    K(u)      = 35/32 (1 - u^2)^3  for |u| <= 1,  0 otherwise
    f_hat(x)  = 1/(n h) sum_t K((x - eta_t) / h)

The KDE is evaluated exactly (no binning), but not by the direct double sum, which would be
slow in the Monte Carlo.  Since K is a polynomial of degree 6 on its support, the sum over the
observations inside (x - h, x + h) only needs their power sums up to order 6, and these are
differences of cumulative sums computed once.  To keep the powers numerically stable the
sample is split into blocks of width h, and each observation is measured from the centre of its
block, in units of h.  tests/test_linproc.py checks the result against the direct sum.
"""
import numpy as np

NORM = 35.0 / 32.0          # normalising constant of the kernel
INT_K2 = 350.0 / 429.0      # int K(u)^2 du
POWER = 3                   # K is proportional to (1 - u^2)^POWER


def triweight(u):
    u = np.asarray(u, dtype=float)
    return NORM * (1.0 - u * u) ** POWER * (np.abs(u) < 1.0)


# ----------------------------------------------------------------------------- bandwidths
def bandwidth(n, c, alpha):
    """h = c n^(-alpha)."""
    return float(c * n ** (-alpha))


def silverman_bandwidth(x, c=3.16):
    """
    Rule of thumb of the application: h = 3.16 sigma_hat n^(-1/5), with sigma_hat the minimum of
    the standard deviation and the interquartile range divided by 1.349.
    """
    x = np.asarray(x, dtype=float)
    iqr = np.subtract(*np.percentile(x, [75, 25])) / 1.349
    return bandwidth(x.size, c * float(min(x.std(), iqr)), 0.2)


# ----------------------------------------------------------------------------- estimator
class KDE:
    """KDE of the sample `data` with bandwidth `h`: KDE(data, h).pdf(points)."""

    CHUNK = 1 << 17                                            # points evaluated at a time (memory)

    def __init__(self, data, h):
        self.x = x = np.sort(np.asarray(data, dtype=float).ravel())
        self.n, self.h = x.size, float(h)
        # observation i is in block b_i = [x_1 + b h, x_1 + (b + 1) h); z_i is its distance from the block centre / h
        b = np.floor((x - x[0]) / self.h).astype(np.int64)
        z = (x - x[0]) / self.h - (b + 0.5)
        self.n_blocks = int(b[-1]) + 1
        self.start = np.searchsorted(b, np.arange(self.n_blocks + 1), side="left")     # first observation of each block
        # cumulative sums of (z - 1)^k, z^k, (z + 1)^k, k = 0..6: the same observations measured from the
        # centre of the next block, of their own block and of the previous block
        degree = 2 * POWER
        cum = [np.concatenate((np.zeros((1, degree + 1)),
                               np.cumsum(np.vander(z + shift, degree + 1, increasing=True), axis=0)))
               for shift in (-1.0, 0.0, 1.0)]
        self._cum_first, self._cum_last = cum[0], cum[2]
        self._cum_d1, self._cum_d2 = cum[0] - cum[1], cum[1] - cum[2]

    @property
    def support(self):
        """Interval outside of which the estimate is exactly zero."""
        return float(self.x[0] - self.h), float(self.x[-1] + self.h)

    def pdf(self, points):
        p = np.asarray(points, dtype=float)
        g = p.ravel()
        out = np.empty(g.size)
        for i in range(0, g.size, self.CHUNK):
            out[i:i + self.CHUNK] = self._pdf(g[i:i + self.CHUNK])
        return out.reshape(p.shape)

    def _pdf(self, g):
        x, h, m = self.x, self.h, self.n_blocks
        t = (g - x[0]) / h
        B = np.clip(np.floor(t), -2, m + 1).astype(np.int64)     # block of each evaluation point ...
        d = t - (B + 0.5)                                       # ... and its distance from the block centre / h
        # the window (g - h, g + h) only meets the blocks B - 1, B, B + 1, i.e. the observations
        # [first, s1), [s1, s2), [s2, last); inside them the window is [lo, hi)
        first = self.start[np.clip(B - 1, 0, m)]
        s1, s2 = self.start[np.clip(B, 0, m)], self.start[np.clip(B + 1, 0, m)]
        last = self.start[np.clip(B + 2, 0, m)]
        lo = np.clip(np.searchsorted(x, g - h, side="right"), first, s1)
        hi = np.clip(np.searchsorted(x, g + h, side="left"), s2, last)
        # power sums over the window of w_i = (x_i - centre of block B) / h
        sums = self._cum_last[hi] + self._cum_d2[s2] + self._cum_d1[s1] - self._cum_first[lo]
        # (1 - (d - w)^2)^3 = ((1 - d^2) + 2 d w - w^2)^3: coefficients of the powers of w
        q = np.stack((1.0 - d * d, 2.0 * d, -np.ones_like(d)), axis=1)
        coef = q
        for _ in range(POWER - 1):
            new = np.zeros((g.size, coef.shape[1] + 2))
            for k in range(3):
                new[:, k:k + coef.shape[1]] += coef * q[:, k:k + 1]
            coef = new
        out = NORM * np.sum(coef * sums, axis=1) / (self.n * h)
        return np.where(hi > lo, np.maximum(out, 0.0), 0.0)
