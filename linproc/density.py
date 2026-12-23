"""
The three densities of the simulation study, all with mean zero and variance one:

    student_t(4.5)     f_1, the true innovation density: t_4.5 scaled to unit variance
    skew_t(4.5, 1)     f_2, the skew-t of Azzalini and Capitanio (2003) with 4.5 degrees of
                       freedom and shape parameter 1, with location and scale such that the
                       mean is zero and the variance is one
    gaussian()         f_3 = N(0, 1)

With t_df and T_{df+1} the Student-t density and distribution function, the skew-t is the
density of xi + omega Z, where Z has density

    2 t_df(z) T_{df+1}( a z sqrt((df + 1) / (df + z^2)) ).
"""
import numpy as np
import scipy.stats as sts
from scipy.integrate import quad
from scipy.special import gammaln, stdtr


_INT_POWER = {}                 # values of Density.int_power already computed, by (name, p)


class Density:
    """A density: name, pdf(x), and the integrals of its powers used by the test."""

    def __init__(self, name, pdf, rvs=None, centre=0.0):
        self.name, self.pdf, self._rvs, self.centre = name, pdf, rvs, centre

    def rvs(self, size, rng):
        return self._rvs(size, rng)

    def int_power(self, p):
        """int f(x)^p dx over the real line (split at `centre`)."""
        if (self.name, p) not in _INT_POWER:
            opt = dict(epsabs=1e-11, epsrel=1e-9, limit=400)
            f = lambda x: self.pdf(x) ** p  # noqa: E731
            _INT_POWER[self.name, p] = float(quad(f, -np.inf, self.centre, **opt)[0] + quad(f, self.centre, np.inf, **opt)[0])
        return _INT_POWER[self.name, p]

    def int_power_on(self, p, a, b):
        """int_a^b f(x)^p dx."""
        return float(quad(lambda x: self.pdf(x) ** p, a, b, limit=200)[0]) if b > a else 0.0


def student_t(df):
    scale = np.sqrt(1.0 / (df / (df - 2.0)))                   # the variance of t_df is df / (df - 2)
    dist = sts.t(df=df)
    return Density(f"t{df:g}", lambda x: dist.pdf(np.asarray(x, dtype=float) / scale) / scale,
                   lambda size, rng: scale * dist.rvs(size=size, random_state=rng))


def gaussian():
    return Density("N(0,1)", lambda x: sts.norm.pdf(np.asarray(x, dtype=float)))


def skew_t(df, a):
    delta = a / np.sqrt(1.0 + a ** 2)
    mean_z = delta * np.sqrt(df / np.pi) * np.exp(gammaln((df - 1) / 2) - gammaln(df / 2))
    omega = 1.0 / np.sqrt(df / (df - 2.0) - mean_z ** 2)       # unit variance
    xi = -omega * mean_z                                       # zero mean
    const = 2.0 / omega * np.exp(gammaln((df + 1) / 2) - gammaln(df / 2)) / np.sqrt(df * np.pi)

    def pdf(x):
        z = (np.asarray(x, dtype=float) - xi) / omega
        return (const * (1.0 + z * z / df) ** (-(df + 1.0) / 2.0)
                * stdtr(df + 1.0, a * z * np.sqrt((df + 1.0) / (df + z * z))))

    return Density(f"skew-t{df:g}({a:g})", pdf, centre=xi)
