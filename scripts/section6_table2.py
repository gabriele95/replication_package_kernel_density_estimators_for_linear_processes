"""
Table 2: average L_1- and L_2-distance between the estimated and the true predictive density of v_t
given v_{t-1} = -4, -2, 0, 2, 4.

For each replication and sample size T the predictive density is computed (linproc/predictive.py)
  - with the true f_eta and the true parameters: the benchmark, called the true density in the paper.  Its
    marginal densities f_v are sample averages over the v_t of the replication, as in the estimator;
  - with the KDE of the residuals and the true parameters (infeasible estimator);
  - with the KDE of the residuals and the GCov estimates (feasible estimator).
"""
import numpy as np
import pandas as pd

from common import config, options, output_folder, simulations, write_table
from linproc.gcov import gcov
from linproc.kernel import KDE, bandwidth
from linproc.mar import mar_residuals, mar_simulate
from linproc.predictive import predictive_density

X0 = np.round(np.arange(-20, 20.0001, 0.1), 6)         # values of v_t: integration grid of the distances
X1 = np.array(config.CONDITIONING_VALUES)              # values of v_{t-1}


def one_replication(rng):
    """Array (T, nu, parameters, v_{t-1}), parameters = true, GCov."""
    y, _ = mar_simulate(max(config.T_GRID), [config.PHI_0], [config.THETA_0], config.F1, rng)
    out = np.empty((len(config.T_GRID), 2, 2, X1.size))
    for i, T in enumerate(config.T_GRID):
        v, _ = mar_residuals(y[:T], [config.PHI_0], [config.THETA_0])
        true_density = predictive_density(X0, X1, v, config.THETA_0, config.F1.pdf)
        fit = gcov(y[:T], 1, 1, **config.GCOV_SIMULATION)
        for k, (phi, theta) in enumerate([(config.PHI_0, config.THETA_0), (fit["phi"][0], fit["theta"][0])]):
            v, eta = mar_residuals(y[:T], [phi], [theta])
            f_hat = KDE(eta, bandwidth(eta.size, config.KDE_C, config.KDE_ALPHA))
            error = np.abs(predictive_density(X0, X1, v, theta, f_hat.pdf) - true_density)
            out[i, 0, k] = np.trapezoid(error, X0, axis=0)
            out[i, 1, k] = np.sqrt(np.trapezoid(error ** 2, X0, axis=0))
    return out


def latex(d):
    n = X1.size
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{\(v_{{t-1}}={v:g}\)}}" for v in X1)
    rules = " ".join(rf"\cmidrule(lr){{{2 + 2 * j}-{3 + 2 * j}}}" for j in range(n))
    lines = [r"\begin{tabular}{c " + " ".join(["cc"] * n) + "}", r"\toprule", "& " + head + r" \\", rules,
             r"\(T\) & " + " & ".join([r"$\bgamma_0$ & $\hat \bgamma_T$"] * n) + r" \\"]
    for nu, panel in ((1, "a"), (2, "b")):
        lines += [r"\midrule", rf"\multicolumn{{{1 + 2 * n}}}{{l}}{{\textit{{Panel {panel}):}} $L_{nu}$}}\\"]
        for T, g in d[d.nu == nu].groupby("T"):
            lines.append(f"{T:<5} & " + " & ".join(f"{r.mean_true:.4f} & {r.mean_gcov:.4f}" for r in g.itertuples()) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def main():
    args = options(__doc__).parse_args()
    mean = simulations(args, "table2", one_replication, config.SEED_TABLES_1_2).mean(axis=0, dtype=float)
    d = pd.DataFrame([dict(T=T, nu=nu, v_lag=x, mean_true=mean[i, j, 0, m], mean_gcov=mean[i, j, 1, m])
                      for i, T in enumerate(config.T_GRID) for j, nu in enumerate((1, 2)) for m, x in enumerate(X1)])
    write_table(output_folder(args), "table2_predictive_density", d, latex(d))


if __name__ == "__main__":
    main()
