"""
Table 1: average L_1- and L_2-distance between the KDE of the innovations and the true density f_1.

For each replication and sample size T:
  1. simulate y_t and estimate (phi, theta) by GCov;
  2. compute the residuals with the true parameters (infeasible) and with the estimates (feasible);
  3. compute the KDE of each set of residuals and its L_nu-distance from f_1, nu = 1, 2.
"""
import numpy as np
import pandas as pd

from common import config, options, output_folder, simulations, write_table
from linproc.gcov import gcov
from linproc.kernel import KDE, bandwidth
from linproc.mar import mar_residuals, mar_simulate

GRID = np.linspace(-25, 25, 5001)                      # integration grid of the distances


def one_replication(rng):
    """Array (T, nu, parameters), parameters = true, GCov."""
    y, _ = mar_simulate(max(config.T_GRID), [config.PHI_0], [config.THETA_0], config.F1, rng)
    out = np.empty((len(config.T_GRID), 2, 2))
    for i, T in enumerate(config.T_GRID):
        fit = gcov(y[:T], 1, 1, **config.GCOV_SIMULATION)
        for k, (phi, theta) in enumerate([([config.PHI_0], [config.THETA_0]), (fit["phi"], fit["theta"])]):
            _, eta = mar_residuals(y[:T], phi, theta)
            f_hat = KDE(eta, bandwidth(eta.size, config.KDE_C, config.KDE_ALPHA))
            error = np.abs(f_hat.pdf(GRID) - config.F1.pdf(GRID))
            out[i, :, k] = np.trapezoid(error, GRID), np.sqrt(np.trapezoid(error ** 2, GRID))
    return out


def latex(d):
    rows = [f"{r.T} & {r.L1_true:.4f} & {r.L2_true:.4f} & {r.L1_gcov:.4f} & {r.L2_gcov:.4f} \\\\" for r in d.itertuples()]
    return "\n".join([
        r"\begin{tabular}{c cc cc}", r"\hline",
        r"& \multicolumn{2}{c}{KDE $\bgamma_0$} & \multicolumn{2}{c}{KDE $\hat \bgamma_T$ } \\",
        r"\cline{2-3} \cline{4-5}",
        r"\(T\) & \(L_1\) & \(L_2\) & \(L_1\) & \(L_2\) \\", r"\hline", *rows, r"\hline", r"\end{tabular}"])


def main():
    args = options(__doc__).parse_args()
    mean = simulations(args, "table1", one_replication, config.SEED_TABLES_1_2).mean(axis=0, dtype=float)
    d = pd.DataFrame(dict(T=config.T_GRID, L1_true=mean[:, 0, 0], L2_true=mean[:, 1, 0],
                          L1_gcov=mean[:, 0, 1], L2_gcov=mean[:, 1, 1]))
    write_table(output_folder(args), "table1_kde_distance", d, latex(d))


if __name__ == "__main__":
    main()
