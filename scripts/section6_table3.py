"""
Table 3: rejection rates of the L_nu test of H_0: f_eta = f_i at the 5% level, for f_1 (the true
density), f_2 (skew-t) and f_3 (standard normal).

For each replication and sample size T the statistic T(f_i) is computed on the true innovations
(columns gamma_0) and on the GCov residuals (columns gamma_T), for the bandwidths h = c n^(-alpha),
c = 1.35, 1, 0.65, 0.35, with nu = 2.  The test is one-sided, with the asymptotic N(0,1) critical value.
"""
import numpy as np
import pandas as pd

from common import config, options, output_folder, simulations, write_table
from linproc.gcov import gcov
from linproc.lnu_test import critical_value, statistic
from linproc.mar import mar_residuals, mar_simulate

NULLS = [config.F1, config.F2, config.F3]


def one_replication(rng):
    """Array (T, parameters, null density, c) of the statistics, parameters = true, GCov."""
    y, _ = mar_simulate(max(config.T_GRID), [config.PHI_0], [config.THETA_0], config.F1, rng)
    out = np.empty((len(config.T_GRID), 2, len(NULLS), len(config.TEST_C)))
    for i, T in enumerate(config.T_GRID):
        fit = gcov(y[:T], 1, 1, **config.GCOV_SIMULATION)
        for k, (phi, theta) in enumerate([([config.PHI_0], [config.THETA_0]), (fit["phi"], fit["theta"])]):
            _, eta = mar_residuals(y[:T], phi, theta)
            for j, f0 in enumerate(NULLS):
                out[i, k, j] = [statistic(eta, f0, config.TEST_NU, c, config.TEST_ALPHA) for c in config.TEST_C]
    return out


def latex(d):
    nc = len(config.TEST_C)
    c_head = " & ".join(rf"\(c={c:g}\)" for c in config.TEST_C)
    lines = [r"\begin{tabular}{l " + " ".join(["c"] * nc) + r" @{\hspace{1.5em}} " + " ".join(["c"] * nc) + "}", r"\toprule",
             rf"& \multicolumn{{{nc}}}{{c}}{{$\bgamma_0$}} & \multicolumn{{{nc}}}{{c}}{{$\hat \bgamma_T$}} \\",
             rf"\cmidrule(lr){{2-{1 + nc}}} \cmidrule(lr){{{2 + nc}-{1 + 2 * nc}}}",
             rf"\(T\) & {c_head} & {c_head} \\", r"\midrule"]
    for j in range(len(NULLS)):
        lines += [r"\addlinespace"] * (j > 0)
        lines.append(rf"\multicolumn{{{1 + 2 * nc}}}{{l}}{{\(H_0: f_\eta(x) = f_{{{j + 1}}}(x)\)}} \\")
        for T, g in d[d.null == f"f{j + 1}"].groupby("T"):
            lines.append(f"{T} & " + " & ".join(f"{x:.3f}" for x in g.rejection) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def main():
    args = options(__doc__).parse_args()
    stats = simulations(args, "table3", one_replication, config.SEED_TABLE_3)
    rejection = (stats > critical_value(config.LEVEL)).mean(axis=0)
    d = pd.DataFrame([dict(null=f"f{j + 1}", T=T, parameters=par, c=c, rejection=rejection[i, k, j, m])
                      for j in range(len(NULLS)) for i, T in enumerate(config.T_GRID)
                      for k, par in enumerate(("true", "gcov")) for m, c in enumerate(config.TEST_C)])
    write_table(output_folder(args), "table3_test", d, latex(d))


if __name__ == "__main__":
    main()
