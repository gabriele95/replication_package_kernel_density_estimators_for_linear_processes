"""
Section 7: the missing October 2025 observation of the unemployment series LNS13026637.

  Figure 2   the series                                       series_figure()
  Table 4    estimates of the MAR(2,1) and of the AR(3)       estimate_models(), estimates_table()
  Table 5    test of Gaussianity of the AR(3) residuals       normality_table()
  Figure 3   imputation densities of October 2025             imputation_densities(), density_figure()
  Table 6    summary of the imputation densities              imputation_table()

plus the numbers quoted in the text of Sections 7 and 8 (tables/section7_text.txt).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import config, output_folder, write_figure, write_table, write_text
from linproc.gcov import gcov, gcov_se
from linproc.imputation import gaussian_ar_imputation, imputation_density
from linproc.kernel import KDE, silverman_bandwidth
from linproc.lnu_test import p_value, statistic
from linproc.mar import ar_aicc, ar_ols, ar_ols_se, mar_residuals

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False})
STYLE = {"NP-MAR": dict(color="C0", linestyle="-", linewidth=1.6),
         "Gaussian-AR": dict(color="C1", linestyle="-", linewidth=1.6),
         "NP-AR": dict(color="0.55", linestyle="--", linewidth=1.2)}


# ----------------------------------------------------------------------------- data
def load_data():
    """
    The series (thousands of persons) and its missing value.  All the models are estimated on the
    observations before the gap, y_before; the pre-gap sample mean is subtracted from the whole series.
    """
    d = pd.read_csv(config.DATA_FILE, parse_dates=["observation_date"])
    dates, level = d["observation_date"], pd.to_numeric(d["LNS13026637"], errors="coerce").to_numpy(dtype=float)
    missing = np.flatnonzero(np.isnan(level))
    assert missing.size == 1 and dates[missing[0]] == pd.Timestamp("2025-10-01")
    gap = int(missing[0])
    mean = float(np.mean(level[:gap]))
    return dict(dates=dates, level=level, gap=gap, mean=mean, before=level[gap - 1], after=level[gap + 1],
                interpolation=0.5 * (level[gap - 1] + level[gap + 1]),
                y_before=level[:gap] - mean, y_after=level[gap + 1:] - mean)


# ----------------------------------------------------------------------------- estimation (Table 4)
def estimate_models(y):
    """
    1. AR(p) by OLS, p chosen by AICc among 1, ..., 10;
    2. MAR(r, s) by GCov for every r + s = p; the split with the smallest objective is chosen;
    3. KDE of the GCov and of the OLS residuals, with the rule-of-thumb bandwidth.
    """
    aicc = ar_aicc(y, config.P_MAX)
    p = min(aicc, key=aicc.get)
    fits = {(p - s, s): gcov(y, p - s, s, **config.GCOV_APPLICATION, **config.GCOV_APPLICATION_STARTS)
            for s in range(p + 1)}
    r, s = min(fits, key=lambda order: fits[order]["objective"])
    mar = fits[r, s]
    mar["se"] = gcov_se(y, mar["phi"], mar["theta"], **config.GCOV_APPLICATION)
    mar["eta"] = mar_residuals(y, mar["phi"], mar["theta"])[1]
    mar["kde"] = KDE(mar["eta"], silverman_bandwidth(mar["eta"]))
    coef, resid, sigma = ar_ols(y, p)
    ar = dict(phi=coef, resid=resid, sigma=sigma, se=ar_ols_se(y, coef, sigma), kde=KDE(resid, silverman_bandwidth(resid)))
    return dict(p=p, r=r, s=s, aicc=aicc, objectives={k: f["objective"] for k, f in fits.items()}, mar=mar, ar=ar)


def number(x, digits):
    return f"${x:.{digits}f}$" if x < 0 else f"{x:.{digits}f}"


def estimates_table(m):
    r, s, p, mar, ar = m["r"], m["s"], m["p"], m["mar"], m["ar"]
    rows = []
    for j in range(p):
        rows.append(dict(parameter=f"phi_{j + 1}", MAR=mar["phi"][j] if j < r else np.nan, MAR_se=mar["se"][j] if j < r else np.nan,
                         AR=ar["phi"][j], AR_se=ar["se"][j]))
    for j in range(s):
        rows.append(dict(parameter=f"theta_{j + 1}", MAR=mar["theta"][j], MAR_se=mar["se"][r + j], AR=np.nan, AR_se=np.nan))
    d = pd.DataFrame(rows)
    cell = lambda x, se: "" if np.isnan(x) else f"{number(x, 3)} ({se:.3f})"  # noqa: E731
    lines = [r"\begin{tabular}{lcc}", r"\toprule", rf" & MAR({r},{s}) & AR({p})  \\", r"\midrule"]
    for row in d.itertuples():
        name, j = row.parameter.split("_")
        lines.append(rf"$\{name}_{{{j}}}$ & {cell(row.MAR, row.MAR_se)} & {cell(row.AR, row.AR_se)} \\")
    return d, "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


# ----------------------------------------------------------------------------- Gaussianity (Table 5)
def normality_table(m):
    """
    H_0: the innovations are N(0, sigma^2), sigma unknown.  The statistic is T(f_0) with f_0 = N(0,1)
    on the OLS residuals of the AR(3) divided by their sample standard deviation.
    """
    nu, alpha, resid = config.TEST_NU, config.TEST_ALPHA, m["ar"]["resid"]
    sigma = resid.std()
    t = np.array([statistic(resid / sigma, config.F3, nu, c, alpha) for c in config.TEST_C])
    d = pd.DataFrame(dict(c=config.TEST_C, statistic=t, p_value=[p_value(x) for x in t], sigma=sigma, n=resid.size))
    stars = lambda q: "***" if q < 0.01 else "**" if q < 0.05 else "*" if q < 0.10 else ""  # noqa: E731
    stat = [number(r.statistic, 2) + (f"$^{{{stars(r.p_value)}}}$" if stars(r.p_value) else "") for r in d.itertuples()]
    k = len(d)
    return d, "\n".join([
        r"\begin{tabular}{l" + "c" * k + "}", r"\toprule",
        rf" \multicolumn{{{k + 1}}}{{c}}{{$\nu = {nu}$, $\alpha = {alpha:g}$}}   \\", rf"\cmidrule(lr){{1-{k + 1}}}",
        "$c$ & " + " & ".join(f"{c:g}" for c in d.c) + r"   \\", r"\midrule",
        rf"\multicolumn{{{k + 1}}}{{l}}{{\textit{{AR({m['p']}) residuals, $\hat\sigma_T = {sigma:.2f}$, $n = {resid.size}$}}}} \\",
        "$T_n(f_0)$ & " + " & ".join(stat) + r"  \\",
        " & " + " & ".join(f"({q:.3f})" for q in d.p_value) + r"   \\", r"\bottomrule", r"\end{tabular}"])


# ----------------------------------------------------------------------------- imputation (Figure 3, Table 6)
def imputation_densities(data, m):
    """The three densities on a common grid of values of the series (thousands)."""
    mar, ar = m["mar"], m["ar"]
    grid = data["interpolation"] + ar["sigma"] * np.linspace(-config.GRID_HALF_WIDTH, config.GRID_HALF_WIDTH, config.GRID_POINTS)
    x, before, after = grid - data["mean"], data["y_before"], data["y_after"]      # the models are for the demeaned series
    mu, sd = gaussian_ar_imputation(before, after, ar["phi"], ar["sigma"])
    return grid, {
        f"NP-MAR({m['r']},{m['s']})": imputation_density(x, before, after, mar["phi"], mar["theta"], mar["kde"].pdf),
        f"Gaussian-AR({m['p']})": np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)),
        f"NP-AR({m['p']})": imputation_density(x, before, after, ar["phi"], [], ar["kde"].pdf),
    }, mu + data["mean"]


def cumulative(grid, dens):
    return np.concatenate(([0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(grid))))


def imputation_table(grid, densities, gaussian_mean):
    """
    Mean, quantiles and mode.  The modes of the two kernel-based densities are maxima over the grid, whose step
    is 0.86 thousand persons; the mode of the Gaussian density is its mean.
    """
    rows = []
    for model, dens in densities.items():
        cdf = cumulative(grid, dens)
        q05, median, q95 = np.interp([0.05, 0.5, 0.95], cdf, grid)
        mode = gaussian_mean if model.startswith("Gaussian") else grid[np.argmax(dens)]
        rows.append(dict(model=model, mean=np.trapezoid(grid * dens, grid), median=median, mode=mode, q05=q05, q95=q95,
                         width90=q95 - q05))
    d = pd.DataFrame(rows)
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule", r"Model & Mean & Median & Mode & 5\% & 95\% & Width 90\% \\", r"\midrule"]
    lines += [r.model + " & " + " & ".join(f"{x:.1f}" for x in r[2:]) + r" \\" for r in d.itertuples()]
    return d, "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


# ----------------------------------------------------------------------------- figures
def series_figure(data):
    """Figure 2: the whole series (top) and from January 2024 (bottom); the dashed line is the missing value."""
    dates, level, gap_date = data["dates"], data["level"], data["dates"][data["gap"]]
    day = lambda k: pd.Timedelta(days=k)  # noqa: E731
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.5, 5.0), gridspec_kw=dict(height_ratios=(1.25, 1), hspace=0.32))
    top.plot(dates, level, color="0.15", linewidth=0.9, label="LNS13026637")
    bottom.plot(dates, level, color="0.15", linewidth=1.1, marker="o", markersize=2.5)
    for ax in (top, bottom):
        ax.axvline(gap_date, color="C3", linestyle="--", linewidth=1.0, label="Oct 2025 (missing)")
        ax.set_ylabel("Thousands of persons")
    top.set_xlim(dates.iloc[0] - day(60), dates.iloc[-1] + day(60))
    top.xaxis.set_major_locator(mdates.YearLocator(5))
    top.xaxis.set_minor_locator(mdates.YearLocator(1))
    top.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    top.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, columnspacing=1.5,
               handlelength=2.2, borderaxespad=0.0)
    start = pd.Timestamp("2024-01-01")
    bottom.set_xlim(start - day(17), dates.iloc[-1] + day(20))
    recent = level[(dates >= start).to_numpy()]
    lo, hi = np.nanmin(recent), np.nanmax(recent)
    bottom.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
    bottom.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    bottom.xaxis.set_minor_locator(mdates.MonthLocator())
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    bottom.set_title(f"Jan 2024 to {dates.iloc[-1]:%b %Y}", loc="left", fontsize=8, color="0.3", pad=3)
    return fig


def density_figure(data, grid, densities):
    """Figure 3, with the observed values before and after the gap and their linear interpolation."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    lines = {}
    for model, dens in reversed(densities.items()):            # the NP-MAR density is drawn on top
        lines[model], = ax.plot(grid, dens, label=model, **STYLE[model.split("(")[0]])
    reference = [ax.axvline(data["before"], color="0.3", linestyle=":", linewidth=1.1, label=f"Sep 2025 ({data['before']:g})"),
                 ax.axvline(data["after"], color="0.3", linestyle="-.", linewidth=1.0, label=f"Nov 2025 ({data['after']:g})"),
                 ax.axvline(data["interpolation"], color="black", linewidth=0.7,
                            label=f"linear interpolation ({data['interpolation']:g})")]
    limits = [np.interp([0.005, 0.995], cumulative(grid, dens), grid) for dens in densities.values()]
    lo, hi = np.min(limits), np.max(limits)
    ax.set_xlim(lo - 0.03 * (hi - lo), hi + 0.03 * (hi - lo))
    ax.set_ylim(0, None)
    ax.set_ylim(0, 1.12 * ax.get_ylim()[1])
    ax.set_xlabel("Thousands of persons")
    ax.set_ylabel("Density")
    box = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
    ax.add_artist(ax.legend(handles=[lines[model] for model in densities], loc="upper left", **box))
    ax.legend(handles=reference, loc="upper right", **box)
    return fig


# ----------------------------------------------------------------------------- numbers in the text
def text_numbers(data, m, normality, imputation, grid, densities):
    above = {model: 1 - np.interp(data["before"], grid, cumulative(grid, dens)) for model, dens in densities.items()}
    objectives = ", ".join(f"MAR({r},{s}) {v:.4f}" for (r, s), v in sorted(m["objectives"].items(), key=lambda k: k[1]))
    return "\n".join([
        f"Pre-gap sample: T = {data['gap']} ({data['dates'][0]:%b %Y} to {data['dates'][data['gap'] - 1]:%b %Y}), mean {data['mean']:.1f}",
        f"AR order chosen by AICc (p <= {config.P_MAX}): p = {m['p']}",
        f"GCov objective by model: {objectives}",
        f"Selected model: MAR({m['r']},{m['s']})",
        f"KDE bandwidths: {m['mar']['kde'].h:.2f} (GCov residuals), {m['ar']['kde'].h:.2f} (OLS residuals)",
        "p-values of the test of Gaussianity: " + ", ".join(f"{r.p_value:.4f} (c = {r.c:g})" for r in normality.itertuples()),
        f"Observed values: September 2025 {data['before']:g}, November 2025 {data['after']:g}; linear interpolation {data['interpolation']:g}",
        f"Largest difference between the imputation means: {1000 * np.ptp(imputation['mean']):.0f} persons",
        f"Width of the 90% intervals: {1000 * imputation.width90.min():.0f} to {1000 * imputation.width90.max():.0f} persons",
        f"Probability of a value above {data['before']:g}: " + ", ".join(f"{model} {100 * q:.1f}%" for model, q in above.items())])


def main():
    out = output_folder()
    data = load_data()
    write_figure(out, "figure2_series", series_figure(data))
    m = estimate_models(data["y_before"])
    write_table(out, "table4_estimates", *estimates_table(m))
    normality, tex = normality_table(m)
    write_table(out, "table5_normality", normality, tex)
    grid, densities, gaussian_mean = imputation_densities(data, m)
    write_figure(out, "figure3_imputation_density", density_figure(data, grid, densities))
    imputation, tex = imputation_table(grid, densities, gaussian_mean)
    write_table(out, "table6_imputation", imputation, tex)
    text = text_numbers(data, m, normality, imputation, grid, densities)
    write_text(out, "section7_text.txt", text)
    print("\n" + text)


if __name__ == "__main__":
    main()
