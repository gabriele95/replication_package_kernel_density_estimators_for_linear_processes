# Replication package

**Asymptotics for L_ν-norms of kernel density estimators for two-sided linear processes with
applications to testing, prediction, and imputation**
Leopoldo Catania and Gabriele Mingoli (Aarhus University, CoRE)

This repository reproduces all the tables and figures of the paper, and the numbers quoted in the text of the
empirical illustration.

## Quick start

Python 3.12 is required. In a terminal:

```bash
git clone https://github.com/gabriele95/replication_package_kernel_density_estimators_for_linear_processes.git
cd replication_package_kernel_density_estimators_for_linear_processes
python3.12 -m venv .venv
source .venv/bin/activate            # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py --n-jobs 4
```

The last command runs everything: about 6 hours with 4 workers on a laptop, almost all for the Monte Carlo study behind
Tables 1–3 (10,000 replications). The results are written to `output/`, which is created by the scripts.

Two faster options:

```bash
python scripts/section7_application.py      # the empirical illustration only: a few seconds
python run_all.py --S 40                    # everything, with 40 replications in Tables 1–3: a few minutes
```

Tables 1–3 of a run with a different number of replications are written to `output_S<S>/`, and they are not those of the
paper. Each replication has its own random stream, so the results do not depend on the number of workers.

## Where each result comes from

| Paper | Script in `scripts/` | Output in `output/` |
|---|---|---|
| Figure 1, simulated path | `section6_figure1.py` | `figures/figure1_simulated_yt.pdf` |
| Table 1, distance of the KDE from the true density | `section6_table1.py` | `tables/table1_kde_distance` |
| Table 2, distance of the predictive density from the true one | `section6_table2.py` | `tables/table2_predictive_density` |
| Table 3, rejection rates of the L_ν test | `section6_table3.py` | `tables/table3_test` |
| Figure 2, unemployment series | `section7_application.py` | `figures/figure2_series.pdf` |
| Table 4, parameter estimates | `section7_application.py` | `tables/table4_estimates` |
| Table 5, test of Gaussianity | `section7_application.py` | `tables/table5_normality` |
| Figure 3, imputation densities | `section7_application.py` | `figures/figure3_imputation_density.pdf` |
| Table 6, summary of the imputation densities | `section7_application.py` | `tables/table6_imputation` |
| Numbers in the text of Sections 7 and 8 | `section7_application.py` | `tables/section7_text.txt` |

Each table is saved as `.tex` (the `tabular` of the paper) and as `.csv` (full precision). The results of the single
replications are saved in `output/simulations/`. Every script can also be run alone, e.g.
`python scripts/section6_table1.py --n-jobs 4`; `--help` lists the options of the Section 6 table scripts.

## Structure

```
├── README.md
├── requirements.txt          package versions
├── run_all.py                runs everything
├── config.py                 ALL the settings of the paper: design, seeds, bandwidths, GCov choices
├── data/
│   └── LNS13026637.csv       the unemployment series (see "Data")
├── linproc/                  the methods of the paper, one module per object
│   ├── kernel.py             triweight kernel, bandwidth rules, KDE                      Section 3
│   ├── lnu_test.py           L_ν specification test                                      Section 3
│   ├── predictive.py         predictive density                                          Section 4
│   ├── imputation.py         imputation density                                          Section 5, Supplement D
│   ├── density.py            unit-variance t, skew-t and Gaussian densities              Section 6
│   ├── mar.py                MAR(r,s): simulation, residuals; AR(p) by OLS; AICc         Sections 6–7
│   ├── gcov.py               Generalized Covariance estimator, standard errors           Sections 6–7
│   ├── mle.py                Student-t MLE, used only as a starting value of GCov
│   └── montecarlo.py         random streams and parallel loop
├── scripts/                  one script per table or figure of Section 6, one for Section 7
└── tests/
    └── test_linproc.py       the library against direct or closed-form computations
```

A good order for reading the code is `config.py`, then `scripts/section6_table1.py`, then the modules of `linproc/`
that it imports.

## Settings

| | Simulation study (Section 6) | Application (Section 7) |
|---|---|---|
| Model | MAR(1,1), φ₀ = 0.7, θ₀ = 0.8, unit-variance t₄.₅ | AR(3) by AICc; MAR(2,1) by the GCov objective |
| GCov transformations | u, u²/(9 + u²) | u, u², u³, u⁴ |
| GCov lags | H = 10 | H = 5 |
| KDE bandwidth | 2.7 n^(−1/5) | 3.16 σ̂ n^(−1/5) |
| Test bandwidth | c n^(−0.28), c = 1.35, 1, 0.65, 0.35 | the same, on standardized residuals |
| Seeds | 42 (Tables 1–2), 12345 (Table 3), 42 (Figure 1) | none needed (fixed seed for the random starting values) |

Implementation details that are useful to know:

* **GCov.** The transformations are applied to the residuals divided by their standard deviation. For the powers
  used in the application this leaves the objective unchanged. The objective has several local minima, so it is minimized
  from many starting values (`gcov.py`, `mar.mar_starts`); the true parameters are never used as a starting value.
* **Table 2.** The "true" predictive density uses the true f_η and γ₀, and approximates the marginal density of v_t by the
  average over the v_t of the same replication, as the estimator does.
* **Table 6.** The modes of the two kernel-based densities are maxima over a grid with step 0.86 (thousand persons).

## Data

`data/LNS13026637.csv`: unemployment level, job losers who completed temporary jobs, thousands of persons, monthly,
seasonally adjusted, January 1994 to October 2026. Source: U.S. Bureau of Labor Statistics, Current Population Survey,
retrieved from FRED, <https://fred.stlouisfed.org/series/LNS13026637>, in November 2026. October 2025 is empty: the
household data of that month were never collected. The file is included because later releases may be revised.

## Computing environment

The results of the paper were obtained with Python 3.12.10 and the package versions of `requirements.txt` on macOS (Apple
silicon). With the same versions and system the code reproduces the numbers of the tables exactly. On other systems the
last digits of the single replications can differ (by less than 10⁻⁵ in our checks on Linux). No GPU or special hardware
is needed.
