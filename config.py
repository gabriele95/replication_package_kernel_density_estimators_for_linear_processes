"""
All the settings of the paper, in one place.  Section and table numbers refer to the paper.
"""
import os

from linproc.density import gaussian, skew_t, student_t

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(ROOT, "data", "LNS13026637.csv")
OUTPUT = os.path.join(ROOT, "output")                  # created by the scripts

# ----------------------------------------------------------------------------- Section 6: simulation study
# (1 - PHI_0 L)(1 - THETA_0 L^{-1}) y_t = eta_t
PHI_0, THETA_0 = 0.7, 0.8
F1 = student_t(4.5)                                    # innovations: t_4.5 with unit variance
F2 = skew_t(4.5, 1.0)                                  # skew-t with mean zero and unit variance
F3 = gaussian()                                        # N(0, 1)

S = 10_000                                             # replications
T_GRID = [500, 1000, 2000, 3000, 5000]                 # sample sizes; T uses the first T values of one series of length 5000
SEED_TABLES_1_2 = 42                                   # Tables 1 and 2 use the same realizations
SEED_TABLE_3 = 12345                                   # Table 3 uses a different set of realizations

GCOV_SIMULATION = dict(moments="bounded", H=10)        # g = (u, u^2 / (9 + u^2))

KDE_C, KDE_ALPHA = 2.7, 1 / 5                          # Tables 1-2: h = 2.7 n^(-1/5), n = T - 2 residuals
CONDITIONING_VALUES = [-4.0, -2.0, 0.0, 2.0, 4.0]      # Table 2: values of v_{t-1}

TEST_C = [1.35, 1.0, 0.65, 0.35]                       # Tables 3 and 5: h = c n^(-alpha)
TEST_ALPHA = 0.28
TEST_NU = 2
LEVEL = 0.05

FIGURE1_T, FIGURE1_SEED = 500, 42

# ----------------------------------------------------------------------------- Section 7: application
P_MAX = 10                                             # AR order chosen by AICc among p = 1, ..., 10
GCOV_APPLICATION = dict(moments="powers", H=5)         # g = (u, u^2, u^3, u^4)
GCOV_APPLICATION_STARTS = dict(n_random=10, n_keep=6)  # starting values of the minimisation
GRID_HALF_WIDTH, GRID_POINTS = 30, 4001                # imputation densities: interpolation +/- 30 sigma_AR, 4001 points
