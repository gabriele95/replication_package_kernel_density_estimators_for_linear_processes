"""
linproc: the estimators and the test of the paper, one module per object.

    kernel       triweight kernel, bandwidth rules, KDE                      eq. (4), Section 3
    density      Student-t, Gaussian and skew-t densities                    Section 6
    mar          MAR(r,s): simulation, residuals; AR(p) by OLS, AICc         Sections 6-7
    gcov         Generalized Covariance (GCov) estimator and its s.e.        Sections 6-7
    mle          Student-t approximate MLE, only a starting value of GCov
    lnu_test     the L_nu specification test T_n(f_0)                        Section 3
    predictive   predictive density of v_t given v_{t-1}                     Section 4
    imputation   imputation density of a missing y_t                         Section 5, Supplement D
    montecarlo   random streams and parallel loop of the simulations         Section 6
"""
