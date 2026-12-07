# Function index across languages

The three packages use the same names wherever the languages allow. The Python package is the complete
implementation. The Julia package has the memory model, the flexible baseline, the competitors, the grid-recorded data, the
analysis protocol, the gap-time model, the diagnostics and the simulators, with exact derivatives by automatic differentiation wherever the likelihood allows. The R package
has the models, the protocol, the diagnostics and the simulators, with its numerical core in C++; its names follow R
conventions (`d`/`p`/`r` prefixes for distributions, S3 methods for printing), and names in parentheses are planned.

| task | Python (`comes`) | Julia (`Comes.jl`) | R (`comes`; planned names in parentheses) |
|---|---|---|---|
| cohort format | dict of arrays | `RecurrentData` | data frame and formula `Surv(start, stop, event) ~ x + cluster(id)`; `comes_cohort` |
| example data | `example_cohort()` | `example_cohort()` | `example_cohort` (data set) |
| read a cohort from CSV | — | `read_cohort_csv` | `read.csv` |
| memory model, constant baseline | `fit_memory` | `fit_memory` | `fit_memory` |
| memory model, flexible baseline | `fit_memcox` | `fit_memcox`, `fit_memcox_profile`, `default_cuts`, `merge_sparse_cuts`, `loglik_nhpp_piecewise` | `fit_memcox` |
| memory + gamma frailty | `fit_combined` | `fit_combined` (exact times, or an `Occupancy`), `loglik_combined_exact`, `loglik_combined_occ` | `fit_combined` (exact times, or occupancy with `Delta`) |
| Mittag-Leffler law | `MittagLeffler(α).sf`, `.pdf` | `MittagLeffler`, `ml_sf`, `ml_pdf` | `pmittag`, `dmittag`, `rmittag`, `ml_spectral_grid` |
| one-sided stable law | — (internal) | `StableOneSided`, `stable_cdf`, `stable_pdf` | — |
| log-likelihoods | — (internal) | `loglik_obs`, `loglik_filter` | `loglik_memory`, `loglik_frailty_gamma`, `loglik_nhpp_weibull` |
| analysis protocol | `analyze`, `report` | `analyze`, `report` (English) | `analyze` with its `print` report; `print`, `summary`, `coef`, `vcov`, `confint`, `logLik` methods for fits |
| the codes of version 0.3.0 | `CODES_0_3` | `CODES_0_3` | `CODES_0_3` |
| bootstrap of α = 1 given θ | `bootstrap_alpha_given_theta` | `bootstrap_alpha_given_theta` | `bootstrap_alpha_given_theta` |
| gamma frailty | `fit_frailty_gamma` | `fit_frailty_gamma`, `loglik_frailty_gamma` | `fit_frailty_gamma` |
| Weibull trend | `fit_nhpp_weibull` | `fit_nhpp_weibull`, `loglik_nhpp_weibull` | `fit_nhpp_weibull` |
| switching risk (MMPP + gamma) | `fit_mmpp`, `loglik_mmpp`, `mmpp_count_pmf` | `fit_mmpp`, `loglik_mmpp`, `mmpp_count_pmf` | `fit_mmpp`, `loglik_mmpp`, `mmpp_count_pmf` |
| Weibull gap times with frailty | `fit_weibull_gap_frailty` | `fit_weibull_gap_frailty`, `loglik_weibull_gap` | `fit_weibull_gap_frailty` |
| Andersen–Gill | `ag_fit` | `ag_fit` | `survival::coxph` |
| Cox model for the first event | `first_event_fit` | `first_event_fit` | `survival::coxph` |
| Vuong test | `vuong` | `vuong` | `vuong` |
| grid-recorded data | `occupancy_from_cohort`, `fit_rounded_ml`, `fit_rounded_gamma`, `fit_rounded_nhpp`, `fit_rounded_mmpp`, `loglik_rounded_mmpp` | `occupancy_from_cohort`, `fit_rounded_ml`, `fit_rounded_gamma`, `fit_rounded_nhpp`, `fit_rounded_mmpp`, `loglik_rounded_ml`, `loglik_rounded_gamma`, `loglik_rounded_nhpp`, `loglik_rounded_mmpp`, `ml_transition` | `occupancy_from_cohort`, `fit_rounded_ml`, `fit_rounded_gamma`, `fit_rounded_nhpp`, `fit_rounded_mmpp`, `loglik_rounded_mmpp` |
| diagnostics | `exchangeability_test`, `frailty_diagnostic` | `exchangeability_test`, `triplet_contrasts`, `frailty_diagnostic` (parametric) | `exchangeability_test`, `frailty_diagnostic` (semiparametric by default, through `survival::coxph`; `method = "parametric"` as in Python) |
| simulation | `simulate`, `simulate_cohort`, `simulate_mmpp`, `simulate_hawkes`, `hawkes_moments`, `tau_for_mean_events` | `simulate`, `simulate_mmpp`, `simulate_hawkes`, `mmpp_moments`, `hawkes_moments`, `tau_for_mean_events`, `positive_stable` (each returns the cohort as `data` with the per-subject counts and frailties) | `simulate_events` (the name `simulate` would mask the generic `stats::simulate`), `simulate_mmpp`, `tau_for_mean_events` |
| real data sets | `load_bladder1`, `load_cgd`, `load_rhdnase`, `load_kidney` | `read_cohort_csv` on the common files of the three-environment test | `bladder_recurrences`, `cgd_infections`, `rhdnase_exacerbations`, `kidney_infections` (from `survival`) |

Results agree across implementations: `Comes.jl` reproduces the Python log-likelihoods to twelve decimals with the
direct convolution (`test/runtests.jl`), and the Python Andersen–Gill fit reproduces `survival::coxph` with Breslow ties.
The R package reproduces the Python Mittag-Leffler law to 1e-15 and the log-likelihoods at fixed parameters to 1e-13;
its estimates agree to the optimizer's tolerance (`r/comes/tests/testthat/`).
