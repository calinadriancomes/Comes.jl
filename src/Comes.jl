"""
    Comes

COMES — COx with MEmory via Stable subordinators: recurrent events with memory, regression on an operational clock.

Each subject's events form a Poisson process run on its own random operational clock, the inverse α-stable
subordinator, with the covariates acting on the operational rate; α = 1 is the Andersen–Gill model. `Comes.jl` is the
Julia core of the project: the Mittag-Leffler law and the maximum likelihood estimator `fit_memory`, the one-sided
stable law with the tables used by the forward filter, and the forward-filter likelihood of the flexible operational
baseline with its fit `fit_memcox`. Every function is validated against the Python package `comes`. Derivatives come
from automatic differentiation (ForwardDiff.jl): exact in every parameter for `fit_memory`, and exact in the baseline
rates and the regression coefficients for the filter (α enters the filter through tabulated stable kernels and is
handled by central differences).

Since session 31 it also has the competitors of the memory model on exact times (`fit_frailty_gamma`,
`fit_nhpp_weibull`), the Vuong test (`vuong`) and the combined memory + frailty model (`fit_combined`), and since
session 32 the grid-recorded (occupancy) versions of all of them (`occupancy_from_cohort`, `fit_rounded_ml`,
`fit_rounded_gamma`, `fit_rounded_nhpp`, `fit_combined` on an `Occupancy`), so that the Python, R and Julia packages run
the same models. Since session 38 it also has the Weibull gap-time model with frailty (`fit_weibull_gap_frailty`), the
two diagnostics of the protocol (`frailty_diagnostic`, parametric; `exchangeability_test`) and the simulators
(`simulate`, `simulate_mmpp`, `simulate_hawkes`) with their closed-form moments.

Start with `example_cohort()`, `fit_memory` and `fit_memcox`; the manual is in `docs/`.
"""
module Comes

using LinearAlgebra
import SpecialFunctions
using SpecialFunctions: gamma, loggamma, gamma_inc, gamma_inc_inv
using QuadGK: gauss
using FFTW
using ForwardDiff
using Optim
using Printf
import Random

export RecurrentData, read_cohort_csv, gap_arrays, example_cohort
export spectral_grid, MittagLeffler, ml_sf, ml_pdf, loglik_obs, fit_memory
export StableOneSided, stable_cdf, stable_pdf, stable_H, stable_table, G_fast, H_fast
export OperationalGrid, FilterCohort, piecewise_cum, loglik_filter, fit_memcox, fit_memcox_profile
export default_cuts, merge_sparse_cuts, loglik_nhpp_piecewise
export subject_design, loglik_frailty_gamma, loglik_nhpp_weibull, fit_frailty_gamma, fit_nhpp_weibull, vuong
export ExactData, loglik_combined_exact, chibar2_weights, fit_combined
export Occupancy, occupancy_from_cohort, gauss_jacobi, EFun, efun_e, efun_ep, efun_divdiff, ml_transition
export loglik_poisson_occ, loglik_rounded_ml, loglik_rounded_gamma, loglik_rounded_nhpp, fit_poisson_occ
export fit_rounded_ml, fit_rounded_gamma, fit_rounded_nhpp, loglik_combined_occ
export gauss_legendre, genlaguerre_nodes, loglik_mmpp, loglik_rounded_mmpp, mmpp_count_pmf, fit_mmpp, fit_rounded_mmpp
export ag_fit, first_event_fit, tournament, verdict4, verdict_switching, persistence, stationarity, tail_flag, default_strata
export describe_cohort, coarsening_test, analyze, report, bootstrap_alpha_given_theta, CODES_0_3
export gap_design, loglik_weibull_gap, fit_weibull_gap_frailty, frailty_diagnostic, complete_gaps, triplet_contrasts
export exchangeability_test, tau_for_mean_events, positive_stable, simulate, simulate_mmpp, mmpp_moments
export simulate_hawkes, hawkes_moments

include("data.jl")
include("mittagleffler.jl")
include("fit_memory.jl")
include("stable.jl")
include("filter.jl")
include("fit_memcox.jl")
include("competitors.jl")
include("combined.jl")
include("occupancy.jl")
include("combined_occ.jl")
include("mmpp.jl")
include("ag.jl")
include("analysis.jl")
include("gaptime.jl")
include("simulate.jl")

end # module
