"""
    Comes

COMES — COx with MEmory via Stable subordinators: recurrent events with memory, regression on an operational clock.

Each subject's events form a Poisson process run on its own random operational clock, the inverse α-stable
subordinator, with the covariates acting on the operational rate; α = 1 is the Andersen–Gill model. The package has:

- the memory model: the Mittag-Leffler law and the maximum likelihood estimator `fit_memory`, and the flexible
  operational baseline `fit_memcox` (the one-sided stable law and the forward-filter likelihood);
- its competitors on exact times: gamma frailty (`fit_frailty_gamma`), Weibull trend (`fit_nhpp_weibull`), the combined
  memory + frailty model (`fit_combined`), the switching risk (`fit_mmpp`), and the Vuong test (`vuong`);
- the same models on grid-recorded (occupancy) data (`occupancy_from_cohort`, `fit_rounded_ml`, `fit_rounded_gamma`,
  `fit_rounded_nhpp`, `fit_combined` on an `Occupancy`, `fit_rounded_mmpp`);
- the analysis protocol `analyze`, which decides between the models, with its `report`;
- the Weibull gap-time model with frailty (`fit_weibull_gap_frailty`), the frailty diagnostic (`frailty_diagnostic`,
  parametric) and the exchangeability test (`exchangeability_test`);
- the simulators (`simulate`, `simulate_mmpp`, `simulate_hawkes`) with their closed-form moments.

Derivatives come from automatic differentiation (ForwardDiff.jl) wherever the likelihood allows. The same models are
implemented in the Python and R packages `comes`, and every function is validated against the Python package.

Start with `example_cohort()`, `fit_memory` and `analyze`; the manual is at
https://calinadriancomes.github.io/Comes.jl/.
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
