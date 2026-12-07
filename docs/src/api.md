# Reference

Fits return named tuples. Standard errors named `se_*` come from the inverse of the exact Hessian, and
`se_*_robust` are sandwich standard errors clustered by subject.

```@docs
Comes
```

## Data

```@docs
RecurrentData
example_cohort
read_cohort_csv
gap_arrays
```

## The memory model

```@docs
fit_memory
fit_memcox
fit_memcox_profile
default_cuts
merge_sparse_cuts
loglik_nhpp_piecewise
```

## The competitors and the combined model

```@docs
subject_design
fit_frailty_gamma
loglik_frailty_gamma
fit_nhpp_weibull
loglik_nhpp_weibull
vuong
ExactData
fit_combined
loglik_combined_exact
chibar2_weights
```

## Grid-recorded (occupancy) data

```@docs
Occupancy
occupancy_from_cohort
loglik_rounded_ml
loglik_rounded_gamma
loglik_rounded_nhpp
loglik_poisson_occ
fit_poisson_occ
fit_rounded_ml
fit_rounded_gamma
fit_rounded_nhpp
loglik_combined_occ
ml_transition
EFun
efun_e
efun_ep
efun_divdiff
gauss_jacobi
Comes.gauss_hermite_prob
```

## The switching-risk competitor (MMPP + gamma)

```@docs
fit_mmpp
fit_rounded_mmpp
loglik_mmpp
loglik_rounded_mmpp
mmpp_count_pmf
gauss_legendre
genlaguerre_nodes
```

## The analysis protocol

```@docs
analyze
report
CODES_0_3
tournament
verdict4
verdict_switching
describe_cohort
persistence
stationarity
tail_flag
default_strata
coarsening_test
bootstrap_alpha_given_theta
ag_fit
first_event_fit
```

## Gap times and the diagnostics

```@docs
fit_weibull_gap_frailty
loglik_weibull_gap
gap_design
frailty_diagnostic
exchangeability_test
triplet_contrasts
complete_gaps
```

## Simulation

```@docs
simulate
simulate_mmpp
simulate_hawkes
mmpp_moments
hawkes_moments
tau_for_mean_events
positive_stable
```

## The Mittag-Leffler law

```@docs
MittagLeffler
ml_sf
ml_pdf
spectral_grid
loglik_obs
```

## The one-sided stable law

```@docs
StableOneSided
stable_cdf
stable_pdf
stable_H
Comes.StableTable
stable_table
G_fast
H_fast
```

## The forward filter

```@docs
OperationalGrid
FilterCohort
piecewise_cum
loglik_filter
```

## Index

```@index
```
