# Getting started

This tutorial uses the example data shipped with the package: 200 simulated subjects with memory of order
``\alpha = 0.7``, a binary covariate `x1` (true coefficient ``\log 2 \approx 0.693``) and a continuous covariate `x2`
(true coefficient ``-0.3``), followed for 3 to 6 time units. The examples marked `jldoctest` are run when the manual
is built.

## The data

A cohort is a [`RecurrentData`](@ref) in counting-process form: one row per (start, stop] interval.

```jldoctest tutorial
julia> using Comes

julia> d = example_cohort();

julia> length(d.id), length(unique(d.id)), sum(d.event), d.names
(979, 200, 779, ["x1", "x2"])

julia> [(d.id[j], round(d.start[j]; digits = 3), round(d.stop[j]; digits = 3), d.event[j]) for j in 1:3]
3-element Vector{Tuple{Int64, Float64, Float64, Bool}}:
 (0, 0.0, 0.519, 1)
 (0, 0.519, 3.007, 1)
 (0, 3.007, 3.177, 1)
```

Other data can be read from a CSV file with the columns `id`, `start`, `stop`, `event` and the covariates
([`read_cohort_csv`](@ref)).

## The memory model

[`fit_memory`](@ref) fits ``(\alpha, \log\lambda, \beta)`` by maximum likelihood from the Mittag-Leffler gaps, with
exact derivatives, and tests ``\alpha = 1`` (no memory) on the boundary.

```jldoctest tutorial
julia> f = fit_memory(d);

julia> round(f.alpha; digits = 3), round.(f.coef; digits = 3)
(0.703, [0.717, -0.266])

julia> round.(f.se_coef_robust; digits = 3)
2-element Vector{Float64}:
 0.095
 0.042

julia> f.p_alpha_eq_1 < 1e-10
true
```

These are the Python package's values. Andersen–Gill on the same rows gives 0.808 for `x1` (Python `ag_fit` or
R `survival::coxph`; robust standard error 0.121): under memory it remains consistent for ``\beta``, but its variance
is larger and has a floor that longer follow-up does not remove.

## The Mittag-Leffler law

```jldoctest tutorial
julia> m = MittagLeffler(f.alpha);

julia> round(ml_sf(m, 1.0, exp(f.log_lam)); digits = 3)
0.478
```

The law is generic in ``\alpha``, so ForwardDiff differentiates through it:

```jldoctest tutorial
julia> using ForwardDiff

julia> round(ForwardDiff.derivative(a -> ml_sf(MittagLeffler(a), 1.0), 0.7); digits = 4)
-0.1329
```

## A flexible operational baseline

[`fit_memcox`](@ref) lets the operational rate vary over pieces of operational time. By default it uses four pieces
cut at fractions (0.15, 0.45, 1.0) of the expected operational time at the end of follow-up ([`default_cuts`](@ref)),
as the Python and R packages do, and it evaluates the α = 1 boundary exactly. On the example cohort it takes about a
minute, so the example is not run when the manual is built.

```julia
m = fit_memcox(d; start = f)
m.alpha, m.coef, m.se_coef_robust, m.boundary, m.lrt_memory, m.lrt_baseline
```

The Python package gives ``\hat\alpha = 0.705`` and ``\hat\beta = (0.716, -0.266)`` for these data. With the direct
convolution (the default here) the Julia and Python log-likelihoods agree to twelve decimals.

## The diagnostics

Two checks of the protocol read the data without fitting the memory model. [`frailty_diagnostic`](@ref) compares the
gamma frailty variance read in calendar time (Poisson–gamma on the counts) with the one read in gap time (the Weibull
gap-time model with frailty, [`fit_weibull_gap_frailty`](@ref)); a large difference flags within-subject burstiness.
[`exchangeability_test`](@ref) tests the renewal property with sign flips of triplet contrasts; its contrasts are the
same numbers in the Python, Julia and R packages, and its p-value depends on the random number generator.

```jldoctest tutorial
julia> using Random

julia> r = frailty_diagnostic(d);

julia> round(r.theta_cal; digits = 3), round(r.theta_gap; digits = 3)
(0.396, 0.023)

julia> exchangeability_test(d; rng = Xoshiro(1), n_perm = 999).n_triplets
202
```

## Simulation

[`simulate`](@ref) draws cohorts from the memory model and its competitors (gamma frailty with `theta`, a Weibull
baseline with `shape`), [`simulate_mmpp`](@ref) from the switching-risk model and [`simulate_hawkes`](@ref) from the
contagion model. Each returns the cohort as `data`, ready for the fits, with the per-subject counts:

```jldoctest tutorial
julia> s = simulate(vcat(zeros(100), ones(100)), [log(2.0)], tau_for_mean_events(0.7, 3.0); rng = Xoshiro(2), alpha = 0.7);

julia> length(unique(s.data.id)), sum(s.data.event) == sum(s.n_events)
(200, true)
```

The same laws are simulated in Python and R with other random numbers; the closed-form moments ([`mmpp_moments`](@ref),
[`hawkes_moments`](@ref)) check all three.
