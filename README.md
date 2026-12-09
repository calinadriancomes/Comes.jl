# Comes.jl — COMES: COx with MEmory via Stable subordinators

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://calinadriancomes.github.io/Comes.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://calinadriancomes.github.io/Comes.jl/dev/)
[![Build Status](https://github.com/calinadriancomes/Comes.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/calinadriancomes/Comes.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/calinadriancomes/Comes.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/calinadriancomes/Comes.jl)

*Recurrent events with memory: regression on an operational clock. The Julia package.*

`Comes.jl` is the Julia implementation of the methods of the Python and R packages `comes`: the Mittag-Leffler law, evaluated
through its spectral representation; the maximum likelihood estimator `fit_memory` for (α, log λ, β); the one-sided
stable law with the tables of the forward filter and the flexible operational baseline (`fit_memcox`, with the exact
α = 1 boundary and the default cut points); the competitors (gamma frailty, Weibull trend, the combined memory +
frailty model, the switching-risk model) on exact and on grid-recorded times; the analysis protocol `analyze` with its
report; the Weibull gap-time model with frailty, the frailty diagnostic (parametric) and the exchangeability test; and
the simulators (memory, frailty, trend, switching risk, contagion) with their closed-form moments.

Derivatives come from automatic differentiation (ForwardDiff.jl) wherever the likelihood allows: exact in every
parameter for `fit_memory` and the competitors, and exact in the baseline rates and the regression coefficients for the
filter. The convolutions of the filter are direct by default. They are smooth, while the FFT adds round-off noise to the
log-likelihood. Every function is validated against the Python package (`test/runtests.jl`); with the direct
convolution the log-likelihoods agree to twelve decimals.

## Installation

Julia 1.12 or later.

```julia
using Pkg
Pkg.add(url = "https://github.com/calinadriancomes/Comes.jl")
```

Once the package is in Julia's General registry, `Pkg.add("Comes")` is enough.

## Use

```julia
using Comes
d = example_cohort()                                    # 200 simulated subjects with memory (α = 0.7)
f = fit_memory(d)                                       # α̂, log λ̂, β̂, standard errors, boundary test of α = 1
m = fit_memcox(d; start = f)                            # flexible operational baseline (4 pieces)
r = analyze(d; mmpp = true); print(report(r))           # the protocol: five models, verdicts, warnings
s = simulate(zeros(500), [0.0], 5.0; alpha = 0.7)       # a simulated cohort in s.data
```

## Changes in 0.4.0

The codes of the verdicts and of the chosen model in the results of `analyze` are now in English, the same in the
Julia, Python and R packages: `"memory"`, `"heterogeneity"`, `"trend"`, `"poisson"`, `"no_memory"`,
`"memory_heterogeneity"`, `"undecided"`, `"memory_or_trend"`, `"switching"`, `"memory_or_switching"`, and the models
`"memory"`, `"gamma"`, `"combined"`, `"nhpp"`, `"mmpp"`. Version 0.3.0 used Romanian codes; the exported `CODES_0_3`
maps them to the new ones. No estimate, test or verdict changed.

## Documentation

Every exported function has a docstring (`?fit_memory`). The manual is at
https://calinadriancomes.github.io/Comes.jl/stable/ (the registered version; `dev/` follows the main branch): the model
and its competitors, a tutorial on the example data and the reference of every function. Its examples are doctests,
checked on every commit. The same manual as a PDF is `docs/Comes.jl-manual.pdf` in the repository. It is built from
`docs/` with Documenter.jl (`julia docs/setup_docs.jl` once, then `julia --project=docs docs/make.jl`).

## Tests

```julia
using Pkg
Pkg.test("Comes")          # 378 tests; about a quarter of an hour on one thread, after the first precompilation
```

The tests compare every function with reference values computed by the Python package (`test/python_refs.json` and
the files in `test/refs/`); they read only files shipped with the package.

Not in Julia: the semiparametric frailty diagnostic, which needs `survival::coxph` (in the R package). Licence: MIT.

## Author and citation

Calin-Adrian Comes (ORCID [0000-0003-2013-5589](https://orcid.org/0000-0003-2013-5589)), Department of Economic Sciences,
Faculty of Economics and Law, George Emil Palade University of Medicine, Pharmacy, Science and Technology of Targu Mures,
Romania; Institute of National Economy - Romanian Academy, Bucharest, Romania. To cite the software, use `CITATION.cff`
in the repository.
