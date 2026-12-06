# Comes.jl — COx with MEmory via Stable subordinators

*Recurrent events with memory: regression on an operational clock.* The Julia package.

`Comes.jl` fits regression models for recurrent events in which each subject's events form a Poisson process run on a
random operational clock, the inverse ``\alpha``-stable subordinator. The gaps between events are then Mittag-Leffler
distributed, events come in bursts, and ``\alpha = 1`` is the Andersen–Gill model. The package fits the memory model
with a constant operational baseline (`fit_memory`) or a flexible one (`fit_memcox`), on exact or grid-recorded times.
It also fits the competing explanations of bursty data (gamma frailty, a Weibull trend, memory with frailty, a
switching risk) and runs the analysis protocol that decides between them (`analyze`). Derivatives come from automatic
differentiation (ForwardDiff.jl) wherever the likelihood allows. Every function is validated against the Python
package `comes`, and the log-likelihoods agree to twelve decimals.

The same models are implemented in the Python package `comes` and in the R package `comes`. The three manuals share
the chapters on the model and the references; the function index lists the names in each language.

```julia
using Comes
d = example_cohort()          # 200 simulated subjects with memory (α = 0.7)
f = fit_memory(d)             # α̂, log λ̂, β̂, standard errors, the test of α = 1
```

## Installation

Julia 1.12 or later. From the package's repository:

```julia
using Pkg
Pkg.add(url = "https://github.com/calinadriancomes/Comes.jl")
```

Once the package is in Julia's General registry, `Pkg.add("Comes")` is enough. The tests: `Pkg.test("Comes")` (376
tests against reference values from the Python package; about a quarter of an hour on one thread).

## Contents

```@contents
Pages = ["shared/model.md", "tutorial.md", "api.md", "shared/functions.md", "shared/references.md"]
Depth = 1
```

**Licence:** MIT. **Citation:** see `CITATION.cff` in the repository. **Author:** Calin-Adrian Comes
(ORCID [0000-0003-2013-5589](https://orcid.org/0000-0003-2013-5589)), Department of Economic Sciences, Faculty of Economics and
Law, George Emil Palade University of Medicine, Pharmacy, Science and Technology of Targu Mures, Romania; Institute of
National Economy - Romanian Academy, Bucharest, Romania.
