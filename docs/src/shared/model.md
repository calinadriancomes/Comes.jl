# The model

This chapter is shared by the manuals of the Python package `comes`, the Julia package `Comes.jl` and the R package
`comes`. Formulas use the notation of the package functions.

## Recurrent events on an operational clock

Subject ``i`` has covariates ``x_i`` and is followed on ``[0, \tau_i]``. Its events form a Poisson process run on a random
clock of its own:

```math
N_i(t) = M_i\big(E_\alpha^{(i)}(t)\big), \qquad M_i \text{ Poisson with rate } \lambda_i = \lambda\, e^{x_i'\beta}.
```

The clock ``E_\alpha(t)`` is the inverse of an ``\alpha``-stable subordinator ``D_\alpha``, the increasing Lévy process with
``\mathrm{E}\, e^{-u D_\alpha(s)} = e^{-s u^\alpha}``, ``0 < \alpha \le 1``. While ``D_\alpha`` makes a large jump the
clock stands still, and nothing happens; afterwards the clock moves again, and events come in bursts. Each subject
has its own clock, so the bursts are not shared across the cohort.

Two consequences carry the rest of the manual.

**The gaps are Mittag-Leffler.** The times between events are independent and identically distributed with
survival function

```math
P(T > t) = E_\alpha(-\lambda_i t^\alpha), \qquad E_\alpha(z) = \sum_{k \ge 0} \frac{z^k}{\Gamma(\alpha k + 1)},
```

so the process is a renewal process with heavy-tailed gaps, ``P(T > t) \sim t^{-\alpha}``. The mean number of events
grows like ``t^\alpha``: ``\mathrm{E}\, N_i(t) = \lambda_i t^\alpha / \Gamma(1 + \alpha)``.

**``\alpha = 1`` is the Andersen–Gill model.** With ``\alpha = 1`` the clock is the identity, the gaps are exponential
and ``N_i`` is a Poisson process with intensity ``\lambda e^{x_i'\beta}``: the Andersen–Gill model with a constant
baseline. Memory is the departure ``\alpha < 1``, and ``\alpha = 1`` lies on the boundary of the parameter space.

The covariates act on the operational rate, so ``e^{\beta}`` is a rate ratio on the operational clock. In calendar
time the gaps follow an accelerated-failure-time model: ``\log T = \log T_0 - (\log \lambda + x'\beta)/\alpha``, with a
time ratio ``e^{-\beta/\alpha}``. Andersen–Gill applied to data with memory still estimates ``\beta`` consistently,
because the expected count ``\mathrm{E}\, N_i(t)`` is proportional to ``e^{x_i'\beta}`` at every ``t``; its price is
efficiency: under memory the count is not ergodic, and the variance of the count-based estimators has a floor that
longer follow-up does not remove. Methods that condition on the last event (gap-time Cox and Weibull models, the Cox
model for the first event) estimate attenuated targets instead. In the example data of the manual (true
``\beta_1 = \log 2 \approx 0.693``) Andersen–Gill gives 0.808 (robust standard error 0.121), while the memory model gives
0.717.

## The likelihood with a constant operational baseline

A subject with complete gaps ``g_1, \dots, g_m`` and a final censored gap ``c`` (from the last event to ``\tau_i``)
contributes

```math
L_i = \prod_{j=1}^{m} f(g_j;\, \alpha, \lambda_i) \; S(c;\, \alpha, \lambda_i),
```

with ``S(t; \alpha, \lambda) = E_\alpha(-\lambda t^\alpha)`` and ``f = -S'``. The power series of ``E_\alpha`` loses all
its digits in double precision for moderate arguments, so the package evaluates the law through its spectral
representation, a continuous mixture of exponentials:

```math
S(t; \alpha, 1) = \int_0^\infty e^{-rt} K_\alpha(r)\, dr, \qquad
K_\alpha(r) = \frac{1}{\pi} \frac{r^{\alpha - 1} \sin(\alpha\pi)}{r^{2\alpha} + 2 r^\alpha \cos(\alpha\pi) + 1},
```

computed by the trapezoidal rule on a smooth logarithmic grid (relative error below ``10^{-8}`` for
``\alpha \in [0.5, 0.999]``), with ``S(t; \alpha, \lambda) = S(\lambda^{1/\alpha} t; \alpha, 1)``. The maximum likelihood
estimator of ``(\alpha, \log\lambda, \beta)`` is `fit_memory`. Standard errors come from the Hessian and, robustly, from
the sandwich clustered by subject. The boundary hypothesis ``\alpha = 1`` is tested by the likelihood ratio with the
reference ``\tfrac12\chi^2_0 + \tfrac12\chi^2_1``, that is ``p = \tfrac12 P(\chi^2_1 > \mathrm{LRT})``.

## A flexible operational baseline

The "Cox model with a memory clock" lets the operational rate vary with operational time,
``\lambda_0(s)\, e^{x_i'\beta}``, with ``\lambda_0`` piecewise constant on ``K`` pieces of ``s`` (`fit_memcox`). The gaps are
then no longer identically distributed, and the likelihood is computed by a forward filter. The filter carries the
density of the operational time at each event on a uniform grid ``s_n = n h``; one gap is a convolution with the
one-sided stable kernel (the density of ``D_\alpha``), and the survival of the last gap closes the product. The
default cut points are fractions of ``\tau^{\hat\alpha} / \Gamma(1 + \hat\alpha)``, the expected operational time at the
end of follow-up. The boundary ``\alpha = 1``, a piecewise-constant Poisson process, is evaluated exactly. Two
likelihood-ratio tests come with the fit: memory (`lrt_memory`, ``\alpha = 1`` with the same baseline) and the
constancy of the baseline (`lrt_baseline`, ``K - 1`` degrees of freedom).

Under an increasing operational baseline, the sandwich standard error of ``\beta`` was about 12% too small in
simulation (``n = 200``; coverage of the 95% interval 0.90 over 200 cohorts), and a subject bootstrap shared the
shortfall. With an increasing fitted baseline, the robust Andersen–Gill interval is the safer interval for ``\beta``.

## The competitors

Memory is one way for recurrent events to depart from a Poisson process. The package fits the others on the same
observations and with likelihoods on the same dominating measure, so that their log-likelihoods are comparable.

| model | intensity of subject ``i`` | null value | function |
|---|---|---|---|
| memory | Poisson on the clock ``E_\alpha``, rate ``\lambda e^{x_i'\beta}`` | ``\alpha = 1`` (boundary) | `fit_memory`, `fit_memcox` |
| heterogeneity | ``Z_i \lambda e^{x_i'\beta}``, ``Z_i \sim`` gamma(mean 1, variance ``\theta``) | ``\theta = 0`` (boundary) | `fit_frailty_gamma` |
| trend | ``e^{x_i'\beta} (k/\sigma)(t/\sigma)^{k-1}`` (Weibull) | ``k = 1`` (interior) | `fit_nhpp_weibull` |
| gap-time model | Weibull hazard in the time since the last event, gamma frailty | — | `fit_weibull_gap_frailty` |
| memory + heterogeneity | ``Z_i \lambda e^{x_i'\beta}`` on the clock ``E_\alpha`` | ``\alpha = 1``, ``\theta = 0`` | `fit_combined` |
| switching risk | ``Z_i \lambda_{s_i(t)} e^{x_i'\beta}``, with ``s_i(t)`` a quiet / active Markov chain | ``\lambda_\text{lo} = \lambda_\text{hi}`` (no reference distribution) | `fit_mmpp` |

In the combined model, the test of ``\alpha = 1`` is conditional on a free ``\theta``, and the test of ``\theta = 0`` on a
free ``\alpha``. With a frailty in the model, the asymptotic reference of the first test had a level between 3% and 8%
at the nominal 5%; a parametric bootstrap (`bootstrap_alpha_given_theta`) restores it. Non-nested models are compared
by Vuong's test on the per-subject log-likelihoods (`vuong`).

The gap-time model is the one most often fitted in practice. Under memory it recovers the time ratio
``-\beta/\alpha``, and its hazard coefficient is about ``\hat k \beta / \alpha``, not ``\beta``.

## Events recorded on a grid

Clinical records often say only whether an event happened in a month or between two visits. Rounded times treated as
exact bias ``\hat\alpha`` once the recording step ``\Delta`` is not negligible against the gaps. `occupancy_from_cohort`
turns the events into occupied cells of width ``\Delta``. `fit_rounded_ml`, `fit_rounded_gamma`, `fit_rounded_nhpp` and
`fit_rounded_mmpp` maximise the exact likelihood of the pattern of occupied cells under each model. For memory this is a
filter over the age of the renewal process. For the switching risk it is a filter over the two states, with the cell
matrices ``e^{(Q - zc\Lambda)\Delta}`` (empty cell) and ``e^{Q\Delta} - e^{(Q - zc\Lambda)\Delta}`` (occupied cell).

## The analysis protocol

`analyze` applies the whole procedure to one data set:

1. **Description and model-free diagnostics**: events per subject, follow-up, the persistence ``\rho`` (Spearman
   correlation of the first two gaps, zero under any renewal process, positive under a frailty), the stationarity
   ``\tau_s`` (gap length against its start, nonzero under a trend) and a flag for heavy-tailed counts.
2. **Resolution**: exact times, or the occupancy likelihood when ``\Delta`` is at least 5% of the median gap. A
   Hausman-type coarsening test then compares ``\hat\alpha`` on the grid with ``\hat\alpha`` on coarser grids, and moves the
   analysis to a coarser grid when the recorded resolution is not the effective one (for example, periodic visits).
3. **The tournament**: memory is declared only when its own test is significant and the memory model beats both the
   frailty and the trend model in Vuong tests (``V > 1.96``).
4. **The four-model verdict**, with the combined model: both conditional tests significant, memory + heterogeneity;
   only ``\alpha = 1 \mid \theta``, memory; only ``\theta = 0 \mid \alpha``, heterogeneity; neither, Poisson. A
   significant trend that beats the combined model wins, and a significant trend that is not beaten blocks any memory
   claim.
5. **The switching-risk competitor** (optional, `mmpp=True`): the two-state MMPP with gamma frailty is fitted on the
   primary observation (`fit_mmpp` on exact times, `fit_rounded_mmpp` on occupancy). A verdict that claims memory becomes switching risk when MMPP beats the memory model
   (the combined one) in a Vuong test, and "memory or switching risk, undecided" when the test is undecided. Other
   verdicts are unchanged.
6. **Reported alongside**: Andersen–Gill (robust standard errors), the Cox model for the first event, warnings, and
   a report (`report`).

The decisions are returned as codes (in English from version 0.4.0; the Romanian codes of 0.3.0 are in the last
column, and the table `CODES_0_3` of each package maps them to the new ones):

| code | meaning | code in 0.3.0 |
|---|---|---|
| `"memory"` | memory | `"memorie"` |
| `"heterogeneity"` | heterogeneity | `"eterogenitate"` |
| `"trend"` | trend | `"tendinta"` |
| `"poisson"` | Poisson (the Cox / Andersen–Gill model is adequate) | `"poisson"` |
| `"no_memory"` | no memory; undecided between heterogeneity and trend | `"fara_memorie"` |
| `"memory_heterogeneity"` | memory + heterogeneity | `"memorie_eterogenitate"` |
| `"undecided"` | departure from Poisson; undecided between memory and heterogeneity | `"nedecis"` |
| `"memory_or_trend"` | memory (possibly with heterogeneity) or trend; undecided | `"memorie_sau_tendinta"` |
| `"switching"` | switching risk (MMPP + gamma frailty); only with `mmpp=True` | `"comutare"` |
| `"memory_or_switching"` | memory or switching risk; undecided; only with `mmpp=True` | `"memorie_sau_comutare"` |

The model whose coefficients the procedure reports is coded `"memory"`, `"gamma"`, `"combined"`, `"nhpp"` or `"mmpp"`
(in 0.3.0 `"memorie"` and `"combinat"` for the first and the third).

A risk that switches between quiet and active states within each subject also produces bursts, and it is memory's
closest impostor. In simulations of the size of the bladder trial (85 subjects, about 130 events), switching risk with a
gamma frailty made the four-model protocol claim memory in 77% and 97% of the cohorts. With `mmpp=True` false memory
claims fell to 1% or less, but the price is power: memory alone was still declared in 66% of the cohorts with memory and
no frailty, and in only 11% of those with memory and a frailty, where the verdict was mostly "undecided". MMPP was
never chosen over true memory. At that sample size, an "undecided" verdict is the honest answer. On occupancy at
``\Delta`` = 3 months, as for the bladder trial, the four-model protocol claimed memory in 27–64% of the switching-risk
cohorts, and the five-model rule in 3–7%. On the bladder data itself the five-model verdict is "memory or switching
risk, undecided": the combined model and the switching model fit equally well (Vuong ``V = -0.06``). The estimates of
``\beta`` hardly depend on the model chosen in this design. The exchangeability test (`exchangeability_test`) separates
the two mechanisms when the series per subject are long enough.

The likelihood of `fit_mmpp` is computed exactly by the forward algorithm (Fischer and Meier-Hellstern 1993), with
closed-form 2 × 2 matrix exponentials.
The frailty is integrated by a Gauss–Legendre rule in ``\log z``, because the integrand mixes gamma kernels whose rates
range from "always quiet" to "always active" and can be bimodal. The model with equal rates is the gamma frailty model
exactly. At that boundary the switching rates are not identified, so the likelihood-ratio statistic against the gamma
model has no χ² reference. Under the gamma model its simulated 95th percentile was 5.5 in the bladder design.

## The cohort format

All functions take a cohort in counting-process form: one row per interval ``(\text{start}, \text{stop}]``, ordered by
subject and time, with `event = 1` when the interval ends with an event and 0 when it ends with censoring. The rows of
a subject usually follow each other (``\text{start}_{j+1} = \text{stop}_j``, starting at 0), and the last row is
censored at ``\tau_i``. Covariates are constant within a subject.

| column | meaning |
|---|---|
| `id` | subject identifier |
| `start`, `stop` | the interval |
| `event` | 1 = event at `stop`, 0 = censored |
| `X` | covariates (rows × p), with their names in `covariates` |
