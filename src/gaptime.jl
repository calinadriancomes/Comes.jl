# gaptime.jl — the usual gap-time model and the two diagnostics of the protocol (session 38)
# RO: modelul Weibull pe intervale cu fragilitate gamma comună (port din gaptime.py), diagnosticul fragilităților în
# varianta parametrică și testul de schimbabilitate al tripletelor (port din impostors.py), cu derivatele exacte.

"""
    gap_design(d::RecurrentData)

Per subject (sorted identifiers): the number of complete gaps `m`, the sum of their logarithms `slg`, the complete gaps
`g` and the censored gaps `c` (the last interval of each subject) with the subject index of each (`sg`, `sc`), the
covariate row `X` and the identifiers `ids`.
"""
function gap_design(d::RecurrentData)
    A = gap_arrays(d)
    ids = sort(unique(vcat(A.idg, A.idc))); pos = Dict(v => i for (i, v) in enumerate(ids)); n = length(ids)
    sg = [pos[v] for v in A.idg]; sc = [pos[v] for v in A.idc]
    m = zeros(n); slg = zeros(n); X = zeros(n, size(d.X, 2))
    for (j, i) in enumerate(sg)
        m[i] += 1; slg[i] += log(max(A.g[j], 1e-300))
    end
    for (j, i) in enumerate(sg); X[i, :] .= A.Xg[j, :]; end
    for (j, i) in enumerate(sc); X[i, :] .= A.Xc[j, :]; end
    (m = m, slg = slg, g = A.g, sg = sg, c = A.c, sc = sc, X = X, ids = ids, n = n)
end

function _gap_A(k, gd)
    T = typeof(k); out = zeros(T, gd.n)
    for (j, i) in enumerate(gd.sg); out[i] += gd.g[j]^k; end
    for (j, i) in enumerate(gd.sc); gd.c[j] > 0 && (out[i] += gd.c[j]^k); end
    out
end

"""
    loglik_weibull_gap(θ, log_k, log_lam, β, gd) -> Vector

Per-subject log-likelihood of the Weibull renewal process with a shared gamma frailty (mean 1, variance θ) integrated
out in closed form: with mᵢ complete gaps g and censored gaps c, Aᵢ = Σ g^k + Σ c^k and μᵢ = λ e^{xᵢ'β},
`log Lᵢ = mᵢ log k + (k − 1) Σ log g + mᵢ log μᵢ + mᵢ log θ + log Γ(mᵢ + 1/θ) − log Γ(1/θ) − (mᵢ + 1/θ) log(1 + θ μᵢ Aᵢ)`,
and for θ below 1e-6 the Weibull renewal without frailty, `… + mᵢ log μᵢ − μᵢ Aᵢ`. `gd` is a [`gap_design`](@ref).
"""
function loglik_weibull_gap(θ, log_k, log_lam, β, gd)
    θ = max(θ, zero(θ)); k = exp(log_k)
    eta = log_lam .+ gd.X * β
    Ak = _gap_A(k, gd)
    dens = gd.m .* log_k .+ (k - 1) .* gd.slg
    _val(θ) < THETA_TOL && return dens .+ gd.m .* eta .- exp.(eta) .* Ak
    a = 1 / θ
    return dens .+ gd.m .* eta .+ gd.m .* log(θ) .+ loggamma.(gd.m .+ a) .- loggamma(a) .-
           (gd.m .+ a) .* log1p.(θ .* exp.(eta) .* Ak)
end

"""
    fit_weibull_gap_frailty(d::RecurrentData; theta_max = 50.0, robust = true, frailty = true)

The usual gap-time model: a Weibull renewal process with a shared gamma frailty. Given Zᵢ (gamma, mean 1, variance θ),
the gaps of subject i have hazard Zᵢ λ k t^{k−1} e^{xᵢ'β} in the time since the last event; the frailty is integrated
out in closed form ([`loglik_weibull_gap`](@ref)). With `frailty = false` (θ = 0) this is the Weibull renewal model
that `survival::survreg(dist = "weibull")` fits on gaps. Under the memory model the gaps follow an
accelerated-failure-time model, so this model recovers the time ratio −β/α, and its hazard coefficient is about
k̂ β / α rather than β. θ = 0 is on the boundary and is tested with p = ½ P(χ²₁ > LRT). Derivatives are exact
(ForwardDiff); `robust = false` skips the sandwich covariance.

# Returns
A named tuple with `theta`, `k`, `log_k`, `log_lam`, `coef`, `aft_coef` (the time coefficients −β/k), `se_theta`,
`se_coef`, `se_coef_robust`, `cov`, `cov_robust` (order θ, log k, log λ, β; without θ when θ̂ is on the boundary),
`loglik`, `ll_subject`, `loglik_no_frailty`, `lrt`, `p_theta_eq_0`, `interior`, `n_subjects`, `n_events`,
`subject_ids`.

# Examples
```jldoctest
julia> using Comes

julia> w = fit_weibull_gap_frailty(example_cohort());

julia> round(w.k; digits = 3), round.(w.coef; digits = 3)
(0.589, [0.593, -0.184])
```
"""
function fit_weibull_gap_frailty(d::RecurrentData; theta_max::Float64 = 50.0, robust::Bool = true, frailty::Bool = true)
    gd = gap_design(d); p = size(gd.X, 2)
    A1 = sum(_gap_A(1.0, gd))
    lam0 = log(max(sum(gd.m), 0.5) / max(A1, 1e-9))
    nll0(q) = -sum(loglik_weibull_gap(0.0, q[1], q[2], q[3:end], gd))
    q0 = _newton(nll0, vcat(log(0.8), lam0, zeros(p)))
    ll0 = -nll0(q0)
    θ̂ = vcat(0.0, q0); ll = ll0
    if frailty
        nll(q) = -sum(loglik_weibull_gap(q[1], q[2], q[3], q[4:end], gd))
        lower = vcat(0.0, log(0.05), q0[2] - 15.0, q0[3:end] .- 6.0)
        upper = vcat(theta_max, log(20.0), q0[2] + 15.0, q0[3:end] .+ 6.0)
        best = nothing
        for t0 in (0.1, 0.5, 2.0)
            x0 = clamp.(vcat(t0, q0), lower .+ 1e-9, upper .- 1e-9)
            res = _box_opt(nll, x0, lower, upper)
            (best === nothing || Optim.minimum(res) < Optim.minimum(best)) && (best = res)
        end
        if -Optim.minimum(best) > ll0
            θ̂ = Optim.minimizer(best); ll = -Optim.minimum(best)
        end
    end
    interior = θ̂[1] > 1e-4
    lrt = max(0.0, 2 * (ll - ll0))
    if interior
        f_vec = q -> loglik_weibull_gap(q[1], q[2], q[3], q[4:end], gd); θc = θ̂
    else
        f_vec = q -> loglik_weibull_gap(0.0, q[1], q[2], q[3:end], gd); θc = θ̂[2:end]
    end
    if robust
        C, V = _cov_sandwich(f_vec, θc)
    else
        C = Matrix(inv(Symmetric(ForwardDiff.hessian(q -> -sum(f_vec(q)), θc)))); V = fill(NaN, size(C))
    end
    se = _se(C); sr = robust ? _se(V) : fill(NaN, length(θc)); k0 = interior ? 0 : 1
    k = exp(θ̂[2]); coef = θ̂[4:end]
    return (theta = θ̂[1], k = k, log_k = θ̂[2], log_lam = θ̂[3], coef = coef, aft_coef = -coef ./ k,
            se_theta = interior ? se[1] : NaN, se_coef = se[4-k0:end], se_coef_robust = sr[4-k0:end], cov = C,
            cov_robust = V, loglik = ll, ll_subject = loglik_weibull_gap(θ̂[1], θ̂[2], θ̂[3], coef, gd),
            loglik_no_frailty = ll0, lrt = lrt, p_theta_eq_0 = lrt > 0 ? 0.5 * _chi2_1_sf(lrt) : 1.0,
            interior = interior, n_subjects = gd.n, n_events = Int(sum(gd.m)), subject_ids = gd.ids)
end

"""
    frailty_diagnostic(d::RecurrentData)

The gamma frailty variance read in calendar time and in gap time (the parametric version of the diagnostic).
θ̂_cal comes from the Poisson–gamma model on the counts ([`fit_frailty_gamma`](@ref)) and θ̂_gap from the Weibull
gap-time model with gamma frailty ([`fit_weibull_gap_frailty`](@ref)). Under a true frailty both are close to θ; under
memory, the burstiness of each subject's events inflates θ̂_cal while θ̂_gap stays near the true θ (zero without
frailty). A large difference therefore flags within-subject burstiness (memory or a switching risk), not memory as
such. The semiparametric version (Andersen–Gill against gap-time Cox with frailty) needs `survival::coxph` and is in
the R package.

# Returns
A named tuple with `theta_cal`, `theta_gap`, `k_gap` (the Weibull shape of the gap-time fit) and `diff`
(θ̂_cal − θ̂_gap).

# Examples
```jldoctest
julia> using Comes

julia> r = frailty_diagnostic(example_cohort());

julia> round(r.theta_cal; digits = 3), round(r.theta_gap; digits = 3)
(0.396, 0.023)
```
"""
function frailty_diagnostic(d::RecurrentData)
    fg = fit_frailty_gamma(d); fw = fit_weibull_gap_frailty(d; robust = false)
    (theta_cal = fg.theta, theta_gap = fw.theta, k_gap = fw.k, diff = fg.theta - fw.theta)
end

"""
    complete_gaps(d::RecurrentData) -> Vector{Vector{Float64}}

The complete gaps of each subject, in the order in which the subjects appear: from 0 to the first event and between
consecutive events (the last, censored interval is left out); gaps of length 0 are dropped.
"""
function complete_gaps(d::RecurrentData)
    out = Vector{Vector{Float64}}()
    r = 1; nr = length(d.id)
    while r <= nr
        s = r
        while r < nr && d.id[r+1] == d.id[s]; r += 1; end
        t = d.stop[s:r][d.event[s:r]]
        g = diff(vcat(0.0, t)); push!(out, g[g .> 0])
        r += 1
    end
    out
end

"""
    triplet_contrasts(d::RecurrentData) -> (d, subject)

The contrasts dₖ = |log g_a − log g_c| − |log g_a − log g_b| on the disjoint triplets (g₁, g₂, g₃), (g₄, g₅, g₆), … of
each subject's complete gaps, and the subject index (in order of appearance, from 1) of each triplet.
"""
function triplet_contrasts(d::RecurrentData)
    ds = Float64[]; subj = Int[]
    for (i, g) in enumerate(complete_gaps(d))
        L = log.(g)
        for k in 0:(length(L) ÷ 3 - 1)
            a, b, c = L[3k+1], L[3k+2], L[3k+3]
            push!(ds, abs(a - c) - abs(a - b)); push!(subj, i)
        end
    end
    ds, subj
end

"""
    exchangeability_test(d::RecurrentData; rng = Random.default_rng(), n_perm = 4999)

An exact sign-flip test of the renewal property against within-subject persistence. Each subject's gaps are cut into
disjoint triplets (g_a, g_b, g_c), and d = |log g_a − log g_c| − |log g_a − log g_b| is computed for each
([`triplet_contrasts`](@ref)). Under a renewal process (memory or Poisson, with or without frailty) the three gaps are
exchangeable, so d is symmetric about zero; when the risk switches between quiet and active periods, neighbouring gaps
are more alike than gaps two apart, and d tends to be positive. The one-sided p-value comes from `n_perm` random sign
flips of the d values. The contrasts, `T` and `z` are deterministic and equal those of the Python and R packages; the
p-value depends on the random number generator.

# Returns
A named tuple with `T` (the mean of d), `p` (one-sided), `z` (the normal approximation), `n_triplets` and `d`.

# Examples
```jldoctest
julia> using Comes, Random

julia> r = exchangeability_test(example_cohort(); rng = Xoshiro(1), n_perm = 999);

julia> r.n_triplets
202
```
"""
function exchangeability_test(d::RecurrentData; rng::Random.AbstractRNG = Random.default_rng(), n_perm::Int = 4999)
    dk, _ = triplet_contrasts(d); m = length(dk)
    m < 5 && return (T = NaN, p = NaN, z = NaN, n_triplets = m, d = dk)
    T = sum(dk) / m
    hits = 0
    for _ in 1:n_perm
        s = 0.0
        for v in dk
            s += rand(rng, Bool) ? v : -v
        end
        hits += s / m >= T - 1e-12
    end
    sd = sqrt(sum((dk .- T) .^ 2) / (m - 1))
    return (T = T, p = (1 + hits) / (n_perm + 1), z = sd > 0 ? T / (sd / sqrt(m)) : NaN, n_triplets = m, d = dk)
end
