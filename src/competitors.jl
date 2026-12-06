# competitors.jl — the competitors of the memory model on exact times: gamma frailty, Weibull trend, Vuong (session 31)
# RO: concurenții modelului cu memorie pe timpi exacți (port din frailty.py și nhpp.py), cu derivatele exacte prin ForwardDiff.

const THETA_TOL = 1e-6

"""
    subject_design(d::RecurrentData)

Per subject (sorted identifiers): the number of events `N`, the time at risk `T = Σ(stop − start)`, the covariate row
`X`, the sum of the log event times `sum_log_t`, the identifiers `ids`, and the rows `(start, stop, subject index)` when
the follow-up is not contiguous from 0 (delayed entry or gaps in the risk set), otherwise `nothing`.
"""
function subject_design(d::RecurrentData)
    ids = sort(unique(d.id)); pos = Dict(v => i for (i, v) in enumerate(ids)); n = length(ids)
    inv = [pos[v] for v in d.id]
    N = zeros(n); T = zeros(n); slt = zeros(n); X = zeros(n, size(d.X, 2))
    entry = fill(Inf, n); stop_max = fill(-Inf, n); seen = falses(n)
    for r in eachindex(d.id)
        i = inv[r]
        N[i] += d.event[r]; T[i] += d.stop[r] - d.start[r]
        d.event[r] && (slt[i] += log(max(d.stop[r], 1e-300)))
        if !seen[i]
            X[i, :] .= d.X[r, :]; seen[i] = true
        end
        entry[i] = min(entry[i], d.start[r]); stop_max[i] = max(stop_max[i], d.stop[r])
    end
    contiguous = all(entry .== 0) && all(abs.(T .- stop_max) .<= 1e-9 * max(1.0, maximum(stop_max)))
    rows = contiguous ? nothing : (start = d.start, stop = d.stop, inv = inv)
    (N = N, T = T, X = X, sum_log_t = slt, ids = ids, rows = rows, n = n)
end

"""
    loglik_frailty_gamma(θ, log_lam, β, s) -> Vector

Per-subject log-likelihood of the Poisson model with gamma frailty (mean 1, variance θ) integrated in closed form:
`log Lᵢ = Nᵢ ηᵢ + Nᵢ log θ + log Γ(Nᵢ + 1/θ) − log Γ(1/θ) − (Nᵢ + 1/θ) log(1 + θ μᵢ)`, ηᵢ = log λ + xᵢ'β,
μᵢ = e^{ηᵢ} Tᵢ; for θ below 1e-6 the Poisson trajectory likelihood `Nᵢ ηᵢ − μᵢ`. `s` is a [`subject_design`](@ref).
"""
function loglik_frailty_gamma(θ, log_lam, β, s)
    θ = max(θ, zero(θ))
    eta = log_lam .+ s.X * β
    mu = exp.(eta) .* s.T
    _val(θ) < THETA_TOL && return s.N .* eta .- mu
    k = 1 / θ
    return s.N .* eta .+ s.N .* log(θ) .+ loggamma.(s.N .+ k) .- loggamma(k) .- (s.N .+ k) .* log1p.(θ .* mu)
end

"""
    loglik_nhpp_weibull(log_k, log_sigma, β, s) -> Vector

Per-subject log-likelihood of the Poisson process with intensity e^{x'β} (k/σ)(t/σ)^{k−1}:
`Nᵢ (log k − k log σ + xᵢ'β) + (k − 1) Σ log tᵢⱼ − e^{xᵢ'β} Λ₀ᵢ`, with Λ₀ᵢ = (Tᵢ/σ)^k for contiguous follow-up from 0 and
the sum of (stop/σ)^k − (start/σ)^k over the rows otherwise.
"""
function loglik_nhpp_weibull(log_k, log_sigma, β, s)
    k = exp(log_k); lin = s.X * β
    if s.rows === nothing
        cumh = (s.T ./ exp(log_sigma)) .^ k
    else
        sig = exp(log_sigma)
        cumh = zeros(promote_type(typeof(k), eltype(lin)), s.n)
        for r in eachindex(s.rows.inv)
            st = s.rows.start[r]                                # (0/σ)^k = 0 for k > 0: skipped (its derivative is NaN)
            cumh[s.rows.inv[r]] += (s.rows.stop[r] / sig)^k - (st > 0 ? (st / sig)^k : zero(k))
        end
    end
    return s.N .* (log_k .- k .* log_sigma .+ lin) .+ (k - 1) .* s.sum_log_t .- exp.(lin) .* cumh
end

function _start_rate(s)
    log(max(sum(s.N), 0.5) / max(sum(s.T), 1e-9))
end

function _cov_sandwich(f_vec, θ)
    H = ForwardDiff.hessian(q -> -sum(f_vec(q)), θ)
    Hinv = Matrix(inv(Symmetric(H)))
    J = ForwardDiff.jacobian(f_vec, θ)                 # one row per subject: the scores
    return Hinv, Hinv * (J' * J) * Hinv
end

_se(C) = sqrt.(max.(diag(C), 0))

"""
    fit_frailty_gamma(d::RecurrentData; theta_max = 50.0)

Maximum likelihood for the heterogeneity competitor: a Poisson process of intensity Zᵢ λ e^{xᵢ'β} with a shared gamma
frailty Zᵢ (mean 1, variance θ), integrated out in closed form ([`loglik_frailty_gamma`](@ref)). The likelihood is a
density on the same measure as the memory model's, so the two can be compared subject by subject ([`vuong`](@ref)).
θ = 0 is the Poisson model, on the boundary, fitted exactly by Newton's method and tested with p = ½ P(χ²₁ > LRT).
Delayed entry and gaps in the risk set enter through the time at risk. Derivatives are exact (ForwardDiff).

# Returns
A named tuple with `theta`, `log_lam`, `coef`, `se_theta`, `se_log_lam`, `se_coef` (inverse Hessian),
`se_theta_robust`, `se_coef_robust` (sandwich), `cov`, `cov_robust` (order θ, log λ, β), `loglik`, `ll_subject`, the
Poisson fit (`loglik_pois`, `log_lam_poisson`, `coef_poisson`), `lrt`, `p_theta_eq_0`, `interior`, `n_subjects`,
`n_events`, `converged`.

# Examples
```jldoctest
julia> using Comes

julia> g = fit_frailty_gamma(example_cohort());

julia> round(g.theta; digits = 3), round.(g.coef; digits = 3)
(0.396, [0.802, -0.234])
```
"""
function fit_frailty_gamma(d::RecurrentData; theta_max::Float64 = 50.0)
    s = subject_design(d); p = size(s.X, 2)
    ll0 = _start_rate(s)
    nll0(q) = -sum(loglik_frailty_gamma(0.0, q[1], q[2:end], s))
    qp = _newton(nll0, vcat(ll0, zeros(p)))
    ll_pois = -nll0(qp)
    mu0 = exp.(qp[1] .+ s.X * qp[2:end]) .* s.T
    theta0 = clamp(sum((s.N .- mu0) .^ 2 .- mu0) / max(sum(mu0 .^ 2), 1e-9), 0.01, 5.0)
    nll(q) = -sum(loglik_frailty_gamma(q[1], q[2], q[3:end], s))
    lower = vcat(0.0, qp[1] - 6.0, qp[2:end] .- 6.0); upper = vcat(theta_max, qp[1] + 6.0, qp[2:end] .+ 6.0)
    best = nothing
    for t0 in (theta0, 0.05, 1.0)
        x0 = clamp.(vcat(t0, qp), lower .+ 1e-9, upper .- 1e-9)
        res = _box_opt(nll, x0, lower, upper)
        (best === nothing || Optim.minimum(res) < Optim.minimum(best)) && (best = res)
    end
    θi = Optim.minimizer(best); ll_full = -Optim.minimum(best)
    interior = ll_full > ll_pois && θi[1] > THETA_TOL
    lrt = max(0.0, 2 * (ll_full - ll_pois))
    if interior
        θ = θi; f_vec = q -> loglik_frailty_gamma(q[1], q[2], q[3:end], s)
    else
        θ = qp; f_vec = q -> loglik_frailty_gamma(0.0, q[1], q[2:end], s); ll_full = ll_pois
    end
    C, V = _cov_sandwich(f_vec, θ)
    se = _se(C); sr = _se(V); k0 = interior ? 0 : 1
    return (theta = interior ? θ[1] : 0.0, log_lam = θ[2-k0], coef = θ[3-k0:end], se_theta = interior ? se[1] : NaN,
            se_log_lam = se[2-k0], se_coef = se[3-k0:end], se_theta_robust = interior ? sr[1] : NaN,
            se_coef_robust = sr[3-k0:end], cov = C, cov_robust = V, loglik = ll_full, ll_subject = f_vec(θ),
            loglik_pois = ll_pois, log_lam_poisson = qp[1], coef_poisson = qp[2:end], lrt = lrt,
            p_theta_eq_0 = lrt > 0 ? 0.5 * _chi2_1_sf(lrt) : 1.0, interior = interior, n_subjects = s.n,
            n_events = Int(sum(s.N)), converged = Optim.converged(best), subject_ids = s.ids)
end

"""
    fit_nhpp_weibull(d::RecurrentData)

Maximum likelihood for the trend competitor: a non-homogeneous Poisson process with intensity e^{xᵢ'β}(k/σ)(t/σ)^{k−1}
([`loglik_nhpp_weibull`](@ref)): no memory and no heterogeneity, but a rate that falls (k < 1) or rises (k > 1). k = 1
is the homogeneous Poisson model, an interior point, tested with an ordinary χ²₁ likelihood-ratio test. Parameters
`(log k, log σ, β)`; derivatives exact (ForwardDiff).

# Returns
A named tuple with `k`, `log_k`, `log_sigma`, `coef`, `se_log_k`, `se_coef`, `se_log_k_robust`, `se_coef_robust`,
`cov`, `cov_robust`, `loglik`, `ll_subject`, `loglik_pois`, `lrt`, `p_k_eq_1`, `n_subjects`, `n_events`, `converged`.

# Examples
```jldoctest
julia> using Comes

julia> w = fit_nhpp_weibull(example_cohort());

julia> round(w.k; digits = 3), round.(w.coef; digits = 3)
(0.714, [0.804, -0.239])
```
"""
function fit_nhpp_weibull(d::RecurrentData)
    s = subject_design(d); p = size(s.X, 2)
    ls0 = -_start_rate(s)
    nll1(q) = -sum(loglik_nhpp_weibull(0.0, q[1], q[2:end], s))
    q1 = _newton(nll1, vcat(ls0, zeros(p)))
    ll_pois = -nll1(q1)
    nll(q) = -sum(loglik_nhpp_weibull(q[1], q[2], q[3:end], s))
    lower = vcat(log(0.2), q1[1] - 8.0, q1[2:end] .- 6.0); upper = vcat(log(5.0), q1[1] + 8.0, q1[2:end] .+ 6.0)
    best = nothing
    for k0 in (0.7, 1.0, 1.4)
        x0 = clamp.(vcat(log(k0), q1), lower .+ 1e-9, upper .- 1e-9)
        res = _box_opt(nll, x0, lower, upper)
        (best === nothing || Optim.minimum(res) < Optim.minimum(best)) && (best = res)
    end
    θ = Optim.minimizer(best); ll_full = -Optim.minimum(best)
    if ll_pois > ll_full
        θ = vcat(0.0, q1); ll_full = ll_pois
    end
    lrt = max(0.0, 2 * (ll_full - ll_pois))
    f_vec = q -> loglik_nhpp_weibull(q[1], q[2], q[3:end], s)
    C, V = _cov_sandwich(f_vec, θ)
    se = _se(C); sr = _se(V)
    return (k = exp(θ[1]), log_k = θ[1], log_sigma = θ[2], coef = θ[3:end], se_log_k = se[1], se_coef = se[3:end],
            se_log_k_robust = sr[1], se_coef_robust = sr[3:end], cov = C, cov_robust = V, loglik = ll_full,
            ll_subject = f_vec(θ), loglik_pois = ll_pois, lrt = lrt, p_k_eq_1 = _chi2_1_sf(lrt), n_subjects = s.n,
            n_events = Int(sum(s.N)), converged = Optim.converged(best), subject_ids = s.ids)
end

"""
    vuong(ll1, ll2) -> NamedTuple

Vuong's test for two non-nested models from their per-subject log-likelihoods (vectors, or fits with a `ll_subject`
field): with mᵢ = ll1ᵢ − ll2ᵢ, `V = √n mean(m) / sd(m)`; V > 0 favours the first model. When the two models coincide,
sd(m) vanishes and V = 0 is returned. Returns `(V, p, n, mean_diff)`, p two-sided.

# Examples
```jldoctest
julia> using Comes

julia> d = example_cohort();

julia> round(vuong(fit_memory(d).ll_subject, fit_frailty_gamma(d).ll_subject).V; digits = 2)
7.74
```
"""
function vuong(ll1::AbstractVector, ll2::AbstractVector)
    m = ll1 .- ll2; n = length(m)
    sd = n > 1 ? sqrt(sum((m .- sum(m) / n) .^ 2) / (n - 1)) : 0.0
    (!isfinite(sd) || sd < 1e-12) && return (V = 0.0, p = 1.0, n = n, mean_diff = sum(m) / n)
    V = sqrt(n) * (sum(m) / n) / sd
    return (V = V, p = SpecialFunctions.erfc(abs(V) / sqrt(2)), n = n, mean_diff = sum(m) / n)
end
vuong(f1::NamedTuple, f2::NamedTuple) = vuong(f1.ll_subject, f2.ll_subject)
