# fit_memcox.jl — the flexible operational baseline (session 17)
# RO: modelul flexibil („Cox cu ceas cu memorie"). fit_memcox: optimizarea comună în (α, log λ₁ … log λ_K, β) cu L-BFGS
# în cutie; gradientul e exact în (log λ, β) (ForwardDiff prin filtru) și prin diferențe centrale în α (pasul 5e-3: α
# intră prin tabelele nucleului, interpolate liniar). fit_memcox_profile: α prin Brent pe profil (mai lent, pentru
# verificare). SE: Hessiana exactă în (log λ, β), derivatele în α prin diferențe centrale cu pasul 1e-2 (theory §19.3);
# sandwich pe subiecți cu scorurile exacte în (log λ, β). Frontiera α = 1 (NHPP pe bucăți în timp fizic, formă închisă),
# tăieturile implicite și unirea bucăților sărace: sesiunea 38 (ca în Python și R).

"""
    default_cuts(alpha_ref, tau, K; fracs = nothing)

Cut points of the flexible baseline at fractions of the expected operational time at the end of follow-up,
E{E_α(τ)} = τ^α / Γ(1 + α): (0.15, 0.45, 1.0) for K = 4, (0.5) for 2, (0.3, 0.9) for 3, (0.1, 0.3, 0.6, 1.1) for 5, and an
even split of [0, 1.2] otherwise. The same rule as the Python and R packages.

# Examples
```jldoctest
julia> using Comes

julia> round.(default_cuts(0.75, 10.0, 4); digits = 4)
3-element Vector{Float64}:
 0.9178
 2.7534
 6.1186
```
"""
function default_cuts(alpha_ref::Real, tau::Real, K::Int; fracs = nothing)
    s_ref = tau^alpha_ref / gamma(1 + alpha_ref)
    if fracs === nothing
        table = Dict(2 => [0.5], 3 => [0.3, 0.9], 4 => [0.15, 0.45, 1.0], 5 => [0.1, 0.3, 0.6, 1.1])
        fracs = get(table, K, collect(range(0, 1.2; length = K + 1))[2:end-1])
    end
    return s_ref .* Float64.(fracs)
end

"""
    merge_sparse_cuts(cuts, s_events, min_events)

Drops cut points until every piece holds at least `min_events` events, counted on the approximate operational times
`s_events`; each time the poorest piece is merged with its poorer neighbour (as in the Python and R packages).
"""
function merge_sparse_cuts(cuts::AbstractVector{Float64}, s_events::AbstractVector{Float64}, min_events::Integer)
    c = collect(cuts)
    while !isempty(c)
        counts = zeros(Int, length(c) + 1)
        for v in s_events; counts[searchsortedlast(c, v) + 1] += 1; end
        j = argmin(counts)                                # the first minimum, as numpy.argmin
        counts[j] >= min_events && break
        if j == 1
            deleteat!(c, 1)
        elseif j == length(c) + 1
            deleteat!(c, length(c))
        else                                              # merged with the poorer neighbour: the cut between them goes
            deleteat!(c, counts[j-1] <= counts[j+1] ? j - 1 : j)
        end
    end
    return c
end

"""
    loglik_nhpp_piecewise(log_lams, β, coh::FilterCohort, cuts; per_subject = false)

The α = 1 boundary of the flexible model: a Poisson process in calendar time with the piecewise-constant rate
λ_k e^{x'β} on the same cut points, `Σⱼ log μ(tⱼ) − e^{x'β} Λ₀(τᵢ)` per subject, in closed form.
"""
function loglik_nhpp_piecewise(log_lams::AbstractVector, β::AbstractVector, coh::FilterCohort, cuts::AbstractVector{Float64};
                               per_subject::Bool = false)
    lin = coh.X * β
    Lam = coh.common_tau ? fill(piecewise_cum([coh.tau], cuts, log_lams)[1], coh.n) : piecewise_cum(coh.taus, cuts, log_lams)
    T = promote_type(eltype(log_lams), eltype(lin)); ll = zeros(T, coh.n)
    for i in 1:coh.n
        t = 0.0; s = zero(T)
        for j in 1:coh.N[i]
            t += coh.gaps[j, i]
            s += log_lams[searchsortedlast(cuts, t) + 1]
        end
        ll[i] = s + coh.N[i] * lin[i] - exp(lin[i]) * Lam[i]
    end
    return per_subject ? ll : sum(ll)
end

"""At α = 1 the pieces that start after τ have no exposure and are dropped (their rate is not identified)."""
function _fit_nhpp_piecewise(coh::FilterCohort, cuts, ll0, b0)
    cuts_eff = cuts[cuts .< coh.tau * (1 - 1e-9)]; Ke = length(cuts_eff) + 1; p = length(b0)
    f(q) = -loglik_nhpp_piecewise(q[1:Ke], q[Ke+1:end], coh, cuts_eff)
    lower = vcat(fill(ll0 - 4.0, Ke), fill(-6.0, p)); upper = vcat(fill(ll0 + 4.0, Ke), fill(6.0, p))
    res = _box_opt(f, clamp.(vcat(fill(ll0, Ke), b0), lower .+ 1e-9, upper .- 1e-9), lower, upper)
    q = Optim.minimizer(res)
    fv = q -> loglik_nhpp_piecewise(q[1:Ke], q[Ke+1:end], coh, cuts_eff; per_subject = true)
    return (params = q, cuts = cuts_eff, Ke = Ke, loglik = -Optim.minimum(res), ll_subject = fv(q), f_vec = fv)
end

function _resolve_cuts(d, coh, cuts, K, st, alpha_bounds, min_events)
    a_ref = clamp(st.alpha, alpha_bounds[1], alpha_bounds[2])
    c = cuts === nothing ? default_cuts(a_ref, coh.tau, K) : collect(Float64, cuts)
    if min_events !== nothing
        c = merge_sparse_cuts(c, d.stop[d.event] .^ a_ref ./ gamma(1 + a_ref), min_events)
    end
    return c
end

function _inner_fit(α, coh, grid, cuts, K, x0, lower, upper; g_tol = 1e-7, direct = true)
    f(φ) = -loglik_filter(α, φ[1:K], φ[K+1:end], coh, grid, cuts; direct = direct)
    res = _box_opt(f, clamp.(x0, lower .+ 1e-10, upper .- 1e-10), lower, upper; g_tol = g_tol, outer_iterations = 10)
    return -Optim.minimum(res), Optim.minimizer(res), res
end

"""Covarianțele Hessiană și sandwich la (α̂, φ̂): exacte în φ, diferențe centrale în α. / Model and sandwich covariances."""
function _flex_cov(α̂, φ̂, ll_hat, coh, grid, cuts, K, p, alpha_bounds, fd_alpha, direct)
    fφ(α) = φ -> loglik_filter(α, φ[1:K], φ[K+1:end], coh, grid, cuts; direct = direct)
    Hφ = ForwardDiff.hessian(fφ(α̂), φ̂)
    e = min(fd_alpha, (alpha_bounds[2] - α̂) / 2.5, (α̂ - alpha_bounds[1]) / 2.5)
    gp = ForwardDiff.gradient(fφ(α̂ + e), φ̂); gm = ForwardDiff.gradient(fφ(α̂ - e), φ̂)
    lp = fφ(α̂ + e)(φ̂); lm = fφ(α̂ - e)(φ̂)
    k = 1 + K + p
    Hm = zeros(k, k)
    Hm[1, 1] = (lp - 2 * ll_hat + lm) / e^2
    Hm[1, 2:end] .= (gp .- gm) ./ (2e); Hm[2:end, 1] .= Hm[1, 2:end]
    Hm[2:end, 2:end] .= Hφ
    cov = inv(Symmetric(-Hm))
    sφ(α) = φ -> loglik_filter(α, φ[1:K], φ[K+1:end], coh, grid, cuts; per_subject = true, direct = direct)
    Jφ = ForwardDiff.jacobian(sφ(α̂), φ̂)
    sα = (sφ(α̂ + e)(φ̂) .- sφ(α̂ - e)(φ̂)) ./ (2e)
    G = hcat(sα, Jφ)
    return Matrix(cov), Matrix(cov * (G' * G) * cov)
end

function _flex_result(α̂, φ̂, ll_hat, cov, V, cuts, K, n_eval, seconds, converged)
    se = sqrt.(max.(diag(cov), 0)); se_rob = sqrt.(max.(diag(V), 0))
    return (alpha = α̂, log_lams = φ̂[1:K], coef = φ̂[K+1:end], loglik = ll_hat, se_alpha = se[1], se_alpha_robust = se_rob[1],
            se_coef = se[2+K:end], se_coef_robust = se_rob[2+K:end], cov = cov, cov_robust = V, cuts = collect(cuts), K = K,
            n_eval = n_eval, n_profile = n_eval, seconds = seconds, converged = converged)
end

function _flex_setup(d, cuts, h, alpha_bounds, lam_halfwidth, start; K = 4, min_events = nothing)
    coh = FilterCohort(d); grid = OperationalGrid(coh.tau; h = h, alpha_min = alpha_bounds[1])
    st = start === nothing ? fit_memory(d) : start
    cuts = _resolve_cuts(d, coh, cuts, K, st, alpha_bounds, min_events)
    K = length(cuts) + 1; p = coh.p
    ll0 = st.log_lam; b0 = collect(st.coef)
    lower = vcat(fill(ll0 - lam_halfwidth, K), b0 .- 3.0); upper = vcat(fill(ll0 + lam_halfwidth, K), b0 .+ 3.0)
    return coh, grid, K, p, st, ll0, b0, lower, upper, cuts
end

"""
    fit_memcox(d; cuts = nothing, K = 4, h = 0.02, alpha_bounds = (0.5, 0.95), lam_halfwidth = 2.5, start = nothing, direct = true)

The "Cox model with a memory clock": memory with a flexible operational baseline λ₀(s) e^{x'β}, λ₀ piecewise constant
on the K = length(cuts) + 1 pieces of operational time defined by `cuts`. The likelihood is the forward filter
[`loglik_filter`](@ref), and `(α, log λ₁ … log λ_K, β)` are fitted jointly by box-constrained L-BFGS, with the exact
gradient in (log λ, β) and a central difference in α. The boundary α = 1 (a piecewise-constant Poisson process in
calendar time, [`loglik_nhpp_piecewise`](@ref)) is evaluated exactly: if it is at least as good as the best interior fit,
or the interior fit stops at the upper bound of α, α̂ = 1 is reported, with the estimates and standard errors of the
boundary model. The boundary test of α = 1 uses the same piecewise baseline.

# Arguments
- `d::RecurrentData`: the cohort.
- `cuts = nothing`: the K − 1 cut points in operational time; by default [`default_cuts`](@ref) with α̂ from
  [`fit_memory`](@ref) (clamped to `alpha_bounds`), as in the Python and R packages.
- `K = 4`: the number of pieces when `cuts` is not given.
- `min_events = nothing`: if given, cut points are removed ([`merge_sparse_cuts`](@ref)) until every piece holds at least
  this many events, counted on approximate operational times.
- `h = 0.02`: step of the operational grid.
- `alpha_bounds = (0.5, 0.95)`: search interval for α.
- `lam_halfwidth = 2.5`: half-width of the box of each `log λ_k` around the starting log λ.
- `start = nothing`: a [`fit_memory`](@ref) result for the starting values (computed when omitted).
- `fd_alpha_grad = 5e-3`, `fd_alpha = 1e-2`: difference steps in α for the gradient and for the Hessian.
- `direct = true`: direct (smooth) instead of FFT convolutions.
- `g_tol = 1e-6`: gradient tolerance of the optimiser.

# Returns
A named tuple with `alpha`, `log_lams`, `coef`, `loglik`, the standard errors `se_alpha`, `se_coef` (Hessian) and
`se_alpha_robust`, `se_coef_robust` (sandwich, clustered by subject), `cov`, `cov_robust`, `cuts`, `K`, `n_eval`,
`seconds` and `converged`; `boundary` (true when α̂ = 1), `loglik_alpha1`, `lrt_memory` and `p_memory` (the boundary test
of α = 1), `lrt_baseline` (flexible against constant baseline, K − 1 degrees of freedom), `alpha_grid` and `loglik_grid`
(the interior optimum) and `ll_subject`. On the boundary, the rates of pieces without exposure are `NaN`.

# Examples
```julia
using Comes, SpecialFunctions
d = example_cohort()
f = fit_memory(d)
m = fit_memcox(d; start = f)                     # about 1 minute for 200 subjects; K = 4 pieces by default
m.alpha, m.coef, m.boundary, m.lrt_memory
```
"""
function fit_memcox(d::RecurrentData; cuts = nothing, K::Int = 4, min_events = nothing, h::Float64 = 0.02,
                    alpha_bounds = (0.5, 0.95), lam_halfwidth::Float64 = 2.5, start = nothing, fd_alpha_grad::Float64 = 5e-3,
                    fd_alpha::Float64 = 1e-2, direct::Bool = true, g_tol::Float64 = 1e-6)
    coh, grid, K, p, st, ll0, b0, lower, upper, cuts = _flex_setup(d, cuts, h, alpha_bounds, lam_halfwidth, start;
                                                                   K = K, min_events = min_events)
    b1 = _fit_nhpp_piecewise(coh, cuts, ll0, b0)
    lo = vcat(alpha_bounds[1] + 2fd_alpha_grad, lower); hi = vcat(alpha_bounds[2] - 2fd_alpha_grad, upper)
    nev = Ref(0)
    f(θ) = (nev[] += 1; -loglik_filter(θ[1], θ[2:1+K], θ[2+K:end], coh, grid, cuts; direct = direct))
    function g!(G, θ)
        fφ = φ -> -loglik_filter(θ[1], φ[1:K], φ[K+1:end], coh, grid, cuts; direct = direct)
        G[2:end] .= ForwardDiff.gradient(fφ, θ[2:end])
        e = fd_alpha_grad
        G[1] = (-loglik_filter(θ[1] + e, θ[2:1+K], θ[2+K:end], coh, grid, cuts; direct = direct) +
                loglik_filter(θ[1] - e, θ[2:1+K], θ[2+K:end], coh, grid, cuts; direct = direct)) / (2e)
        nev[] += 2
        return G
    end
    a0 = clamp(st.alpha, lo[1] + 0.02, hi[1] - 0.02)
    θ0 = clamp.(vcat(a0, fill(ll0, K), b0), lo .+ 1e-10, hi .- 1e-10)
    t0 = time()
    res = Optim.optimize(f, g!, lo, hi, θ0, Optim.Fminbox(Optim.LBFGS()),
                         Optim.Options(g_tol = g_tol, f_reltol = 1e-12, outer_iterations = 10))
    θ̂ = Optim.minimizer(res); ll_grid = -Optim.minimum(res)
    boundary = b1.loglik >= ll_grid || θ̂[1] >= hi[1] - 1e-3
    if !boundary
        cov, V = _flex_cov(θ̂[1], θ̂[2:end], ll_grid, coh, grid, cuts, K, p, alpha_bounds, fd_alpha, direct)
        out = _flex_result(θ̂[1], θ̂[2:end], ll_grid, cov, V, cuts, K, nev[], time() - t0, Optim.converged(res))
        ll_subject = loglik_filter(θ̂[1], θ̂[2:1+K], θ̂[2+K:end], coh, grid, cuts; per_subject = true, direct = direct)
    else                                                  # the boundary model: exact Hessian and sandwich
        C1, V1 = _cov_sandwich(b1.f_vec, b1.params); Ke = b1.Ke
        lams = fill(NaN, K); lams[1:Ke] .= b1.params[1:Ke]
        se1 = _se(C1); sr1 = _se(V1)
        out = (alpha = 1.0, log_lams = lams, coef = b1.params[Ke+1:end], loglik = b1.loglik, se_alpha = NaN,
               se_alpha_robust = NaN, se_coef = se1[Ke+1:end], se_coef_robust = sr1[Ke+1:end], cov = C1, cov_robust = V1,
               cuts = collect(cuts), K = K, n_eval = nev[], n_profile = nev[], seconds = time() - t0,
               converged = Optim.converged(res))
        ll_subject = b1.ll_subject
    end
    lrt_memory = max(0.0, 2 * (ll_grid - b1.loglik))
    lrt_baseline = hasproperty(st, :loglik) ? max(0.0, 2 * (out.loglik - st.loglik)) : NaN
    return merge(out, (boundary = boundary, loglik_alpha1 = b1.loglik, lrt_memory = lrt_memory,
                       p_memory = lrt_memory > 0 ? 0.5 * _chi2_1_sf(lrt_memory) : 1.0, lrt_baseline = lrt_baseline,
                       alpha_grid = θ̂[1], loglik_grid = ll_grid, ll_subject = ll_subject))
end

"""
    fit_memcox_profile(d; cuts, ...)

The model of [`fit_memcox`](@ref) fitted by profiling α with Brent's method: each profile point maximises over
(log λ, β) with the exact gradient. It is several times slower than `fit_memcox` and reaches the same optimum; it is
kept as a check, with the same arguments plus `alpha_tol = 1e-4` (the tolerance of Brent's search).
"""
function fit_memcox_profile(d::RecurrentData; cuts = nothing, K::Int = 4, h::Float64 = 0.02, alpha_bounds = (0.5, 0.95),
                            lam_halfwidth::Float64 = 2.5, start = nothing, alpha_tol::Float64 = 1e-4, fd_alpha::Float64 = 1e-2,
                            direct::Bool = true)
    coh, grid, K, p, st, ll0, b0, lower, upper, cuts = _flex_setup(d, cuts, h, alpha_bounds, lam_halfwidth, start; K = K)
    warm = Ref(vcat(fill(ll0, K), b0)); n_inner = Ref(0)
    function prof(α)
        v, φ, _ = _inner_fit(α, coh, grid, cuts, K, warm[], lower, upper; direct = direct)
        warm[] = φ; n_inner[] += 1
        return v
    end
    t0 = time()
    ro = Optim.optimize(α -> -prof(α), alpha_bounds[1], alpha_bounds[2], Optim.Brent(); abs_tol = alpha_tol)
    α̂ = Optim.minimizer(ro)
    ll_hat, φ̂, inner = _inner_fit(α̂, coh, grid, cuts, K, warm[], lower, upper; g_tol = 1e-9, direct = direct)
    cov, V = _flex_cov(α̂, φ̂, ll_hat, coh, grid, cuts, K, p, alpha_bounds, fd_alpha, direct)
    return _flex_result(α̂, φ̂, ll_hat, cov, V, cuts, K, n_inner[], time() - t0, Optim.converged(inner))
end
