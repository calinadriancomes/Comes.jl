# fit_memory.jl — maximum likelihood for (α, log λ, β) from Mittag-Leffler gaps (port of `comes.ml.fit_ml_cov` in the Python package)
# RO: MLE din intervalele Mittag-Leffler, cu frontiera α = 1 tratată exact (modelul exponențial), Hessiana exactă și
# sandwich-ul pe subiecți prin ForwardDiff (în Python: diferențe finite).

const BOUNDARY_TOL = 2.5e-4      # α̂ > 1 − BOUNDARY_TOL: on the boundary (as in the Python package)

_chi2_1_sf(x) = x <= 0 ? 1.0 : SpecialFunctions.erfc(sqrt(x / 2))

"""L-BFGS în cutie (Optim.Fminbox) cu gradientul exact din ForwardDiff, dat explicit (interfața Optim ≥ 2)."""
function _box_opt(f, x0, lower, upper; g_tol = 1e-9, f_reltol = 1e-12, outer_iterations = 20)
    g!(G, x) = ForwardDiff.gradient!(G, f, x)
    Optim.optimize(f, g!, lower, upper, x0, Optim.Fminbox(Optim.LBFGS()),
                   Optim.Options(g_tol = g_tol, f_reltol = f_reltol, outer_iterations = outer_iterations))
end

function _newton(f, x0; iters = 60, tol = 1e-10)
    x = copy(x0)
    for _ in 1:iters
        g = ForwardDiff.gradient(f, x); H = ForwardDiff.hessian(f, x)
        step = -(Symmetric(H) \ g)
        t = 1.0; f0 = f(x)
        while f(x .+ t .* step) > f0 + 1e-4 * t * dot(g, step) && t > 1e-8
            t /= 2                                  # amortizare: Newton pe o funcție convexă (modelul exponențial)
        end
        x .+= t .* step
        maximum(abs.(t .* step)) < tol && break
    end
    return x
end

function _sandwich(ll_vec, θ, ids, Hinv)
    J = ForwardDiff.jacobian(ll_vec, θ)            # observații × parametri: scorurile pe observație, exacte
    u = unique(ids); pos = Dict(v => i for (i, v) in enumerate(u))
    Gs = zeros(length(u), length(θ))
    for (r, id) in enumerate(ids)
        Gs[pos[id], :] .+= J[r, :]
    end
    return Hinv * (Gs' * Gs) * Hinv
end

"""
    fit_memory(d::RecurrentData; alpha_bounds = (0.3, 1.0), h = 0.05)

Maximum likelihood for the memory model with a constant operational baseline. The gaps between a subject's events are
Mittag-Leffler with survival function `E_α(−λᵢ t^α)`, λᵢ = λ e^{xᵢ'β}, and the last gap of each subject is censored at
its own end of follow-up. The parameters `θ = (α, log λ, β₁ … β_p)` are found by box-constrained L-BFGS with the exact
gradient (three starting values of α). The boundary α = 1, the exponential (Poisson, Andersen–Gill) model, is fitted
exactly and tested by the likelihood ratio with p = ½ P(χ²₁ > LRT); on the boundary the estimates are those of the
exponential model.

# Arguments
- `d::RecurrentData`: the cohort; follow-up may differ between subjects.
- `alpha_bounds = (0.3, 1.0)`: search interval for α.
- `h = 0.05`: step of the spectral grid of the Mittag-Leffler law.

# Returns
A named tuple with `alpha`, `log_lam`, `coef` (β), the standard errors `se_alpha`, `se_log_lam`, `se_coef` (inverse of
the exact Hessian) and `se_alpha_robust`, `se_coef_robust` (sandwich, clustered by subject), the covariances `cov` and
`cov_robust` (order α, log λ, β), `loglik`, the α = 1 fit (`loglik_exp`, `coef_exp`), the boundary test (`lrt`,
`p_alpha_eq_1`), `interior` (false when α̂ = 1), `n_complete`, `n_censored`, `converged`, and the per-subject
log-likelihood `ll_subject` with its `subject_ids` (for [`vuong`](@ref)).

# Examples
```jldoctest
julia> using Comes

julia> f = fit_memory(example_cohort());

julia> round(f.alpha; digits = 3), round.(f.coef; digits = 3)
(0.703, [0.717, -0.266])

julia> round.(f.se_coef_robust; digits = 3), f.p_alpha_eq_1 < 1e-10
([0.095, 0.042], true)
```
"""
function fit_memory(d::RecurrentData; alpha_bounds = (0.3, 1.0), h::Float64 = 0.05)
    A = gap_arrays(d); p = size(d.X, 2)
    ids = vcat(A.idg, A.idc)
    ll0 = log(max(length(A.g), 0.5) / max(sum(A.g) + sum(A.c), 1e-9))
    nll(θ) = -sum(loglik_obs(θ, A))
    # α = 1: modelul exponențial cu covariate (concav în (log λ, β))
    nll_exp(q) = -sum(loglik_obs(vcat(one(eltype(q)), q), A))
    θe = _newton(nll_exp, vcat(ll0, zeros(p)))
    ll_exp = -nll_exp(θe)
    # interiorul: trei porniri în α, ca în Python; L-BFGS cu gradient exact, în cutie
    lower = vcat(alpha_bounds[1], ll0 - 6.0, fill(-6.0, p))
    upper = vcat(alpha_bounds[2] - BOUNDARY_TOL / 10, ll0 + 6.0, fill(6.0, p))
    best = nothing
    for a0 in (0.6, 0.8, 0.95)
        x0 = vcat(a0, θe)
        x0 = clamp.(x0, lower .+ 1e-9, upper .- 1e-9)
        res = _box_opt(nll, x0, lower, upper)
        if best === nothing || Optim.minimum(res) < Optim.minimum(best)
            best = res
        end
    end
    θi = Optim.minimizer(best); ll_full = -Optim.minimum(best)
    interior = ll_full > ll_exp && θi[1] < alpha_bounds[2] - BOUNDARY_TOL
    lrt = max(0.0, 2 * (ll_full - ll_exp))
    if !interior
        ll_full = ll_exp
    end
    pval = lrt > 0 ? 0.5 * _chi2_1_sf(lrt) : 1.0
    if interior
        θ = θi; f_vec = q -> loglik_obs(q, A)
    else
        θ = θe; f_vec = q -> loglik_obs(vcat(one(eltype(q)), q), A)
    end
    H = ForwardDiff.hessian(q -> -sum(f_vec(q)), θ)
    Hinv = inv(Symmetric(H))
    V = _sandwich(f_vec, θ, ids, Matrix(Hinv))
    se = sqrt.(max.(diag(Hinv), 0)); se_rob = sqrt.(max.(diag(V), 0))
    k0 = interior ? 0 : 1                           # pe frontieră α nu are SE
    alpha = interior ? θ[1] : 1.0
    return (alpha = alpha, log_lam = θ[2-k0], coef = θ[3-k0:end], se_alpha = interior ? se[1] : NaN,
            se_alpha_robust = interior ? se_rob[1] : NaN, se_log_lam = se[2-k0], se_coef = se[3-k0:end],
            se_coef_robust = se_rob[3-k0:end], loglik = ll_full, loglik_exp = ll_exp, lrt = lrt, p_alpha_eq_1 = pval,
            interior = interior, coef_exp = θe[2:end], cov = Matrix(Hinv), cov_robust = V,
            n_complete = length(A.g), n_censored = length(A.c), converged = Optim.converged(best),
            ll_subject = _per_subject(f_vec(θ), ids), subject_ids = sort(unique(ids)))
end

"""Per-subject sums of per-observation values, subjects in sorted order (the order of `numpy.unique`)."""
function _per_subject(v::AbstractVector, ids::AbstractVector)
    u = sort(unique(ids)); pos = Dict(x => i for (i, x) in enumerate(u))
    out = zeros(eltype(v), length(u))
    for (r, id) in enumerate(ids)
        out[pos[id]] += v[r]
    end
    return out
end
