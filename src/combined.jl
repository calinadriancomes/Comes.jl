# combined.jl — memory and gamma frailty in one likelihood, exact times (port of combined.py; session 31)
# RO: modelul combinat memorie + fragilitate gamma pe timpi exacți: integrala pe Z prin trapezul în log z pe ferestre
# proprii fiecărui subiect (aceleași ferestre și pași ca în Python și R); derivatele exacte prin ForwardDiff.

const H0_COMB = 0.2      # base trapezoid step in log z
const SHARP_COMB = 10.0  # above m + 1/θ > SHARP the step shrinks as √(SHARP/(m + 1/θ))
const TAIL_COMB = 25.0   # the window covers the integrand down to e^{−25} of its peak
const THETA_INT = 1e-4   # θ̂ below this is treated as the boundary for the covariances

"""
    ExactData(d::RecurrentData)

The exact-time data of the combined model: per subject (sorted identifiers) the complete gaps `g`, the censored gaps
`c`, their numbers `m` and `mc`, the time at risk `T` and the covariate row `X`; `A` is the [`gap_arrays`](@ref) of the
cohort and `obs_ids` the subject of each of its gaps (complete first, then censored).
"""
struct ExactData
    g::Vector{Vector{Float64}}
    c::Vector{Vector{Float64}}
    m::Vector{Float64}
    mc::Vector{Float64}
    T::Vector{Float64}
    X::Matrix{Float64}
    n::Int
    ids::Vector{Int}
    A::NamedTuple
    obs_ids::Vector{Int}
end

function ExactData(d::RecurrentData)
    A = gap_arrays(d)
    ids = sort(unique(d.id)); pos = Dict(v => i for (i, v) in enumerate(ids)); n = length(ids)
    g = [Float64[] for _ in 1:n]; c = [Float64[] for _ in 1:n]; X = zeros(n, size(d.X, 2))
    for (r, id) in enumerate(A.idg)
        push!(g[pos[id]], A.g[r]); X[pos[id], :] .= A.Xg[r, :]
    end
    for (r, id) in enumerate(A.idc)
        push!(c[pos[id]], A.c[r]); X[pos[id], :] .= A.Xc[r, :]
    end
    T = [sum(g[i]; init = 0.0) + sum(c[i]; init = 0.0) for i in 1:n]
    ExactData(g, c, Float64.(length.(g)), Float64.(length.(c)), T, X, n, ids, A, vcat(A.idg, A.idc))
end

_logsumexp(v) = (mx = maximum(v); isfinite(_val(mx)) ? mx + log(sum(exp.(v .- mx))) : mx)
_log_gamma_y(y, θ) = (k = 1 / θ; k * y - exp(y) / θ - loggamma(k) - k * log(θ))

# log Lᵢ as a function of (α, θ, ηᵢ) on exact times, for α < 1 and θ > 0: the trapezoid in y = log z on a window
# centred on the approximate mode, with the step shrinking for sharp integrands (combined.py, _windows and _exact_core).
function _combined_core(α, θ, lin::AbstractVector, ex::ExactData; safety = 1.0)
    ml = MittagLeffler(α); r = ml.r; w = ml.w
    wr_ = w .* r
    k = 1 / θ
    h0 = min(H0_COMB, 0.4 * α)
    G1a = gamma(1 + α)
    T = promote_type(typeof(α), typeof(θ), eltype(lin))
    out = Vector{T}(undef, ex.n)
    Threads.@threads for i in 1:ex.n                              # the subjects in parallel (session 33)
        m = ex.m[i]; a = m + k
        expo = exp(lin[i]) * ex.T[i]^α / G1a
        ystar = log((k + m) / (k + expo))
        sd = 1 / sqrt(a)
        weak = min(1.0, 50 / k); slack = 2 * weak
        wl = (min(max(TAIL_COMB / a, 10 * sd), 1500.0) + slack) * safety
        wr = min(14.0, max(4 * weak, 10 * sd + slack)) * safety
        h = h0 * min(1.0, sqrt(SHARP_COMB / a)) / safety
        nn = floor(Int, _val((wl + wr) / h)) + 1
        v = Vector{T}(undef, nn)
        for t in 0:nn-1
            y = ystar - wl + t * h
            u = lin[i] + y; s = exp(u / α)
            ell = zero(T)
            for gg in ex.g[i]
                x = gg * s
                ell += log(max(sum(wr_[j] * exp(-(x * r[j])) for j in eachindex(r)), 1e-300)) + u / α
            end
            for cc in ex.c[i]
                x = cc * s
                ell += log(max(sum(w[j] * exp(-(x * r[j])) for j in eachindex(r)), 1e-300))
            end
            v[t+1] = ell + log(h) + _log_gamma_y(y, θ)
        end
        out[i] = _logsumexp(v)
    end
    return out
end

"""
    loglik_combined_exact(q, ex::ExactData; safety = 1.0) -> Vector

Per-subject log-likelihood of the combined model at `q = (α, θ, log λ, β₁ … β_p)` on exact times: the memory model with
a gamma frailty (mean 1, variance θ) multiplying each subject's operational rate, integrated by the trapezoidal rule in
log z. θ = 0 is exactly the memory model ([`loglik_obs`](@ref)) and α = 1 exactly the Poisson–gamma model
([`loglik_frailty_gamma`](@ref)). `safety > 1` doubles the windows and halves the step (a check of the quadrature).
"""
function loglik_combined_exact(q::AbstractVector, ex::ExactData; safety = 1.0)
    α = q[1]; θ = q[2]; ll = q[3]; β = q[4:end]
    if _val(θ) < THETA_TOL
        out = _per_subject(loglik_obs(vcat(α, ll, β), ex.A), ex.obs_ids)
    elseif _val(α) >= 1 - 1e-12
        out = loglik_frailty_gamma(θ, ll, β, (N = ex.m, T = ex.T, X = ex.X))
    else
        out = _combined_core(α, θ, ll .+ ex.X * β, ex; safety = safety)
    end
    return [isfinite(_val(v)) ? v : oftype(v, -745.0) for v in out]
end

_chi2_2_sf(x) = x <= 0 ? 1.0 : exp(-x / 2)

"""Weights (χ²₀, χ²₁, χ²₂) of the joint boundary test with correlation ρ of the estimates (Self and Liang 1987, case 7)."""
function chibar2_weights(ρ)
    ρ = isfinite(ρ) ? clamp(ρ, -1.0, 1.0) : 0.0
    w0 = acos(ρ) / (2π)
    return [w0, 0.5, 0.5 - w0]
end

"""
    fit_combined(d::RecurrentData; alpha_bounds = (0.3, 1.0), theta_max = 50.0, check = true, n_starts = 2,
                 start = nothing)

Memory and gamma frailty in one likelihood, on exact times. Each subject's operational rate is Zᵢ λ e^{xᵢ'β}, with Zᵢ
gamma distributed (mean 1, variance θ), and the events run on a memory clock of order α. The model contains memory
alone (θ = 0), frailty alone (α = 1) and Poisson (both) as boundary cases, so each departure from Poisson is tested in
the presence of the other: α = 1 with θ free and θ = 0 with α free (boundary tests, p = ½ P(χ²₁ > LRT)), and the joint
test (α, θ) = (1, 0) with the χ̄² mixture whose weights depend on the correlation ρ of the estimates. The separate
fits ([`fit_memory`](@ref), [`fit_frailty_gamma`](@ref)) give the starting values and the restricted models; the
maximum is taken over the interior fit and the three boundary candidates, as in the Python and R packages. Derivatives
(gradient, Hessian, scores) are exact (ForwardDiff).

# Returns
A named tuple with `alpha`, `theta`, `log_lam`, `coef`, `se_alpha`, `se_theta`, `se_coef`, `se_coef_robust`, `cov`,
`cov_robust` (order α, θ, log λ, β), `loglik`, `ll_subject`, `loglik_memory`, `loglik_gamma`, `loglik_pois`, the tests
`lrt_alpha`, `p_alpha_eq_1`, `lrt_theta`, `p_theta_eq_0`, `lrt_joint`, `p_joint`, `rho`, `weights`, `which`
(`"full"`, `"memory"`, `"gamma"` or `"poisson"`), `interior_alpha`, `interior_theta`, `quad_check`, `converged`,
`memory_fit`, `gamma_fit`.
"""
function fit_combined(d::RecurrentData; alpha_bounds = (0.3, 1.0), theta_max::Float64 = 50.0, check::Bool = true,
                      n_starts::Int = 2, start = nothing)
    ex = ExactData(d); p = size(ex.X, 2); kk = 3 + p
    fm = start !== nothing && haskey(start, :memory) ? start.memory : fit_memory(d)
    fg = start !== nothing && haskey(start, :gamma) ? start.gamma : fit_frailty_gamma(d)
    ll_m = fm.loglik; ll_g = fg.loglik; ll_p = fm.loglik_exp
    al_m = fm.alpha; th_g = fg.theta
    fl(q) = loglik_combined_exact(q, ex)
    nll(q) = -sum(fl(q))
    a0 = (fm.log_lam + fg.log_lam) / 2; b0 = (fm.coef .+ fg.coef) ./ 2
    al0 = al_m < 1 - 1e-3 ? al_m : 0.9
    th0 = th_g > 0.02 ? th_g : 0.1
    starts = [vcat(al0, th0, a0, b0), vcat(0.5 * (1 + al0), 0.5 * th0 + 0.05, a0, b0)][1:max(1, n_starts)]
    lower = vcat(alpha_bounds[1], 0.0, a0 - 6.0, b0 .- 4.0)
    upper = vcat(alpha_bounds[2] - BOUNDARY_TOL / 10, theta_max, a0 + 6.0, b0 .+ 4.0)
    best = nothing
    grad(x, f0) = ForwardDiff.gradient(nll, x)
    for s0 in starts                                              # projected L-BFGS with the exact gradient (session 33)
        res = _lbfgsb(nll, grad, clamp.(s0, lower .+ 1e-9, upper .- 1e-9), lower, upper; ftol = 1e-11, pgtol = 1e-7, iterations = 1000)
        (best === nothing || res.minimum < best.minimum) && (best = res)
    end
    ll_full = -best.minimum; q_full = best.minimizer
    cands = [("full", ll_full, q_full), ("memory", ll_m, vcat(al_m, 0.0, fm.log_lam, fm.coef)),
             ("gamma", ll_g, vcat(1.0, th_g, fg.log_lam, fg.coef)), ("poisson", ll_p, vcat(1.0, 0.0, fg.log_lam_poisson, fg.coef_poisson))]
    which, ll_hat, q_hat = cands[argmax([c[2] for c in cands])]
    if which != "full" && ll_hat - ll_full < 1e-7
        which, ll_hat, q_hat = "full", ll_full, q_full
    end
    int_a = q_hat[1] < alpha_bounds[2] - BOUNDARY_TOL; int_t = q_hat[2] > THETA_INT
    if which == "full" && !(int_a && int_t)
        which = int_a ? "memory" : (int_t ? "gamma" : "poisson")
    end
    lrt_a = max(0.0, 2 * (ll_hat - ll_g)); lrt_t = max(0.0, 2 * (ll_hat - ll_m)); lrt_j = max(0.0, 2 * (ll_hat - ll_p))
    C = fill(NaN, kk, kk); V = fill(NaN, kk, kk); ρ = NaN
    if which == "full"
        Hinv, Vr = _cov_sandwich(fl, q_hat)
        C .= Hinv; V .= Vr
        C[1, 1] > 0 && C[2, 2] > 0 && (ρ = -C[1, 2] / sqrt(C[1, 1] * C[2, 2]))
    else
        qn = copy(q_hat); qn[1] = min(qn[1], 1 - 3e-3); qn[2] = max(qn[2], 3e-3)
        try
            Cn = Matrix(inv(Symmetric(ForwardDiff.hessian(nll, qn))))
            Cn[1, 1] > 0 && Cn[2, 2] > 0 && (ρ = -Cn[1, 2] / sqrt(Cn[1, 1] * Cn[2, 2]))
        catch
        end
        if which == "memory"
            rows = fm.interior ? vcat(1, 3:kk) : collect(3:kk)
            C[rows, rows] .= fm.cov; V[rows, rows] .= fm.cov_robust
        else
            rows = fg.interior ? collect(2:kk) : collect(3:kk)
            C[rows, rows] .= fg.cov; V[rows, rows] .= fg.cov_robust
        end
    end
    wts = chibar2_weights(ρ)
    se = [isfinite(C[j, j]) && C[j, j] > 0 ? sqrt(C[j, j]) : NaN for j in 1:kk]
    sr = [isfinite(V[j, j]) && V[j, j] > 0 ? sqrt(V[j, j]) : NaN for j in 1:kk]
    ll_subj = fl(q_hat)
    qc = check && which == "full" ? sum(loglik_combined_exact(q_hat, ex; safety = 2.0)) - sum(ll_subj) : NaN
    bp(x) = x > 0 ? 0.5 * _chi2_1_sf(x) : 1.0
    return (alpha = q_hat[1], theta = q_hat[2], log_lam = q_hat[3], coef = q_hat[4:end], se_alpha = se[1], se_theta = se[2],
            se_log_lam = se[3], se_coef = se[4:end], se_coef_robust = sr[4:end], cov = C, cov_robust = V, loglik = ll_hat,
            ll_subject = ll_subj, loglik_memory = ll_m, loglik_gamma = ll_g, loglik_pois = ll_p, loglik_free = ll_full,
            lrt_alpha = lrt_a, p_alpha_eq_1 = bp(lrt_a), lrt_theta = lrt_t, p_theta_eq_0 = bp(lrt_t), lrt_joint = lrt_j,
            p_joint = lrt_j > 0 ? wts[2] * _chi2_1_sf(lrt_j) + wts[3] * _chi2_2_sf(lrt_j) : 1.0, rho = ρ, weights = wts,
            which = which, interior_alpha = int_a, interior_theta = int_t, interior = int_a && int_t, quad_check = qc,
            converged = best.converged, memory_fit = fm, gamma_fit = fg, subject_ids = ex.ids)
end
