# mmpp.jl — the switching-risk competitor: a two-state Markov-modulated Poisson process with gamma frailty (session 33)
# RO: riscul care comută (port din mmpp.py, ca sesiunea 29 în R): algoritmul înainte cu exponențialele 2 × 2 în formă
# închisă, renormalizat după fiecare rând; fragilitatea gamma integrată cu Gauss–Legendre în log z; aceeași
# verosimilitate pe ocupare, cu matricele de tranziție ale unei celule; optimizatorul _lbfgsb, cu
# derivatele exacte (ForwardDiff): nodurile cvadraturii depind de parametri numai prin cuantilele gamma
# (gamma_inc_inv), prin care ForwardDiff nu trece, așa că pozițiile lor se iau la valorile parametrilor; regula e exactă
# la ~1e-10 pentru orice poziționare apropiată, deci derivata ei e derivata verosimilității.

const MMPP_NODES = 64
const RATIO_TOL = 1e-4                       # log ρ̂ below this: the fit is the gamma model
const MMPP_PARAMS = ["theta", "log_lam_lo", "log_ratio", "log_mean_lo", "log_mean_hi"]

# ---------------------------------------------------------------------------------------------------------------
# Quadrature rules and the standardization of the covariates
# ---------------------------------------------------------------------------------------------------------------
const _QUAD_CACHE = Dict{Tuple{Symbol, Int, Float64}, Tuple{Vector{Float64}, Vector{Float64}}}()
const _QUAD_LOCK = ReentrantLock()

"""Gauss–Legendre nodes and weights on [−1, 1] (Golub–Welsch; numpy's `leggauss`)."""
function gauss_legendre(n::Int)
    lock(_QUAD_LOCK) do
        get!(_QUAD_CACHE, (:leg, n, 0.0)) do
            k = 1:n-1
            _golub_welsch(zeros(n), collect(Float64, k .^ 2 ./ (4 .* k .^ 2 .- 1)), 2.0)
        end
    end
end

"""Nodes and normalized weights (sum 1) of the generalized Gauss–Laguerre rule for the weight u^a e^{−u} (Golub–Welsch)."""
function genlaguerre_nodes(n::Int, a::Float64)
    lock(_QUAD_LOCK) do
        get!(_QUAD_CACHE, (:lag, n, a)) do
            length(_QUAD_CACHE) > 20000 && empty!(_QUAD_CACHE)
            k = 0:n-1
            u, w = _golub_welsch(collect(Float64, 2 .* k .+ 1 .+ a), collect(Float64, k[2:end] .* (k[2:end] .+ a)), 1.0)
            (u, w ./ sum(w))
        end
    end
end

# Z = (X − m)/s on the non-binary columns (subject statistics, population standard deviation); 0/1 columns unchanged.
struct _Standardizer
    m::Vector{Float64}
    s::Vector{Float64}
    identity::Bool
end

function _Standardizer(X::AbstractMatrix)
    p = size(X, 2); n = size(X, 1)
    binary = [all(v -> v == 0.0 || v == 1.0, view(X, :, j)) for j in 1:p]
    mu = n > 0 ? vec(sum(X; dims = 1)) ./ n : zeros(p)
    sd = n > 0 ? [sqrt(sum((X[:, j] .- mu[j]) .^ 2) / n) for j in 1:p] : ones(p)
    m = [binary[j] ? 0.0 : mu[j] for j in 1:p]; s = [binary[j] || sd[j] <= 0 ? 1.0 : sd[j] for j in 1:p]
    _Standardizer(m, s, all(m .== 0.0) && all(s .== 1.0))
end

_std_z(st::_Standardizer, X) = st.identity ? Matrix{Float64}(X) : (X .- st.m') ./ st.s'

function _sandwich_finite(T, c)
    c === nothing && return nothing
    bad = [all(!isfinite, view(c, i, :)) for i in 1:size(c, 1)]
    any(bad) || return T * c * T'
    g = .!bad; out = fill(NaN, size(c)); Tg = T[g, g]
    out[g, g] = Tg * c[g, g] * Tg'
    out
end

# Estimates and covariances on the original scale: β_j = β_z,j / s_j, a = a_z − Σ_j m_j β_z,j / s_j (1-based positions).
function _back_linear(st::_Standardizer, est_z, covs; intercepts, coef_start)
    st.identity && return copy(est_z), [c === nothing ? nothing : copy(c) for c in covs]
    k = length(est_z); p = length(st.m); T = Matrix{Float64}(I, k, k)
    for j in 1:p
        T[coef_start+j-1, coef_start+j-1] = 1 / st.s[j]
    end
    for ia in intercepts
        T[ia, coef_start:coef_start+p-1] .= -st.m ./ st.s
    end
    return T * est_z, [_sandwich_finite(T, c) for c in covs]
end

# ---------------------------------------------------------------------------------------------------------------
# The forward algorithm on exact times
# ---------------------------------------------------------------------------------------------------------------
struct _MMPPLayout
    gap::Matrix{Float64}
    len::Matrix{Float64}
    ev::BitMatrix
    nrow::Vector{Int}
end

# Per subject (sorted identifiers) its rows in data order: the gap before each row, its length and its event flag.
function _mmpp_layout(d::RecurrentData)
    ids = sort(unique(d.id)); pos = Dict(v => i for (i, v) in enumerate(ids)); n = length(ids)
    nrow = zeros(Int, n); last_stop = zeros(n)
    for v in d.id
        nrow[pos[v]] += 1
    end
    R = max(maximum(nrow; init = 1), 1)
    gap = zeros(n, R); len = zeros(n, R); ev = falses(n, R); cnt = zeros(Int, n)
    for r in eachindex(d.id)
        i = pos[d.id[r]]; cnt[i] += 1; c = cnt[i]
        gap[i, c] = c > 1 ? max(d.start[r] - last_stop[i], 0.0) : 0.0
        len[i, c] = d.stop[r] - d.start[r]; ev[i, c] = d.event[r]; last_stop[i] = d.stop[r]
    end
    _MMPPLayout(gap, len, ev, nrow)
end

# log R_i(z) for subject i at a = z cᵢ (λ_hi − λ_lo): the scaled forward recursion with the closed-form exponentials of
# M = [[−q_lh, q_lh], [q_hl, −q_hl − a]] and of the generator Q (gaps). Generic in the number type (ForwardDiff).
function _mmpp_logR(lay::_MMPPLayout, i::Int, a, rho, q_lh, q_hl)
    qs = q_lh + q_hl; qq = q_lh * q_hl
    p_lo = q_hl / qs; p_hi = q_lh / qs
    half = -(qs + a) / 2; dif = (q_hl - q_lh + a) / 2
    delta = sqrt(dif^2 + qq)
    dp = dif >= 0 ? delta + dif : qq / (delta - dif)             # δ + diff and δ − diff without cancellation
    dm = dif >= 0 ? qq / (delta + dif) : delta - dif
    top = half + delta
    v_lo = p_lo + zero(top); v_hi = p_hi + zero(top); acc = zero(top)
    @inbounds for r in 1:lay.nrow[i]
        g = lay.gap[i, r]
        if g > 0                                                  # exp(Q g) = Π + e^{−q g} (I − Π)
            e = exp(-qs * g); tot = v_lo + v_hi
            v_lo, v_hi = tot * p_lo + e * (v_lo - tot * p_lo), tot * p_hi + e * (v_hi - tot * p_hi)
        end
        t = lay.len[i, r]
        e2 = exp(-2 * delta * t)
        A11 = (dp + e2 * dm) / (2 * delta); A22 = (dm + e2 * dp) / (2 * delta)
        B = -expm1(-2 * delta * t) / (2 * delta)
        n_lo = v_lo * A11 + v_hi * B * q_hl
        n_hi = v_lo * B * q_lh + v_hi * A22
        acc += top * t
        lay.ev[i, r] && (n_hi *= rho)
        tot = n_lo + n_hi
        acc += log(tot); v_lo = n_lo / tot; v_hi = n_hi / tot
    end
    return acc
end

_ginv_lower(s, p) = gamma_inc_inv(s, p, 1 - p)                   # scipy's gammaincinv(s, p)
_ginv_upper(s, q) = gamma_inc_inv(s, 1 - q, q)                   # scipy's gammainccinv(s, q)
_ginc(s, x) = gamma_inc(s, x)[1]                                 # the regularized lower incomplete gamma

# Per-subject log-likelihood at par = (θ, log λ_lo, log ρ, log mean_lo, log mean_hi, β) with the covariate rows X. Generic
# in the number type: the node positions of the frailty rule (and the incomplete-gamma factor of the left remainder,
# whose mass is below 1e-13) are taken at the values of the parameters, so ForwardDiff differentiates the rule with its
# nodes held fixed; the rule is accurate to ~1e-10 for any nearby placement, so this is the derivative of the likelihood.
function _mmpp_loglik_vec(par, N, T, X, lay::_MMPPLayout, n_nodes::Int = MMPP_NODES)
    θ = max(par[1], zero(par[1])); log_lam = par[2]; log_rho = max(par[3], zero(par[3]))
    q_lh = exp(-par[4]); q_hl = exp(-par[5]); β = par[6:end]
    eta = log_lam .+ X * β
    ll = loglik_frailty_gamma(θ, log_lam, β, (N = N, T = T, X = X))
    _val(log_rho) <= 0 && return ll
    rho = exp(log_rho); c_lam = exp.(eta); n = length(N)
    out = similar(ll)
    if _val(θ) < THETA_TOL                                        # no frailty: z = 1
        Threads.@threads for i in 1:n
            out[i] = ll[i] + _mmpp_logR(lay, i, c_lam[i] * (rho - 1), rho, q_lh, q_hl)
        end
        return out
    end
    k = 1 / θ; x, w = gauss_legendre(n_nodes); lw = log.(w)
    Threads.@threads for i in 1:n
        s = N[i] + k; r = k + c_lam[i] * T[i]; rB = r + c_lam[i] * (rho - 1) * T[i]
        sv = _val(s); rv = _val(r)
        z_lo = max(_ginv_lower(sv, 1e-13), 1e-8) / _val(rB)
        z_hi = _ginv_upper(sv, 1e-13) / rv
        y_lo = log(z_lo); y_hi = log(z_hi); half = (y_hi - y_lo) / 2; mid = (y_lo + y_hi) / 2
        log_tail = loggamma(s) - s * log(r) + log(max(_ginc(sv, rv * z_lo), 1e-300))
        num = Vector{typeof(log_tail)}(undef, n_nodes + 1); den = similar(num)
        for j in 1:n_nodes
            y = mid + half * x[j]; z = exp(y)
            ker = s * y - r * z + log(half) + lw[j]               # z^{s−1} e^{−rz} dz = e^{sy − r e^y} dy
            num[j] = ker + _mmpp_logR(lay, i, z * c_lam[i] * (rho - 1), rho, q_lh, q_hl); den[j] = ker
        end
        num[end] = log_tail + _mmpp_logR(lay, i, zero(rho), rho, q_lh, q_hl); den[end] = log_tail   # the node z = 0
        out[i] = ll[i] + _logsumexp(num) - _logsumexp(den)        # the same rule above and below: exact at ρ = 1
    end
    return out
end

# ---------------------------------------------------------------------------------------------------------------
# Occupancy: the same model observed through occupied cells
# ---------------------------------------------------------------------------------------------------------------
# log Lᵢ(z) of the occupancy pattern of subject i at frailty z; the rates are z cᵢ λ_lo and z cᵢ λ_hi. The cell
# matrices are T0 = exp((Q − zcΛ)Δ) (no event; closed form) and T1 = exp(QΔ) − T0 (at least one event, merged).
function _mmpp_occ_logL(o::Occupancy, i::Int, zc, lam_lo, lam_hi, q_lh, q_hl)
    D = o.Delta; qs = q_lh + q_hl; qq = q_lh * q_hl
    p_lo = q_hl / qs; p_hi = q_lh / qs
    a_lo = zc * lam_lo; a_hi = zc * lam_hi
    half = -(qs + a_lo + a_hi) / 2; dif = (q_hl - q_lh + a_hi - a_lo) / 2
    delta = sqrt(dif^2 + qq)
    dp = dif >= 0 ? delta + dif : qq / (delta - dif)
    dm = dif >= 0 ? qq / (delta + dif) : delta - dif
    sc = exp((half + delta) * D); e2 = exp(-2 * delta * D)
    t11 = sc * (dp + e2 * dm) / (2 * delta); t22 = sc * (dm + e2 * dp) / (2 * delta)
    B = sc * (-expm1(-2 * delta * D)) / (2 * delta); t12 = B * q_lh; t21 = B * q_hl
    eQ = exp(-qs * D)                                             # exp(QΔ) = Π + e^{−qΔ} (I − Π)
    z0 = zero(t11)
    u11 = max(p_lo + eQ * p_hi - t11, z0); u12 = max(p_hi * (1 - eQ) - t12, z0)
    u21 = max(p_lo * (1 - eQ) - t21, z0); u22 = max(p_hi + eQ * p_lo - t22, z0)
    v_lo = p_lo + z0; v_hi = p_hi + z0; acc = z0
    @inbounds for k in 1:o.Ks[i]
        if o.Y[i, k]
            n_lo = v_lo * u11 + v_hi * u21; n_hi = v_lo * u12 + v_hi * u22
        else
            n_lo = v_lo * t11 + v_hi * t21; n_hi = v_lo * t12 + v_hi * t22
        end
        tot = n_lo + n_hi
        acc += log(tot); v_lo = n_lo / tot; v_hi = n_hi / tot
    end
    return acc
end

# Per-subject occupancy log-likelihood at par = (θ, log λ_lo, log ρ, log mean_lo, log mean_hi, β). The Gauss–Legendre
# rule in log z spans the integrand g(z) L(z); the left remainder [0, z_lo] is added with L(z) ≈ L(z_lo) (z / z_lo)^m.
# Generic in the number type, with the node positions taken at the values of the parameters (as on exact times).
function _mmpp_occ_loglik_vec(par, o::Occupancy, n_nodes::Int = MMPP_NODES)
    θ = max(par[1], zero(par[1])); log_lam = par[2]; rho = exp(max(par[3], zero(par[3])))
    q_lh = exp(-par[4]); q_hl = exp(-par[5]); β = par[6:end]
    c = exp.(log_lam .+ o.X * β)
    _val(θ) < THETA_TOL && return _mmpp_occ_nofrailty(o, c, rho, q_lh, q_hl)
    return _mmpp_occ_frailty(o, c, θ, rho, q_lh, q_hl, n_nodes)
end

function _mmpp_occ_nofrailty(o, c, rho, q_lh, q_hl)
    n = n_subjects(o); one_ = one(rho)
    out = Vector{typeof(c[1] * rho * q_lh)}(undef, n)
    Threads.@threads for i in 1:n
        out[i] = _mmpp_occ_logL(o, i, c[i], one_, rho, q_lh, q_hl)
    end
    return out
end

# A function barrier: every variable captured by the threaded loop is assigned once (no boxing).
function _mmpp_occ_frailty(o, c, θ, rho, q_lh, q_hl, n_nodes)
    n = n_subjects(o); one_ = one(rho)
    k = 1 / θ; x, w = gauss_legendre(n_nodes); lw = log.(w); D = o.Delta
    out = Vector{typeof(c[1] * rho * q_lh * k)}(undef, n)
    Threads.@threads for i in 1:n
        m = Float64(o.m[i]); K = Float64(o.Ks[i]); s = m + k
        r_slow = k + c[i] * max(K - m, 0.0) * D; r_fast = k + c[i] * rho * K * D
        sv = _val(s); kv = _val(k)
        fl = m == 0 ? 1e-8 : 1e-6
        z_lo = max(_ginv_lower(sv, 1e-13), fl) / _val(r_fast)
        z_hi = _ginv_upper(sv, 1e-13) / _val(r_slow)
        # only a degenerate span is widened: for small θ the integrand is narrow (width ≈ 1/√s in log z), and widening
        # a natural span shorter than log 2 left too few nodes on it (Δ log L up to +48 at θ = 1.5e-6; session 33)
        z_hi = z_hi > z_lo ? z_hi : 2 * z_lo
        yl = log(z_lo); yh = log(z_hi); half = (yh - yl) / 2; mid = (yl + yh) / 2
        v = Vector{eltype(out)}(undef, n_nodes)
        for j in 1:n_nodes
            y = mid + half * x[j]; z = exp(y)
            logw = log(half) + lw[j] + y                          # dz = z dy
            log_g = (k - 1) * y - k * z + k * log(k) - loggamma(k)
            v[j] = log_g + _mmpp_occ_logL(o, i, z * c[i], one_, rho, q_lh, q_hl) + logw
        end
        tail = _mmpp_occ_logL(o, i, z_lo * c[i], one_, rho, q_lh, q_hl) - m * log(z_lo) + loggamma(m + k) - loggamma(k) -
               m * log(k) + log(_ginc(m + kv, kv * z_lo))
        a = _logsumexp(v); mx = max(a, tail)
        out[i] = isfinite(_val(mx)) ? mx + log1p(exp(-abs(a - tail))) : mx
    end
    return out
end

# ---------------------------------------------------------------------------------------------------------------
# The public log-likelihoods and the count distribution
# ---------------------------------------------------------------------------------------------------------------
function _mmpp_par(theta, lam_lo, lam_hi, mean_lo, mean_hi, beta)
    lam_hi < lam_lo && throw(ArgumentError("lam_hi must be at least lam_lo (the active state is the faster one)"))
    vcat(theta, log(lam_lo), log(lam_hi / lam_lo), log(mean_lo), log(mean_hi), beta)
end

"""
    loglik_mmpp(d::RecurrentData, theta, lam_lo, lam_hi, mean_lo, mean_hi, beta; n_nodes = 64) -> Vector

Per-subject log-likelihood (sorted identifiers) of the two-state Markov-modulated Poisson process with gamma frailty
([`fit_mmpp`](@ref)): rates `lam_lo ≤ lam_hi` in the quiet and the active state at x = 0, mean sojourns `mean_lo` and
`mean_hi`, frailty variance `theta`, coefficients `beta`. Computed exactly by the forward algorithm (closed-form 2 × 2
exponentials, renormalized after every row; delayed entry and gaps in the risk set allowed), the frailty integrated by
a Gauss–Legendre rule in log z. With equal rates the switching is invisible and the model is the gamma frailty model.

# Examples
```jldoctest
julia> using Comes

julia> d = example_cohort(); g = fit_frailty_gamma(d);

julia> ll = loglik_mmpp(d, g.theta, exp(g.log_lam), exp(g.log_lam), 1.0, 1.0, g.coef);

julia> maximum(abs.(ll .- g.ll_subject)) < 1e-10
true
```
"""
function loglik_mmpp(d::RecurrentData, theta, lam_lo, lam_hi, mean_lo, mean_hi, beta; n_nodes::Int = MMPP_NODES)
    s = subject_design(d)
    _mmpp_loglik_vec(_mmpp_par(theta, lam_lo, lam_hi, mean_lo, mean_hi, beta), s.N, s.T, s.X, _mmpp_layout(d), n_nodes)
end

"""
    loglik_rounded_mmpp(o::Occupancy, theta, lam_lo, lam_hi, mean_lo, mean_hi, beta; n_nodes = 64) -> Vector

The same model observed through occupied cells: the exact probability of each subject's pattern by a forward filter
over the two states, with the cell matrices exp((Q − zcΛ)Δ) (empty) and exp(QΔ) − exp((Q − zcΛ)Δ) (occupied). With
equal rates it is the Poisson–gamma occupancy likelihood of [`loglik_rounded_gamma`](@ref).
"""
function loglik_rounded_mmpp(o::Occupancy, theta, lam_lo, lam_hi, mean_lo, mean_hi, beta; n_nodes::Int = MMPP_NODES)
    _mmpp_occ_loglik_vec(_mmpp_par(theta, lam_lo, lam_hi, mean_lo, mean_hi, beta), o, n_nodes)
end

"""
    mmpp_count_pmf(t, kmax, lam_lo, lam_hi, mean_lo, mean_hi; theta = 0.0, mult = 1.0, n_nodes = 64) -> Vector

P(N(t) = k), k = 0, …, kmax, for the stationary two-state MMPP with gamma frailty, from the Kolmogorov equations of the
pair (count, state) as one block matrix exponential, averaged over the frailty with a generalized Gauss–Laguerre rule.
It shares no code with the forward algorithm of the likelihood, which makes it a check of that algorithm.

# Examples
```jldoctest
julia> using Comes

julia> round.(mmpp_count_pmf(10.0, 3, 0.1, 1.0, 8.0, 2.0); digits = 4)
4-element Vector{Float64}:
 0.1565
 0.2157
 0.1836
 0.1362
```
"""
function mmpp_count_pmf(t, kmax::Int, lam_lo, lam_hi, mean_lo, mean_hi; theta = 0.0, mult = 1.0, n_nodes::Int = 64)
    q_lh = 1 / mean_lo; q_hl = 1 / mean_hi
    pi0 = [q_hl, q_lh] ./ (q_lh + q_hl)
    zs, ws = theta < THETA_TOL ? ([1.0], [1.0]) : (u_w = genlaguerre_nodes(n_nodes, 1 / theta - 1); (u_w[1] .* theta, u_w[2]))
    Q = [-q_lh q_lh; q_hl -q_hl]
    m = 2 * (kmax + 1); out = zeros(kmax + 1)
    for (z, w) in zip(zs, ws)
        L = z * mult * [lam_lo 0.0; 0.0 lam_hi]
        G = zeros(m, m)
        for k in 0:kmax
            G[2k+1:2k+2, 2k+1:2k+2] .= Q .- L
            k < kmax && (G[2k+1:2k+2, 2k+3:2k+4] .= L)
        end
        P = vec(vcat(pi0, zeros(m - 2))' * exp(G .* t))
        out .+= w .* vec(sum(reshape(P, 2, kmax + 1); dims = 1))
    end
    out
end

# ---------------------------------------------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------------------------------------------
# The optimizer, covariance and output of fit_mmpp and fit_rounded_mmpp. f_vec(q, J) is the per-subject log-likelihood at
# q = (θ, log λ_lo, log ρ, log mean_lo, log mean_hi, β_z) in the standardized scale; g0 = (theta, log_lam, coef, ll_subject)
# is the gamma fit on the same observation (the start, and the model at ρ = 1) with standard errors se_g, se_rob_g in the
# order of q; tmed is the median follow-up (the scale of the sojourn bounds).
function _fit_switching_core(f_vec, n, names, st, g0, se_g, se_rob_g, tmed, theta_max, n_nodes, robust, n_starts)
    p = length(names)
    bz0 = g0.coef .* st.s; ll0 = g0.log_lam + sum(st.m .* g0.coef)
    th_g = g0.theta; ll_gamma = sum(g0.ll_subject)
    nll(q) = (v = -sum(f_vec(q, n_nodes)); isfinite(_val(v)) ? v : oftype(v, 1e300))
    grad(x, f0) = ForwardDiff.gradient(nll, x)                    # exact, with the quadrature nodes held fixed
    lower = vcat(0.0, ll0 - 8.0, 0.0, log(1e-3 * tmed), log(1e-3 * tmed), fill(-6.0, p))
    upper = vcat(theta_max, ll0 + 8.0, log(1e3), log(1e2 * tmed), log(1e2 * tmed), fill(6.0, p))
    cands = Tuple{Float64, Vector{Float64}}[]
    for rho in (4.0, 15.0), m_hi in (0.05 * tmed, 0.25 * tmed), th in (0.5 * th_g, th_g)
        m_lo = 4 * m_hi; pi_hi = m_hi / (m_lo + m_hi)
        lo = ll0 - log((1 - pi_hi) + pi_hi * rho)
        q = vcat(min(th, theta_max), lo, log(rho), log(m_lo), log(m_hi), bz0)
        push!(cands, (nll(q), q))
    end
    sort!(cands; by = first)
    best = nothing
    for (_, q0) in cands[1:max(1, n_starts)]
        res = _lbfgsb(nll, grad, q0, lower, upper; ftol = 1e-12, pgtol = 1e-6, iterations = 2000)
        (best === nothing || res.minimum < best.minimum) && (best = res)
    end
    est_z = copy(best.minimizer); ll_full = -best.minimum
    reduces = est_z[3] < RATIO_TOL || ll_full <= ll_gamma + 1e-9
    if reduces                                                    # the gamma model (ρ = 1)
        est_z = vcat(th_g, ll0, 0.0, NaN, NaN, bz0); ll_full = ll_gamma; ll_vec = copy(g0.ll_subject)
    else
        ll_vec = f_vec(est_z, n_nodes)
    end
    kk = 5 + p; nm = vcat(MMPP_PARAMS, names)
    cov_h = nothing; V = nothing; at_bound = String[]
    if !reduces
        free = (est_z .- lower .> 1e-6) .& (upper .- est_z .> 1e-6)  # parameters on a bound are held fixed
        free[1] = est_z[1] > THETA_TOL
        at_bound = nm[.!free]
        idx = findall(free); x0 = est_z[idx]
        full_par(x) = (q = Vector{eltype(x)}(est_z); q[idx] = x; q)
        try                                                       # exact Hessian and scores (ForwardDiff)
            ch = inv(ForwardDiff.hessian(x -> -sum(f_vec(full_par(x), n_nodes)), x0))
            if all(isfinite, ch) && all(diag(ch) .> 0)
                cov_h = fill(NaN, kk, kk); cov_h[idx, idx] = ch
                if robust
                    G = ForwardDiff.jacobian(x -> f_vec(full_par(x), n_nodes), x0)
                    V = fill(NaN, kk, kk); V[idx, idx] = ch * (G' * G) * ch
                end
            end
        catch e
            e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException || rethrow()
        end
    end
    est, (cv, Vr) = _back_linear(st, est_z, [cov_h, V]; intercepts = [2], coef_start = 6)
    if reduces                                                    # the gamma fit's own standard errors
        se = Float64.(se_g); se_rob = Float64.(se_rob_g)
        est = vcat(th_g, g0.log_lam, 0.0, NaN, NaN, g0.coef)
    else
        se = cv === nothing ? fill(NaN, kk) : [x >= 0 ? sqrt(x) : NaN for x in diag(cv)]
        se_rob = Vr === nothing ? fill(NaN, kk) : [x >= 0 ? sqrt(x) : NaN for x in diag(Vr)]
    end
    quad = !reduces && est_z[1] > THETA_TOL ? sum(f_vec(est_z, 2 * n_nodes)) - ll_full : NaN
    lam_lo = exp(est[2]); ratio = exp(est[3]); m_lo = exp(est[4]); m_hi = exp(est[5])
    pi_hi = reduces ? NaN : m_hi / (m_lo + m_hi)
    coef = est[6:end]
    return (theta = est[1], lam_lo = lam_lo, lam_hi = lam_lo * ratio, ratio = ratio, mean_lo = m_lo, mean_hi = m_hi,
            pi_hi = pi_hi, lam_bar = reduces ? lam_lo : lam_lo * ((1 - pi_hi) + pi_hi * ratio), coef = coef,
            se_coef = se[6:end], se_coef_robust = se_rob[6:end], params = est, se_params = se, se_params_robust = se_rob,
            cov = cv, cov_robust = Vr, param_names = nm, loglik = ll_full, ll_subject = ll_vec, loglik_gamma = ll_gamma,
            lrt_gamma = max(0.0, 2 * (ll_full - ll_gamma)), reduces_to_gamma = reduces, quad_check = quad,
            at_bound = at_bound, df = reduces ? 2 + p : 5 + p - length(at_bound), converged = best.converged)
end

_sqrt_diag(C, j) = C !== nothing && isfinite(C[j, j]) && C[j, j] > 0 ? sqrt(C[j, j]) : NaN

"""
    fit_mmpp(d::RecurrentData; start = nothing, theta_max = 50.0, n_nodes = 64, robust = true, n_starts = 3)

The switching-risk competitor: each subject alternates between a quiet and an active state (a Markov chain in calendar
time with exponential sojourns of means `mean_lo` and `mean_hi`, started from its stationary law); given the state and a
gamma frailty Zᵢ (mean 1, variance θ), events are Poisson with intensity Zᵢ λ_s e^{xᵢ'β}, λ_lo ≤ λ_hi. The model makes
bursts of events without memory (its gaps are not a renewal process). The likelihood ([`loglik_mmpp`](@ref)) is exact and
comparable with the memory, gamma and trend likelihoods ([`vuong`](@ref)); λ_lo = λ_hi is the gamma frailty model, where
the switching rates are not identified, so `lrt_gamma` has no χ² reference. The optimizer starts from the best
`n_starts` of a grid of 8 points around the gamma fit `start` ([`fit_frailty_gamma`](@ref), computed when omitted).

# Returns
`theta`, `lam_lo`, `lam_hi`, `ratio`, `mean_lo`, `mean_hi`, `pi_hi` (stationary share of time in the active state),
`lam_bar`, `coef`, `se_coef`, `se_coef_robust`; `params` (θ, log λ_lo, log ρ, log mean_lo, log mean_hi, β) with
`se_params`, `se_params_robust`, `cov`, `cov_robust`, `param_names`; `loglik`, `ll_subject`, `loglik_gamma`, `lrt_gamma`,
`reduces_to_gamma`, `at_bound` (parameters held fixed on a bound of the search), `quad_check` (Δ log L with twice the
nodes), `df`, `converged`, `n_subjects`, `n_events`, `subject_ids`, `gamma`.

# Examples
```julia
julia> s = fit_mmpp(example_cohort());

julia> round(s.lrt_gamma; digits = 2), round(s.ratio; digits = 1), round(s.theta; digits = 3)
(199.07, 35.3, 0.0)
```
"""
function fit_mmpp(d::RecurrentData; start = nothing, theta_max::Float64 = 50.0, n_nodes::Int = MMPP_NODES,
                  robust::Bool = true, n_starts::Int = 3)
    s = subject_design(d); st = _Standardizer(s.X); Xz = _std_z(st, s.X); lay = _mmpp_layout(d)
    g = start === nothing ? fit_frailty_gamma(d) : start
    p = size(s.X, 2); names = length(d.names) == p ? collect(String, d.names) : ["x$j" for j in 1:p]
    se_lr = g.interior ? _sqrt_diag(g.cov_robust, 2) : _sqrt_diag(g.cov_robust, 1)
    se_g = vcat(g.se_theta, g.se_log_lam, NaN, NaN, NaN, g.se_coef)
    se_rob_g = vcat(g.se_theta_robust, se_lr, NaN, NaN, NaN, g.se_coef_robust)
    tmed = any(s.T .> 0) ? _median(s.T[s.T .> 0]) : 1.0
    out = _fit_switching_core((q, J) -> _mmpp_loglik_vec(q, s.N, s.T, Xz, lay, J), s.n, names, st,
                              (theta = g.theta, log_lam = g.log_lam, coef = g.coef, ll_subject = g.ll_subject),
                              se_g, se_rob_g, tmed, theta_max, n_nodes, robust, n_starts)
    return merge(out, (n_subjects = s.n, n_events = Int(sum(s.N)), subject_ids = s.ids, names = names, gamma = g))
end

"""
    fit_rounded_mmpp(o::Occupancy; start = nothing, theta_max = 30.0, n_nodes = 64, robust = true, n_starts = 3)

The switching-risk competitor on occupancy data: [`loglik_rounded_mmpp`](@ref) maximized from the gamma occupancy fit
`start` ([`fit_rounded_gamma`](@ref), computed when omitted); the result is comparable ([`vuong`](@ref)) with
[`fit_rounded_ml`](@ref), [`fit_rounded_gamma`](@ref), [`fit_rounded_nhpp`](@ref) and the combined model on the same
occupancy data. Returns the fields of [`fit_mmpp`](@ref) (`n_events` is the number of occupied cells) and `Delta`.

# Examples
```julia
julia> o = occupancy_from_cohort(read_cohort_csv("bladder.csv"); Delta = 3.0);   # the bladder data of the paper

julia> s = fit_rounded_mmpp(o); vuong(fit_combined(o).ll_subject, s.ll_subject).V   # combined against switching
-0.0628
```
"""
function fit_rounded_mmpp(o::Occupancy; start = nothing, theta_max::Float64 = 30.0, n_nodes::Int = MMPP_NODES,
                          robust::Bool = true, n_starts::Int = 3)
    st = _Standardizer(o.X); oz = st.identity ? o : with_X(o, _std_z(st, o.X))
    g = start === nothing ? fit_rounded_gamma(o) : start
    se_g = vcat(g.se_theta, _sqrt_diag(g.cov, 2), NaN, NaN, NaN, g.se_coef)
    se_rob_g = vcat(_sqrt_diag(g.cov_robust, 1), _sqrt_diag(g.cov_robust, 2), NaN, NaN, NaN, g.se_coef_robust)
    tmed = _median(o.Ks .* o.Delta)
    p = size(o.X, 2); names = length(o.names) == p ? collect(String, o.names) : ["x$j" for j in 1:p]
    out = _fit_switching_core((q, J) -> _mmpp_occ_loglik_vec(q, oz, J), n_subjects(o), names, st,
                              (theta = g.theta, log_lam = g.log_lam, coef = g.coef, ll_subject = g.ll_subject),
                              se_g, se_rob_g, tmed, theta_max, n_nodes, robust, n_starts)
    return merge(out, (n_subjects = n_subjects(o), n_events = sum(o.m), subject_ids = o.ids, Delta = o.Delta, names = names,
                       gamma = g))
end

function _median(v)
    s = sort(collect(Float64, v)); n = length(s)
    isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2
end
