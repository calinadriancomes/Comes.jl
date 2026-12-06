# combined_occ.jl — the combined memory + gamma frailty model on occupancy data (session 32)
# RO: modelul combinat pe ocupare (port din combined.py): nodurile trapezului în log z stau pe o grilă comună în
# u = log(μᵢ z), ca matricea de tranziție a unui nod să fie construită o singură dată pentru toți subiecții care îl
# folosesc; subiecții fără celulă ocupată au forma închisă. Matricele lipsă se construiesc în paralel.

const _TRANS_CACHE = Dict{Float64, Tuple{Vector{Float64}, Vector{Float64}, Matrix{Float64}}}()      # the transition matrices of the current α, keyed by μ̃
const _TRANS_ALPHA = Ref(NaN)

function _transitions!(α::Float64, mus::Vector{Float64})
    if !(_TRANS_ALPHA[] == α)
        empty!(_TRANS_CACHE); _TRANS_ALPHA[] = α
    end
    miss = unique(filter(m -> !haskey(_TRANS_CACHE, m), mus))
    built = Vector{Tuple{Vector{Float64}, Vector{Float64}, Matrix{Float64}}}(undef, length(miss))
    Threads.@threads for j in eachindex(miss)
        built[j] = ml_transition(α, miss[j])
    end
    for j in eachindex(miss)
        _TRANS_CACHE[miss[j]] = built[j]
    end
    return [_TRANS_CACHE[m] for m in mus]
end

_clear_transitions!() = (empty!(_TRANS_CACHE); _TRANS_ALPHA[] = NaN; nothing)

# log Lᵢ as a function of (α, θ, ηᵢ) on occupancy (combined.py, _occ_core).
function _occ_core(α::Float64, θ::Float64, lin::Vector{Float64}, o::Occupancy; safety = 1.0)
    θ < THETA_TOL && return loglik_rounded_ml([α, 0.0, 1.0], with_X(o, reshape(lin, :, 1)); per_subject = true)
    α >= 1 - 1e-12 && return loglik_rounded_gamma([θ, 0.0, 1.0], with_X(o, reshape(lin, :, 1)); per_subject = true)
    n = n_subjects(o); k = 1 / θ; G1a = gamma(1 + α); D = o.Delta
    m = Float64.(o.m); Kv = Float64.(o.Ks)
    a = m .+ k
    expo = exp.(lin) .* (Kv .* D) .^ α ./ G1a
    ystar = log.((k .+ m) ./ (k .+ expo))
    sd = 1 ./ sqrt.(a); weak = min(1.0, 50 / k); slack = 2 * weak
    wl = (min.(max.(TAIL_COMB ./ a, 10 .* sd), 1500.0) .+ slack) .* safety
    wr = min.(14.0, max.(4 * weak, 10 .* sd .+ slack)) .* safety
    h0 = min(H0_COMB, 0.4 * α) / safety
    h = h0 .* min.(1.0, sqrt.(SHARP_COMB ./ a))
    jx = ceil.(Int, log2.(h0 ./ h) .- 1e-9); J = maximum(jx)
    h_min = h0 / 2.0^J; mult = 2 .^ (J .- jx); hi = mult .* h_min
    n0 = ceil.(Int, (lin .+ ystar .- wl) ./ hi)
    nn = floor.(Int, (wl .+ wr) ./ hi) .+ 1
    subj = Int[]; node = Int[]
    for i in 1:n, t in 0:nn[i]-1
        push!(subj, i); push!(node, (n0[i] + t) * mult[i])
    end
    u = node .* h_min; y = u .- lin[subj]
    logw = log.(hi[subj]) .+ [_log_gamma_y(y[j], θ) for j in eachindex(y)]
    ell = zeros(length(subj))
    zero_ = [o.m[subj[j]] == 0 for j in eachindex(subj)]
    g = _occ_grid(α); Da = D^α
    for j in findall(zero_)                         # no occupied cell: log Σ_r w_r e^{−K r̃}, the filter's last term
        sc = (exp(u[j]) * Da)^(1 / α)
        ell[j] = _logsumexp(g.logw .- Kv[subj[j]] .* (g.r .* sc))
    end
    occ = findall(.!zero_)
    if !isempty(occ)
        un = unique(node[occ]); pos = Dict(v => i for (i, v) in enumerate(un))
        trs = _transitions!(α, exp.(un .* h_min) .* Da)
        Threads.@threads for jj in eachindex(occ)
            j = occ[jj]; rt, logw_, M = trs[pos[node[j]]]; i = subj[j]
            ell[j] = _filter(rt, logw_, M, o.cells[i], o.Ks[i])
        end
    end
    v = ell .+ logw
    out = fill(-Inf, n); first_ = cumsum(vcat(1, nn[1:end-1]))      # the nodes of subject i are consecutive
    for i in 1:n
        out[i] = _logsumexp(view(v, first_[i]:first_[i]+nn[i]-1))
    end
    return out
end

"""
    loglik_combined_occ(q, o::Occupancy; safety = 1.0) -> Vector

Per-subject log-likelihood of the combined model on occupancy at `q = (α, θ, log λ, β)`; θ = 0 is exactly the memory model
on occupancy ([`loglik_rounded_ml`](@ref)) and α = 1 exactly the gamma model ([`loglik_rounded_gamma`](@ref)).
"""
function loglik_combined_occ(q::AbstractVector, o::Occupancy; safety = 1.0)
    α = Float64(q[1]); θ = Float64(q[2]); ll = Float64(q[3]); β = Float64.(q[4:end])
    out = θ < THETA_TOL ? loglik_rounded_ml(vcat(α, ll, β), o; per_subject = true) :
          α >= 1 - 1e-12 ? loglik_rounded_gamma(vcat(θ, ll, β), o; per_subject = true) :
          _occ_core(α, θ, _occ_lin(ll, β, o), o; safety = safety)
    return [isfinite(v) ? v : -745.0 for v in out]
end

# Central differences per subject in (α, θ, η): scores G (n × 3) and Hessians H (n × 3 × 3) (combined.py, _subject_derivs).
function _subject_derivs(fl, a, t, lin, eps)
    keys = Set{NTuple{3, Int}}([(0, 0, 0)])
    for i in 1:3
        e = zeros(Int, 3); e[i] = 1
        for s in (1, -1, 2, -2)
            push!(keys, Tuple(s .* e))
        end
        for j in i+1:3, si in (1, -1), sj in (1, -1)
            kk = zeros(Int, 3); kk[i] = si; kk[j] = sj; push!(keys, Tuple(kk))
        end
    end
    F = Dict{NTuple{3, Int}, Vector{Float64}}()
    for kk in sort(collect(keys); by = k -> (k[1] != 0, k[1], k[2], k[3]))
        F[kk] = fl(a + kk[1] * eps[1], t + kk[2] * eps[2], lin .+ kk[3] * eps[3])
    end
    n = length(lin); G = zeros(n, 3); H = zeros(n, 3, 3)
    E(i, s) = (v = zeros(Int, 3); v[i] = s; Tuple(v))
    for i in 1:3
        G[:, i] = (F[E(i, 1)] .- F[E(i, -1)]) ./ (2 * eps[i])
        H[:, i, i] = (F[E(i, 2)] .- 2 .* F[(0, 0, 0)] .+ F[E(i, -2)]) ./ (4 * eps[i]^2)
        for j in i+1:3
            K2(si, sj) = (v = zeros(Int, 3); v[i] = si; v[j] = sj; Tuple(v))
            H[:, i, j] = H[:, j, i] = (F[K2(1, 1)] .- F[K2(1, -1)] .- F[K2(-1, 1)] .+ F[K2(-1, -1)]) ./ (4 * eps[i] * eps[j])
        end
    end
    return G, H
end

function _assemble(G, H, Dm)
    k1 = size(Dm, 2); kk = 2 + k1; Hq = zeros(kk, kk)
    Hq[1, 1] = sum(H[:, 1, 1]); Hq[1, 2] = Hq[2, 1] = sum(H[:, 1, 2]); Hq[2, 2] = sum(H[:, 2, 2])
    Hq[1, 3:kk] = Hq[3:kk, 1] = Dm' * H[:, 1, 3]
    Hq[2, 3:kk] = Hq[3:kk, 2] = Dm' * H[:, 2, 3]
    Hq[3:kk, 3:kk] = (Dm .* H[:, 3, 3])' * Dm
    return Hq, hcat(G[:, 1], G[:, 2], G[:, 3] .* Dm)
end

"""
    fit_combined(o::Occupancy; alpha_bounds = (0.3, 1.0), theta_max = 50.0, check = true, n_starts = 2, start = nothing)

The combined memory + gamma frailty model on occupancy data, with the three tests of the exact-time version. The
separate occupancy fits ([`fit_rounded_ml`](@ref), [`fit_rounded_gamma`](@ref)) give the starts and the restricted
models; the optimizer uses the forward-difference gradient through the subject coordinates and the covariance their
central differences, as the Python and R packages. On the bladder data at Δ = 3 it gives α̂ = 0.807, θ̂ = 0.845 and a
likelihood ratio of 11.54 for α = 1 given θ.
"""
function fit_combined(o::Occupancy; alpha_bounds = (0.3, 1.0), theta_max::Float64 = 50.0, check::Bool = true,
                      n_starts::Int = 2, start = nothing)
    try
        return _fit_combined_occ(o, alpha_bounds, theta_max, check, n_starts, start)
    finally
        _clear_transitions!()
    end
end

function _fit_combined_occ(o, alpha_bounds, theta_max, check, n_starts, start)
    p = size(o.X, 2); kk = 3 + p; Dm = hcat(ones(n_subjects(o)), o.X)
    fm = start !== nothing && haskey(start, :memory) ? start.memory : fit_rounded_ml(o)
    fg = start !== nothing && haskey(start, :gamma) ? start.gamma : fit_rounded_gamma(o)
    p0 = fit_poisson_occ(o)
    ll_m = fm.loglik; ll_g = fg.loglik; ll_p = p0.loglik; al_m = fm.alpha; th_g = fg.theta
    fl(a, t, lin; sf = 1.0) = (v = (t < THETA_TOL ? loglik_rounded_ml([a, 0.0, 1.0], with_X(o, reshape(lin, :, 1)); per_subject = true) :
                                     a >= 1 - 1e-12 ? loglik_rounded_gamma([t, 0.0, 1.0], with_X(o, reshape(lin, :, 1)); per_subject = true) :
                                     _occ_core(a, t, lin, o; safety = sf)); [isfinite(x) ? x : -745.0 for x in v])
    v0c = Ref{Any}(nothing)                         # the per-subject values at the last point of fv
    fv(q) = (v = fl(q[1], q[2], Dm * q[3:end]); v0c[] = (copy(q), v); -sum(v))
    function gr(q, f0)
        a, t = q[1], q[2]; lin = Dm * q[3:end]
        v0 = v0c[] !== nothing && v0c[][1] == q ? v0c[][2] : fl(a, t, lin)
        et = t + 1e-6 <= theta_max ? 1e-6 : -1e-6; vt = fl(a, t + et, lin)
        vl = fl(a, t, lin .+ 1e-6)
        ea = a + 1e-6 <= alpha_bounds[2] ? 1e-6 : -1e-6; va = fl(a + ea, t, lin)
        return -vcat(sum((va .- v0) ./ ea), sum((vt .- v0) ./ et), Dm' * ((vl .- v0) ./ 1e-6))
    end
    a0 = (fm.log_lam + fg.log_lam) / 2; b0 = (fm.coef .+ fg.coef) ./ 2
    al0 = al_m < 1 - 1e-3 ? al_m : 0.9; th0 = th_g > 0.02 ? th_g : 0.1
    starts = [vcat(al0, th0, a0, b0), vcat(0.5 * (1 + al0), 0.5 * th0 + 0.05, a0, b0)][1:max(1, n_starts)]
    lower = vcat(alpha_bounds[1], 0.0, a0 - 6.0, b0 .- 4.0); upper = vcat(alpha_bounds[2] - BOUNDARY_TOL / 10, theta_max, a0 + 6.0, b0 .+ 4.0)
    best = nothing
    for s0 in starts
        res = _lbfgsb(fv, gr, s0, lower, upper; ftol = 1e-11, pgtol = 1e-6, iterations = 300)
        (best === nothing || res.minimum < best.minimum) && (best = res)
    end
    ll_full = -best.minimum; q_full = best.minimizer
    cands = [("full", ll_full, q_full), ("memory", ll_m, vcat(al_m, 0.0, fm.log_lam, fm.coef)),
             ("gamma", ll_g, vcat(1.0, th_g, fg.log_lam, fg.coef)), ("poisson", ll_p, vcat(1.0, 0.0, p0.log_lam, p0.coef))]
    which, ll_hat, q_hat = cands[argmax([c[2] for c in cands])]
    if which != "full" && ll_hat - ll_full < 1e-7
        which, ll_hat, q_hat = "full", ll_full, q_full
    end
    int_a = q_hat[1] < alpha_bounds[2] - BOUNDARY_TOL; int_t = q_hat[2] > THETA_INT
    which == "full" && !(int_a && int_t) && (which = int_a ? "memory" : (int_t ? "gamma" : "poisson"))
    lrt_a = max(0.0, 2 * (ll_hat - ll_g)); lrt_t = max(0.0, 2 * (ll_hat - ll_m)); lrt_j = max(0.0, 2 * (ll_hat - ll_p))
    C = fill(NaN, kk, kk); V = fill(NaN, kk, kk); ρ = NaN
    if which == "full"
        eps = (min(1e-3, max((1 - q_hat[1]) / 2.5, 1e-4)), min(1e-3, q_hat[2] / 2.5), 1e-3)
        G, H = _subject_derivs((a, t, lin) -> fl(a, t, lin), q_hat[1], q_hat[2], Dm * q_hat[3:end], eps)
        Hq, Gq = _assemble(G, H, Dm)
        try
            C .= inv(-Hq); V .= C * (Gq' * Gq) * C
            C[1, 1] > 0 && C[2, 2] > 0 && (ρ = -C[1, 2] / sqrt(C[1, 1] * C[2, 2]))
        catch
        end
    else
        qn = copy(q_hat); qn[1] = min(qn[1], 1 - 3e-3); qn[2] = max(qn[2], 3e-3)
        try
            G, H = _subject_derivs((a, t, lin) -> fl(a, t, lin), qn[1], qn[2], Dm * qn[3:end], (1e-3, 1e-3, 1e-3))
            Cn = inv(-_assemble(G, H, Dm)[1])
            Cn[1, 1] > 0 && Cn[2, 2] > 0 && (ρ = -Cn[1, 2] / sqrt(Cn[1, 1] * Cn[2, 2]))
        catch
        end
        rows = which == "memory" ? vcat(1, 3:kk) : collect(2:kk)
        src = which == "memory" ? fm : fg
        C[rows, rows] .= src.cov; V[rows, rows] .= src.cov_robust
    end
    wts = chibar2_weights(ρ)
    se = _se_vec(C); sr = _se_vec(V)
    ll_subj = fl(q_hat[1], q_hat[2], Dm * q_hat[3:end])
    qc = check && which == "full" ? sum(fl(q_hat[1], q_hat[2], Dm * q_hat[3:end]; sf = 2.0)) - sum(ll_subj) : NaN
    bp(x) = x > 0 ? 0.5 * _chi2_1_sf(x) : 1.0
    return (alpha = q_hat[1], theta = q_hat[2], log_lam = q_hat[3], coef = q_hat[4:end], se_alpha = se[1], se_theta = se[2],
            se_coef = se[4:end], se_coef_robust = sr[4:end], cov = C, cov_robust = V, loglik = ll_hat, ll_subject = ll_subj,
            loglik_memory = ll_m, loglik_gamma = ll_g, loglik_pois = ll_p, loglik_free = ll_full, lrt_alpha = lrt_a,
            p_alpha_eq_1 = bp(lrt_a), lrt_theta = lrt_t, p_theta_eq_0 = bp(lrt_t), lrt_joint = lrt_j,
            p_joint = lrt_j > 0 ? wts[2] * _chi2_1_sf(lrt_j) + wts[3] * _chi2_2_sf(lrt_j) : 1.0, rho = ρ, weights = wts,
            which = which, interior_alpha = int_a, interior_theta = int_t, interior = int_a && int_t, quad_check = qc,
            converged = best.converged, memory_fit = fm, gamma_fit = fg, subject_ids = o.ids)
end
