# filter.jl — the forward-filter likelihood of the flexible operational baseline (port of `comes.memcox` in the Python package)
# RO: filtrul înainte („Cox cu ceas cu memorie"): λ₀ constantă pe K bucăți în timp operațional, grila uniformă
# s_n = n·h, masele exacte ale nucleului stabil pe celule, convoluțiile prin FFT. Generic în (log λ, β): ForwardDiff
# trece prin filtru; FFTW nu acceptă dualele, deci convoluția (liniară) se face separat pe valoare și pe fiecare
# derivată parțială (recursiv, deci și pentru Hessiană). α intră prin tabelele nucleului și rămâne Float64.

"""
    OperationalGrid(tau; h = 0.02, alpha_min = 0.5, eps = 1e-7)

The uniform grid of operational time `sₙ = n·h`, n = 0 … S − 1, on which the forward filter carries the density of the
operational time of each event. The end `s_max` is chosen so that `P(D_α(s_max) ≤ τ)` ≤ `eps` for the smallest α of the
search (`alpha_min`): beyond it, no subject followed up to `tau` can still be observed.
"""
struct OperationalGrid
    tau::Float64
    h::Float64
    s_max::Float64
    S::Int
    nodes::Vector{Float64}
    edges::Vector{Float64}
    nfft::Int
end

function OperationalGrid(tau::Real; h::Real = 0.02, alpha_min::Real = 0.5, eps::Real = 1e-7)
    tab = stable_table(StableOneSided(alpha_min))
    x_eps = exp(_interp(Float64(eps), tab.G, tab.lx))       # G(x_eps) = eps
    s_max = (tau / x_eps)^alpha_min
    S = Int(ceil(s_max / h)) + 1
    nodes = collect(0:S-1) .* h
    edges = vcat(0.0, (collect(0:S-1) .+ 0.5) .* h)
    nfft = 1 << Int(ceil(log2(2S)))
    OperationalGrid(Float64(tau), Float64(h), s_max, S, nodes, edges, nfft)
end

"""
    FilterCohort(d::RecurrentData)

The cohort packed for the forward filter: the gaps (`N_max` × n, one column per subject), the number of events, the
covariates (n × p), the end of follow-up and the residual gap of each subject.
"""
struct FilterCohort
    n::Int
    X::Matrix{Float64}
    xs::Vector{Float64}
    p::Int
    tau::Float64
    taus::Vector{Float64}
    common_tau::Bool
    N::Vector{Int}
    Nmax::Int
    gaps::Matrix{Float64}
    resid::Vector{Float64}
end

function FilterCohort(d::RecurrentData)
    ids = d.id; firsts = [i == 1 || ids[i] != ids[i-1] for i in eachindex(ids)]
    starts = findall(firsts); ends = vcat(starts[2:end] .- 1, length(ids))
    times = [d.stop[a:b][d.event[a:b]] for (a, b) in zip(starts, ends)]
    X = d.X[starts, :]; taus = [maximum(d.stop[a:b]) for (a, b) in zip(starts, ends)]
    tau = maximum(d.stop); common = all(taus .== tau)
    N = length.(times); Nmax = max(maximum(N), 1)
    gaps = zeros(Nmax, length(times)); resid = zeros(length(times))
    for (i, t) in enumerate(times)
        if !isempty(t)
            gaps[1:length(t), i] .= diff(vcat(0.0, t))
        end
        resid[i] = (common ? tau : taus[i]) - (isempty(t) ? 0.0 : t[end])
    end
    FilterCohort(length(times), X, X[:, 1], size(X, 2), tau, taus, common, N, maximum(N), gaps, resid)
end

_lin(coh::FilterCohort, b) = coh.p == 1 ? b[1] .* coh.xs : coh.X * b

"""
    piecewise_cum(e, cuts, log_lams)

The cumulative operational baseline Λ₀ at the points `e`, for λ₀ piecewise constant with value `exp(log_lams[k])` on
[cuts[k−1], cuts[k]) (cuts[0] = 0; the last piece extends to ∞). Generic in `log_lams`.
"""
function piecewise_cum(e::AbstractVector{Float64}, cuts::AbstractVector{Float64}, log_lams::AbstractVector{T}) where {T}
    lam = exp.(log_lams); bounds = vcat(0.0, cuts)
    cum_at = vcat(zero(T), cumsum(lam[1:end-1] .* diff(bounds)))
    out = Vector{T}(undef, length(e))
    for (i, v) in enumerate(e)
        c = searchsortedlast(cuts, v)                     # numpy.searchsorted(cuts, v, side = "right")
        out[i] = cum_at[c+1] + lam[c+1] * (v - bounds[c+1])
    end
    return out
end

# --- convoluția pe coloane prin FFT, cu metoda pentru duale -------------------------------------------------------
function _conv(B::AbstractMatrix{Float64}, Wf::AbstractMatrix{ComplexF64}, nfft::Int, S::Int)
    P = zeros(nfft, size(B, 2)); P[1:size(B, 1), :] .= B
    return irfft(rfft(P, 1) .* Wf, nfft, 1)[1:S, :]
end

function _conv(B::AbstractMatrix{D}, Wf::AbstractMatrix{ComplexF64}, nfft::Int, S::Int) where {D<:ForwardDiff.Dual}
    Tg = ForwardDiff.tagtype(D); Np = ForwardDiff.npartials(D)
    v = _conv(ForwardDiff.value.(B), Wf, nfft, S)
    parts = ntuple(k -> _conv(ForwardDiff.partials.(B, k), Wf, nfft, S), Np)
    return [ForwardDiff.Dual{Tg}(v[i, j], ntuple(k -> parts[k][i, j], Np)...) for i in 1:S, j in 1:size(B, 2)]
end

_rfft_cols(W::AbstractMatrix{Float64}, nfft::Int) = (P = zeros(nfft, size(W, 2)); P[1:size(W, 1), :] .= W; rfft(P, 1))

# convoluția directă, O(S²) pe coloană: fiecare celulă își are propria rotunjire (FFT-ul împrăștie eroarea relativă a
# celor mai mari valori peste toate celulele, iar vectorii filtrului acoperă zeci de ordine de mărime; sesiunea 17)
function _conv_direct(B::AbstractMatrix{T}, W::AbstractMatrix{Float64}, S::Int) where {T}
    C = zeros(T, S, size(B, 2))
    Threads.@threads for j in 1:size(B, 2)              # coloanele (subiecții) sunt independente: fire de execuție
        @inbounds for k in 1:S
            acc = zero(T)
            for l in 1:k
                acc += B[l, j] * W[k-l+1, j]
            end
            C[k, j] = acc
        end
    end
    return C
end

# corelația directă: gp[k] = Σ_{l ≥ k} cfac[l] · V[l − k + 1] (factorul final al filtrului)
function _corr_direct(Cf::AbstractMatrix{T}, V::AbstractMatrix{Float64}, S::Int) where {T}
    G = zeros(T, S, size(Cf, 2))
    Threads.@threads for j in 1:size(Cf, 2)
        @inbounds for k in 1:S
            acc = zero(T)
            for l in k:S
                acc += Cf[l, j] * V[l-k+1, j]
            end
            G[k, j] = acc
        end
    end
    return G
end

_clip(x) = clamp(x, -700.0, 700.0)
_fin0(x) = isfinite(_val(x)) ? x : zero(x)

const _TABLES = Dict{Float64,Tuple{StableOneSided,StableTable}}()
function _table(α::Float64)
    key = round(α, digits = 10)
    get!(_TABLES, key) do
        S = StableOneSided(α); (S, stable_table(S))
    end
end

"""
    loglik_filter(α, log_lams, beta, coh, grid, cuts; per_subject = false)
    loglik_filter(θ, coh, grid, cuts; per_subject = false)        # θ = (α, log λ₁ … log λ_K, β₁ … β_p)

Log-likelihood of the observed event paths under the memory model with a piecewise-constant operational baseline
(pieces defined by `cuts`), computed by the forward filter on `grid`: the density of the operational time of each
event is carried on the grid, one gap is a convolution with the stable kernel, and the survival of the last gap closes
the product. It has the same discretisation as the Python package. Generic in `log_lams` and `beta`, so ForwardDiff
gives exact derivatives in them; `per_subject = true` returns the vector of subject contributions.

By default the convolutions are direct, O(S²). The FFT (`direct = false`, the Python default) is faster but adds
round-off noise of up to about 0.03 in log L when the cumulative operational rate spans tens of units, because the
rescaling factor `e^{M_ref − M(s)}` amplifies its absolute error.
"""
function loglik_filter(α::Float64, log_lams::AbstractVector, beta::AbstractVector, coh::FilterCohort,
                       grid::OperationalGrid, cuts::AbstractVector{Float64}; per_subject::Bool = false, direct::Bool = true)
    T = promote_type(eltype(log_lams), eltype(beta), Float64)
    St, tab = _table(α)
    h, S, edges, nfft = grid.h, grid.S, grid.edges, grid.nfft
    n = coh.n
    Lam_e = piecewise_cum(edges, cuts, log_lams)                 # (S+1)
    fx = exp.(_lin(coh, beta))                                   # (n)
    M_e = Lam_e * transpose(fx)                                  # (S+1) × n
    M_node = piecewise_cum(grid.nodes, cuts, log_lams) * transpose(fx)
    M_lo = M_e[1:S, :]; M_hi = M_e[2:S+1, :]
    dM = M_hi .- M_lo
    widths = diff(edges)
    E_rel = similar(M_lo, T); F_rel = similar(M_lo, T)
    for j in 1:n, k in 1:S
        E_rel[k, j] = _val(dM[k, j]) > 1e-12 ? (exp(M_hi[k, j] - M_node[k, j]) - exp(M_lo[k, j] - M_node[k, j])) / max(dM[k, j], 1e-300) : one(T)
        F_rel[k, j] = (exp(-(M_lo[k, j] - M_node[k, j])) - exp(-(M_hi[k, j] - M_node[k, j]))) / widths[k]
    end
    log_scale = zeros(T, n)
    a = zeros(T, S, n)
    ew = edges[2:end] .^ (-1 / α)
    for j in 1:coh.Nmax
        idx = findall(coh.N .> j - 1)
        isempty(idx) && break
        m = length(idx)
        Wk = zeros(S, m)
        for (c, i) in enumerate(idx)
            dt = coh.gaps[j, i]; pref = α * dt^(α - 1)
            Hprev = 0.0                                          # x = ∞ la muchia u = 0: H(∞) = 0
            for k in 1:S
                Hk = H_fast(tab, dt * ew[k])
                Wk[k, c] = max(pref * (Hk - Hprev), 0.0)
                Hprev = Hk
            end
        end
        if j == 1
            a_new = exp.(-M_node[:, idx]) .* F_rel[:, idx] .* Wk ./ h
        else
            a_old = a[:, idx]
            M_ref = [M_node[argmax(view(a_old, :, c)), i] for (c, i) in enumerate(idx)]
            b = a_old .* exp.(_clip.(M_node[:, idx] .- transpose(M_ref))) .* E_rel[:, idx]
            conv = direct ? _conv_direct(b, Wk, S) : _conv(b, _rfft_cols(Wk, nfft), nfft, S)
            a_new = exp.(_clip.(-(M_node[:, idx] .- transpose(M_ref)))) .* F_rel[:, idx] .* max.(conv, 0.0)
        end
        tot = vec(sum(a_new, dims = 1))
        for (c, i) in enumerate(idx)
            bad = !isfinite(_val(tot[c])) || _val(tot[c]) <= 0
            sc = bad ? one(T) : tot[c]
            for k in 1:S
                a_new[k, c] = bad ? zero(T) : _fin0(a_new[k, c] / sc)
            end
            log_scale[i] += bad ? T(-745.0) : log(sc)
            a[:, i] .= view(a_new, :, c)
        end
    end
    # factorul final R(s) = e^{M(s)} ∫_s^∞ μ e^{−M(s″)} P(D(s″ − s) > c) ds″ (+ coada dincolo de grilă)
    Vm = zeros(S, n)
    for i in 1:n
        c = coh.resid[i]
        if c <= 0
            Vm[:, i] .= widths
            continue
        end
        term_prev = 0.0                                          # muchia 0: x = ∞ ⇒ termenul e 0
        for k in 1:S
            x = c * edges[k+1]^(-1 / α)
            term = x^(-α) * G_fast(tab, x) + H_fast(tab, x)
            Vm[k, i] = max(widths[k] - c^α * (term - term_prev), 0.0)
            term_prev = term
        end
    end
    out = Vector{T}(undef, n)
    has = findall(coh.N .> 0)
    if !isempty(has)
        M_ref = [M_node[argmax(view(a, :, i)), i] for i in has]
        cfac = exp.(_clip.(-(M_node[:, has] .- transpose(M_ref)))) .* F_rel[:, has]
        gp = direct ? _corr_direct(cfac, Vm[:, has], S) :
             reverse(_conv(reverse(cfac, dims = 1), _rfft_cols(Vm[:, has], nfft), nfft, S), dims = 1)
        M_end = M_e[S+1, has]
        R = exp.(_clip.(M_node[:, has] .- transpose(M_ref))) .* gp .+ exp.(_clip.(-(transpose(M_end) .- M_node[:, has])))
        R = _fin0.(R)
        for (c, i) in enumerate(has)
            L = h * sum(view(a, :, i) .* view(R, :, c))
            out[i] = (isfinite(_val(L)) && _val(L) > 0 ? log(max(L, 1e-300)) : T(-745.0)) + log_scale[i]
        end
    end
    for i in findall(coh.N .== 0)
        cf = exp.(-M_node[:, i]) .* F_rel[:, i]
        L0 = sum(cf .* Vm[:, i]) + exp(-M_e[S+1, i])
        out[i] = isfinite(_val(L0)) && _val(L0) > 0 ? log(max(L0, 1e-300)) : T(-745.0)
    end
    out = [isfinite(_val(v)) ? v : T(-745.0) for v in out]
    return per_subject ? out : sum(out)
end

function loglik_filter(θ::AbstractVector, coh::FilterCohort, grid::OperationalGrid, cuts::AbstractVector{Float64};
                       per_subject::Bool = false, direct::Bool = true)
    K = length(cuts) + 1
    return loglik_filter(Float64(_val(θ[1])), θ[2:1+K], θ[2+K:end], coh, grid, cuts; per_subject = per_subject, direct = direct)
end
