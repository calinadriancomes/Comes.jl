# occupancy.jl — grid-recorded (occupancy) data: the exact likelihood of the occupied-cell pattern (session 32)
# RO: datele pe grilă (port din rounded.py și din partea pe ocupare a lui combined.py, ca nucleul C++ al pachetului R):
# filtrul spectral al vârstei cu matricea de tranziție în formă închisă, memoria, gamma și tendința pe ocupare, modelul
# combinat pe ocupare. Pe ocupare derivatele sunt prin diferențe finite, cu pașii din Python și R (nodurile Gauss–Jacobi
# ale lui 𝔢 depind de α printr-o descompunere în valori proprii, prin care ForwardDiff nu trece).

const H_V_OCC = 0.08

"""
    Occupancy

Grid-recorded data: for each subject (sorted identifiers) the occupied cells `cells` (1…Kᵢ), the number of followed
cells `Ks`, the covariate row `X`; the cell width `Delta`; padded arrays `C` (occupied cells), `Y` (occupied) and `R`
(followed) used by the likelihoods.
"""
struct Occupancy
    cells::Vector{Vector{Int}}
    X::Matrix{Float64}
    Ks::Vector{Int}
    K::Int
    Delta::Float64
    m::Vector{Int}
    C::Matrix{Int}
    Y::BitMatrix
    R::BitMatrix
    ids::Vector{Int}
    names::Vector{String}
end

n_subjects(o::Occupancy) = length(o.cells)

function Occupancy(cells, X, Ks, Delta, ids, names)
    n = length(cells); K = maximum(Ks); m = length.(cells); J = max(maximum(m; init = 0), 1)
    C = zeros(Int, n, J); Y = falses(n, K); R = falses(n, K)
    for i in 1:n
        C[i, 1:m[i]] .= cells[i]; Y[i, cells[i]] .= true; R[i, 1:Ks[i]] .= true
    end
    Occupancy(cells, Matrix{Float64}(X), Vector{Int}(Ks), K, Float64(Delta), m, C, Y, R, ids, names)
end

with_X(o::Occupancy, X) = Occupancy(o.cells, Matrix{Float64}(X), o.Ks, o.K, o.Delta, o.m, o.C, o.Y, o.R, o.ids, o.names)

"""
    occupancy_from_cohort(d::RecurrentData; Delta) -> Occupancy

Grid-recorded data from a cohort: each event is assigned to cell ⌈t/Δ⌉, events in the same cell are merged, and subject
i is followed on Kᵢ = ⌈τᵢ/Δ⌉ cells. As `occupancy_from_cohort(d, Delta = Δ)` of the Python and R packages.

# Examples
```jldoctest
julia> using Comes

julia> o = occupancy_from_cohort(example_cohort(); Delta = 0.25);

julia> length(o.cells), sum(o.m)
(200, 575)
```
"""
function occupancy_from_cohort(d::RecurrentData; Delta::Real)
    ids = sort(unique(d.id)); pos = Dict(v => i for (i, v) in enumerate(ids)); n = length(ids)
    tev = [Float64[] for _ in 1:n]; tmax = fill(-Inf, n); X = zeros(n, size(d.X, 2)); seen = falses(n)
    for r in eachindex(d.id)
        i = pos[d.id[r]]
        d.event[r] && push!(tev[i], d.stop[r])
        tmax[i] = max(tmax[i], d.stop[r])
        if !seen[i]
            X[i, :] .= d.X[r, :]; seen[i] = true
        end
    end
    Ks = [max(ceil(Int, tmax[i] / Delta - 1e-9), 1) for i in 1:n]
    cells = [sort(unique(clamp.(ceil.(Int, tev[i] ./ Delta .- 1e-12), 1, Ks[i]))) for i in 1:n]
    Occupancy(cells, X, Ks, Delta, ids, d.names)
end

# ---------------------------------------------------------------------------------------------------------------
# Quadrature rules by Golub–Welsch
# ---------------------------------------------------------------------------------------------------------------
function _golub_welsch(a::Vector{Float64}, b::Vector{Float64}, mu0::Float64)
    E = eigen(SymTridiagonal(a, sqrt.(b)))
    o = sortperm(E.values)
    return E.values[o], mu0 .* E.vectors[1, o] .^ 2
end

"""Gauss–Jacobi nodes and weights for the weight (1 − x)^al (1 + x)^be on [−1, 1] (scipy's `roots_jacobi`)."""
function gauss_jacobi(n::Int, al::Float64, be::Float64)
    k = 0:n-1
    s = 2 .* k .+ al .+ be
    a = [kk == 0 ? (be - al) / (al + be + 2) : (be^2 - al^2) / (s[kk+1] * (s[kk+1] + 2)) for kk in k]
    kk = 1:n-1; s1 = 2 .* kk .+ al .+ be
    b = 4 .* kk .* (kk .+ al) .* (kk .+ be) .* (kk .+ al .+ be) ./ (s1 .^ 2 .* (s1 .+ 1) .* (s1 .- 1))
    mu0 = exp((al + be + 1) * log(2) + loggamma(al + 1) + loggamma(be + 1) - loggamma(al + be + 2))
    _golub_welsch(collect(Float64, a), collect(Float64, b), mu0)
end

"""Gauss–Hermite nodes and weights for the weight e^{−x²/2} (scipy's `roots_hermitenorm`)."""
gauss_hermite_prob(n::Int) = _golub_welsch(zeros(n), collect(Float64, 1:n-1), sqrt(2π))

# ---------------------------------------------------------------------------------------------------------------
# e(c) = E_{1,α+1}(−c), its negative derivative, and the transition matrix of the age filter
# ---------------------------------------------------------------------------------------------------------------
"""
    EFun(alpha)

The function 𝔢(c) = E_{1,α+1}(−c) = (1/Γ(α)) ∫₀¹ (1 − z)^{α−1} e^{−cz} dz of the age filter, prepared for one α: 64
Gauss–Jacobi nodes and weights for c ≤ 60, the asymptotic series Σ (1 − α)_k c^{−k−1} / Γ(α) above, and the
coefficients of the series of E_{1,α+1} used for the divided differences of small arguments.
"""
struct EFun
    alpha::Float64
    z::Vector{Float64}
    w::Vector{Float64}
    poch::Vector{Float64}
    Ga::Float64
    inv_g::Vector{Float64}
    c_switch::Float64
end

function EFun(alpha::Float64; n = 64, c_switch = 60.0, kmax = 40, ksmall = 30)
    x, w = gauss_jacobi(n, alpha - 1, 0.0)
    k = 0:kmax
    poch = alpha < 1 ? exp.(loggamma.(1 - alpha .+ k) .- loggamma(1 - alpha)) : Float64.(k .== 0)
    EFun(alpha, 0.5 .* (x .+ 1), w .* 2^(-alpha) ./ gamma(alpha), poch, gamma(alpha), exp.(-loggamma.((1:ksmall) .+ alpha .+ 1)), c_switch)
end

function _e_ep(c::Float64, f::EFun)
    if c <= f.c_switch
        s = 0.0; sp = 0.0
        for k in eachindex(f.z)
            ez = exp(-(c * f.z[k])); s += ez * f.w[k]; sp += ez * (f.w[k] * f.z[k])
        end
        return s, sp
    end
    lc = log(c); s = 0.0; sp = 0.0
    for k in eachindex(f.poch)
        s += exp(-(lc * k)) * f.poch[k]                  # k − 1 + 1 = k (1-based)
    end
    for k in eachindex(f.poch)
        sp += exp(-(lc * (k + 1))) * (f.poch[k] * k)
    end
    return s / f.Ga, sp / f.Ga
end

"""
    efun_e(f::EFun, c)

The value 𝔢(c) = E_{1,α+1}(−c) (see [`EFun`](@ref)).
"""
efun_e(f::EFun, c::Real) = _e_ep(Float64(c), f)[1]

"""
    efun_ep(f::EFun, c)

The negative derivative −𝔢′(c) = (1/Γ(α)) ∫₀¹ z (1 − z)^{α−1} e^{−cz} dz.
"""
efun_ep(f::EFun, c::Real) = _e_ep(Float64(c), f)[2]

function _divdiff_small(a::Float64, b::Float64, f::EFun)
    h = 1.0; bpow = 1.0; acc = f.inv_g[1] * h
    for j in 2:length(f.inv_g)
        bpow = bpow * b; h = a * h + bpow
        acc = acc + (iseven(j - 1) ? 1.0 : -1.0) * f.inv_g[j] * h
    end
    return acc
end

"""
    efun_divdiff(f::EFun, a, b)

The divided difference `D[𝔢](a, b) = (𝔢(a) − 𝔢(b))/(b − a)`; the diagonal by 𝔢′, small arguments by the series of
E_{1,α+1} (no cancellation).
"""
function efun_divdiff(f::EFun, a::Real, b::Real)
    a = Float64(a); b = Float64(b)
    max(a, b) <= 0.5 && return _divdiff_small(a, b, f)
    a == b && return efun_ep(f, a)
    return (efun_e(f, a) - efun_e(f, b)) / (b - a)
end

struct _OccGrid
    r::Vector{Float64}
    w::Vector{Float64}
    logw::Vector{Float64}
    ef::Union{EFun, Nothing}
end

const _OCC_GRID = Dict{Float64, _OccGrid}()
const _OCC_LOCK = ReentrantLock()

function _occ_grid(alpha::Float64)::_OccGrid
    key = round(alpha; digits = 10)
    lock(_OCC_LOCK) do
        get!(_OCC_GRID, key) do
            length(_OCC_GRID) > 400 && empty!(_OCC_GRID)
            r, w = spectral_grid(alpha; h_v = H_V_OCC)
            _OccGrid(r, w, log.(w), alpha < 1 ? EFun(alpha) : nothing)
        end
    end
end

"""
    ml_transition(alpha, mu_tilde) -> (rt, logw, M)

The rates in cell units `rt = r μ̃^{1/α}`, the log weights and the transition matrix of the age filter for one rate
μ̃ = μΔ^α: `M[ρ, r] = w_r r̃_r {D[e^{−c}](r̃_r, r̃_ρ) + μ̃ D[𝔢](r̃_r, r̃_ρ)}`.
"""
function ml_transition(alpha::Float64, mu_tilde::Float64)
    g = _occ_grid(alpha)
    rt = g.r .* mu_tilde^(1 / alpha)
    return rt, g.logw, _transition_matrix(rt, g.w, g.ef::EFun, mu_tilde)
end

function _transition_matrix(rt::Vector{Float64}, w::Vector{Float64}, f::EFun, mu_tilde::Float64)
    nr = length(rt)
    ev = zeros(nr); epv = zeros(nr); ex = zeros(nr)
    for i in 1:nr
        ev[i], epv[i] = _e_ep(rt[i], f); ex[i] = exp(-rt[i])
    end
    ns = count(<=(0.5), rt)
    M = Matrix{Float64}(undef, nr, nr)
    for j in 1:nr
        wr = w[j] * rt[j]
        @inbounds for i in 1:nr
            a = rt[j]; b = rt[i]; dl = abs(a - b)
            gg = dl < 1e-10 ? 1.0 - 0.5 * dl : -expm1(-dl) / (dl > 0 ? dl : 1.0)
            E2 = (a <= b ? ex[j] : ex[i]) * gg
            De = (i <= ns && j <= ns) ? _divdiff_small(rt[j], rt[i], f) : (i == j ? epv[i] : (ev[j] - ev[i]) / (rt[i] - rt[j]))
            M[i, j] = (E2 + mu_tilde * De) * wr
        end
    end
    return M
end

# The spectral age filter for one subject (cells: the occupied cells, K: the followed cells).
function _filter(rt, logw, M, cells, K)
    nr = length(rt); logPsi = zeros(nr); A = zeros(nr); P = zeros(nr)
    scale = 0.0; prev = 0
    for cj in cells
        gap = Float64(cj - prev - 1)
        amax = -Inf
        for r in 1:nr
            A[r] = logPsi[r] - gap * rt[r]; A[r] > amax && (amax = A[r])
        end
        fill!(P, 0.0)
        for r in 1:nr
            e = exp(A[r] - amax); e == 0.0 && continue
            @inbounds for ρ in 1:nr
                P[ρ] += e * M[ρ, r]
            end
        end
        s = maximum(P)
        for ρ in 1:nr
            logPsi[ρ] = log(P[ρ] / s)
        end
        scale += amax + log(s); prev = cj
    end
    tail = Float64(K - prev)
    for r in 1:nr
        A[r] = logPsi[r] + logw[r] - tail * rt[r]
    end
    return scale + _logsumexp(A)
end

_occ_lin(log_lam, β, o::Occupancy) = log_lam .+ o.X * β

"""Per-subject log-likelihood of the Bernoulli null (α = 1, θ = 0, k = 1) on occupancy."""
function loglik_poisson_occ(log_lam, β, o::Occupancy)
    c = exp.(_occ_lin(log_lam, β, o)) .* o.Delta
    return o.m .* log.(-expm1.(-c)) .- c .* (o.Ks .- o.m)
end

"""
    loglik_rounded_ml(θ, o::Occupancy; per_subject = false)

The memory model on occupancy at `θ = (α, log λ, β)`: the exact probability of the occupied-cell pattern by the spectral
age filter (merged events within a cell included). Subjects with the same rate share one transition matrix; the groups
are processed in parallel (`Threads.@threads`).
"""
function loglik_rounded_ml(θ::AbstractVector, o::Occupancy; per_subject::Bool = false)
    α = Float64(θ[1]); ll = Float64(θ[2]); β = Float64.(θ[3:end])
    if α >= 1 - 1e-12
        out = loglik_poisson_occ(ll, β, o)
    else
        mu = exp.(_occ_lin(ll, β, o)); u = unique(mu)
        groups = [findall(==(v), mu) for v in u]
        out = zeros(length(mu))
        Da = o.Delta^α
        Threads.@threads for gidx in eachindex(u)
            rt, logw, M = ml_transition(α, u[gidx] * Da)
            for i in groups[gidx]
                out[i] = _filter(rt, logw, M, o.cells[i], o.Ks[i])
            end
        end
    end
    out = [isfinite(v) ? v : -745.0 for v in out]
    return per_subject ? out : sum(out)
end

# log E[exp(F(Z))] for Z ~ Gamma(1/θ, θ), F(z) = m log(1 − e^{−zc}) − zc(K − m): the trapezoid in y = log z around the
# maximum over a coarse grid (k = 1/θ ≤ 200), Gauss–Hermite around the mean above.
function _gamma_expect(m, c, K, θ)
    k = 1 / θ
    F(z) = (zc = z * c; m * log(-expm1(-zc)) - zc * (K - m))
    if k <= 200
        phi(y) = (z = exp(y); F(z) + k * y - z / θ - loggamma(k) - k * log(θ))
        yc = range(-45.0, 20.0; length = 261)
        vals = phi.(yc); ystar = yc[argmax(vals)]
        step = min(0.083, 0.2 / sqrt(k)); W = 32.0
        nloc = ceil(Int, (2W + step / 2) / step)
        v = [phi(ystar + (-W + step * t)) for t in 0:nloc-1]
        return _logsumexp(v) + log(step)
    end
    x, w = gauss_hermite_prob(48)
    zeta = k .+ sqrt(k) .* x; ok = zeta .> 0
    x = x[ok]; w = w[ok]; zeta = zeta[ok]
    logw = log.(w) .+ (k - 1) .* log.(zeta) .- zeta .- loggamma(k) .+ 0.5 .* x .^ 2 .+ 0.5 * log(k)
    return _logsumexp(F.(θ .* zeta) .+ logw)
end

"""The Poisson–gamma model on occupancy at `θ = (θ, log λ, β)`: given Z the cells are independent Bernoulli trials."""
function loglik_rounded_gamma(q::AbstractVector, o::Occupancy; per_subject::Bool = false)
    θ = Float64(q[1]); ll = Float64(q[2]); β = Float64.(q[3:end])
    if θ < 1e-8
        out = loglik_poisson_occ(ll, β, o)
    else
        c = exp.(_occ_lin(ll, β, o)) .* o.Delta
        cache = Dict{Tuple{Int, Float64, Int}, Float64}()
        out = zeros(length(c))
        for i in eachindex(c)
            key = (o.m[i], c[i], o.Ks[i])
            out[i] = get!(cache, key) do
                o.m[i] == 0 ? -log1p(θ * c[i] * o.Ks[i]) / θ : _gamma_expect(Float64(o.m[i]), c[i], Float64(o.Ks[i]), θ)
            end
        end
    end
    out = [isfinite(v) ? v : -745.0 for v in out]
    return per_subject ? out : sum(out)
end

"""The Weibull-trend Poisson process on occupancy at `(log k, log σ, β)`: independent cells on the followed ones."""
function loglik_rounded_nhpp(q::AbstractVector, o::Occupancy; per_subject::Bool = false)
    kw = exp(q[1]); sig = exp(q[2]); β = q[3:end]
    edges = (0:o.K) .* o.Delta
    Lam = diff((edges ./ sig) .^ kw)
    lin = exp.(o.X * β)
    out = zeros(promote_type(eltype(q), Float64), n_subjects(o))
    for i in 1:n_subjects(o)
        s = zero(eltype(out))
        for k in 1:o.K
            o.R[i, k] || continue
            a = lin[i] * Lam[k]
            s += o.Y[i, k] ? log(-expm1(-a)) : -a
        end
        out[i] = isfinite(_val(s)) ? s : oftype(s, -745.0)
    end
    return per_subject ? out : sum(out)
end

# ---------------------------------------------------------------------------------------------------------------
# Fits (finite differences with the steps of the Python and R packages)
# ---------------------------------------------------------------------------------------------------------------
"""
Projected L-BFGS in a box (the stopping rules of scipy's L-BFGS-B): `fv(x)` is the objective and `gr(x, f)` its gradient
at `x` (given f = fv(x)); the variables at a bound with the gradient pointing outwards are held fixed, the others move
along the two-loop L-BFGS direction restricted to them, and the step is a projected backtracking (Armijo) search on fv
alone, extrapolated (doubled) while f falls when the full step is accepted. Stops when the projected gradient
max|P(x − ∇f) − x| is below `pgtol`, or when the relative reduction (fₖ − fₖ₊₁)/max(|fₖ|, |fₖ₊₁|, 1) is below `ftol`
twice in a row (the L-BFGS memory is cleared after the first, so a poor quasi-Newton step does not end the search).
Returns `(minimizer, minimum, converged, iterations)`.
"""
function _lbfgsb(fv, gr, x0, lower, upper; m = 10, ftol = 2.2e-9, pgtol = 1e-5, iterations = 200)
    x = clamp.(Float64.(x0), lower, upper); f = fv(x); g = gr(x, f); n = length(x)
    S = Vector{Vector{Float64}}(); Yv = Vector{Vector{Float64}}()
    pg(x, g) = maximum(abs.(clamp.(x .- g, lower, upper) .- x); init = 0.0)
    pg(x, g) <= pgtol && return (minimizer = x, minimum = f, converged = true, iterations = 0)
    stalled = false
    for it in 1:iterations
        free = [!((x[j] <= lower[j] && g[j] > 0) || (x[j] >= upper[j] && g[j] < 0)) for j in 1:n]
        q = g .* free
        Sf = [s .* free for s in S]; Yf = [y .* free for y in Yv]       # the pairs restricted to the free variables
        use = [dot(Sf[k], Yf[k]) > 1e-12 * dot(Yf[k], Yf[k]) && dot(Yf[k], Yf[k]) > 0 for k in eachindex(S)]
        al = zeros(length(S))
        for k in length(S):-1:1
            use[k] || continue
            al[k] = dot(Sf[k], q) / dot(Sf[k], Yf[k]); q .-= al[k] .* Yf[k]
        end
        kl = findlast(use)
        kl !== nothing && (q .*= dot(Sf[kl], Yf[kl]) / dot(Yf[kl], Yf[kl]))
        for k in eachindex(S)
            use[k] || continue
            b = dot(Yf[k], q) / dot(Sf[k], Yf[k]); q .+= (al[k] - b) .* Sf[k]
        end
        d = -q
        if !(dot(d, g) < 0) || !all(isfinite, d)                   # not a descent direction: steepest descent
            d = -(g .* free); empty!(S); empty!(Yv)
        end
        t = isempty(S) && it == 1 ? min(1.0, 1 / max(norm(d), 1e-300)) : 1.0
        xn = x; fnew = f; ok = false; first_trial = true
        for _ in 1:40
            xn = clamp.(x .+ t .* d, lower, upper)
            fnew = fv(xn)
            if isfinite(fnew) && fnew <= f + 1e-4 * dot(g, xn .- x)
                ok = true; break
            end
            t /= 2; first_trial = false
        end
        if !ok                                                     # no decrease: retry once from steepest descent
            isempty(S) && return (minimizer = x, minimum = f, converged = false, iterations = it)
            empty!(S); empty!(Yv); continue
        end
        if first_trial                                             # the full step was accepted: extrapolate while f falls
            for _ in 1:10
                x2 = clamp.(x .+ (2t) .* d, lower, upper)
                x2 == xn && break
                f2 = fv(x2)
                (isfinite(f2) && f2 < fnew) || break
                xn = x2; fnew = f2; t *= 2
            end
        end
        gnew = gr(xn, fnew)
        s = xn .- x; y = gnew .- g
        if dot(s, y) > 2.2e-16 * dot(y, y)
            push!(S, s); push!(Yv, y)
            length(S) > m && (popfirst!(S); popfirst!(Yv))
        end
        red = (f - fnew) / max(abs(f), abs(fnew), 1.0)
        x = xn; f = fnew; g = gnew
        pg(x, g) <= pgtol && return (minimizer = x, minimum = f, converged = true, iterations = it)
        if red <= ftol                                             # a small reduction: stop only if it repeats after a reset
            stalled && return (minimizer = x, minimum = f, converged = true, iterations = it)
            stalled = true; empty!(S); empty!(Yv)
        else
            stalled = false
        end
    end
    return (minimizer = x, minimum = f, converged = false, iterations = iterations)
end

"""Box minimization with a forward-difference gradient of absolute step `step` (scipy's L-BFGS-B without gradient)."""
function _box_opt_fd(f, x0, lower, upper; step = 1e-6, g_tol = 1e-7, f_reltol = 1e-12, iterations = 200, central::Bool = false)
    function gr(x, f0)
        G = zeros(length(x))
        for j in eachindex(x)
            e = zeros(length(x))
            if central && x[j] - step >= lower[j] && x[j] + step <= upper[j]   # central differences inside the box
                e[j] = step; G[j] = (f(x .+ e) - f(x .- e)) / (2 * step)
            elseif x[j] + step > upper[j]
                e[j] = -step; G[j] = (f0 - f(x .+ e)) / step
            else
                e[j] = step; G[j] = (f(x .+ e) - f0) / step
            end
        end
        G
    end
    _lbfgsb(f, gr, x0, lower, upper; ftol = f_reltol, pgtol = g_tol, iterations = iterations)
end

"""Central-difference Hessian with step `eps` per coordinate (the formula of the Python and R packages)."""
function _fd_hessian(f, p, eps)
    k = length(p); H = zeros(k, k)
    for i in 1:k, j in i:k
        ei = zeros(k); ej = zeros(k); ei[i] = eps[i]; ej[j] = eps[j]
        H[i, j] = H[j, i] = (f(p .+ ei .+ ej) - f(p .+ ei .- ej) - f(p .- ei .+ ej) + f(p .- ei .- ej)) / (4 * eps[i] * eps[j])
    end
    H
end

function _fd_cov(f_vec, θ, eps)
    k = length(θ)
    C = try
        Matrix(inv(Symmetric(_fd_hessian(q -> -sum(f_vec(q)), θ, eps))))
    catch
        return fill(NaN, k, k), fill(NaN, k, k)
    end
    G = reduce(hcat, [(ej = zeros(k); ej[j] = eps[j]; (f_vec(θ .+ ej) .- f_vec(θ .- ej)) ./ (2 * eps[j])) for j in 1:k])
    return C, C * (G' * G) * C
end

"""The MLE of the Bernoulli null on occupancy: cloglog regression of the occupied cells (Newton)."""
function fit_poisson_occ(o::Occupancy)
    m = Float64.(o.m); K = Float64.(o.Ks); D = o.Delta; p = size(o.X, 2)
    pbar = clamp(sum(m) / max(sum(K), 1.0), 1e-9, 1 - 1e-9)
    nll(q) = -sum(loglik_poisson_occ(q[1], q[2:end], o))
    q = _newton(nll, vcat(log(-log1p(-pbar) / D), zeros(p)))
    return (log_lam = q[1], coef = q[2:end], loglik = -nll(q), ll_subject = loglik_poisson_occ(q[1], q[2:end], o))
end

_se_vec(C) = [isfinite(C[j, j]) && C[j, j] > 0 ? sqrt(C[j, j]) : NaN for j in 1:size(C, 1)]

function _embed(C, kk, k)
    k == kk && return C
    F = fill(NaN, kk, kk); F[kk-k+1:kk, kk-k+1:kk] .= C; F
end

"""
    fit_rounded_ml(o::Occupancy; alpha_bounds = (0.3, 1.0))

The memory model on occupancy data ([`loglik_rounded_ml`](@ref)), with the boundary test of α = 1 against the Bernoulli
(Poisson) null, p = ½ P(χ²₁ > LRT). Analysing grid-recorded data as if the times were exact biases α̂ once the grid step is
not negligible against the gaps; this likelihood avoids that bias.

# Returns
`alpha`, `log_lam`, `coef`, `se_alpha`, `se_coef`, `se_coef_robust`, `cov`, `cov_robust` (order α, log λ, β),
`loglik`, `ll_subject`, `loglik_poisson`, `lrt`, `p_alpha_eq_1`, `interior`, `converged`.
"""
function fit_rounded_ml(o::Occupancy; alpha_bounds = (0.3, 1.0))
    p = size(o.X, 2); kk = 2 + p
    p0 = fit_poisson_occ(o)
    nll(q) = -loglik_rounded_ml(q, o)
    lower = vcat(alpha_bounds[1], p0.log_lam - 6, p0.coef .- 4); upper = vcat(alpha_bounds[2] - BOUNDARY_TOL / 10, p0.log_lam + 6, p0.coef .+ 4)
    best = nothing
    for a0 in (0.6, 0.85)
        res = _box_opt_fd(nll, vcat(a0, p0.log_lam, p0.coef), lower, upper)
        (best === nothing || res.minimum < best.minimum) && (best = res)
    end
    ll_full = -best.minimum; ll0 = p0.loglik
    θ = ll0 >= ll_full ? vcat(1.0, p0.log_lam, p0.coef) : best.minimizer
    ll_full = max(ll_full, ll0)
    interior = θ[1] < alpha_bounds[2] - BOUNDARY_TOL
    lrt = max(0.0, 2 * (ll_full - ll0))
    if interior
        eps = vcat(min(1e-3, max((1 - θ[1]) / 2.5, 1e-4)), fill(1e-3, 1 + p))
        C, V = _fd_cov(q -> loglik_rounded_ml(q, o; per_subject = true), θ, eps); k = kk
    else
        C, V = _fd_cov(q -> loglik_poisson_occ(q[1], q[2:end], o), θ[2:end], fill(1e-3, 1 + p)); k = kk - 1
    end
    C = _embed(C, kk, k); V = _embed(V, kk, k); se = _se_vec(C); sr = _se_vec(V)
    return (alpha = θ[1], log_lam = θ[2], coef = θ[3:end], se_alpha = se[1], se_coef = se[3:end], se_coef_robust = sr[3:end],
            cov = C, cov_robust = V, loglik = ll_full, ll_subject = loglik_rounded_ml(θ, o; per_subject = true),
            loglik_poisson = ll0, lrt = lrt, p_alpha_eq_1 = lrt > 0 ? 0.5 * _chi2_1_sf(lrt) : 1.0, interior = interior,
            converged = best.converged, subject_ids = o.ids)
end

"""
    fit_rounded_gamma(o::Occupancy; theta_max = 30.0)

The Poisson model with gamma frailty on occupancy data ([`loglik_rounded_gamma`](@ref)); θ = 0 is tested against the
Bernoulli null with p = ½ P(χ²₁ > LRT). Returns `theta`, `log_lam`, `coef`, standard errors, `cov`, `cov_robust`,
`loglik`, `ll_subject`, `lrt`, `p_theta_eq_0`, `interior`, `converged`.
"""
function fit_rounded_gamma(o::Occupancy; theta_max::Float64 = 30.0)
    p = size(o.X, 2); kk = 2 + p
    p0 = fit_poisson_occ(o)
    nll(q) = -loglik_rounded_gamma(q, o)
    lower = vcat(0.0, p0.log_lam - 6, p0.coef .- 4); upper = vcat(theta_max, p0.log_lam + 6, p0.coef .+ 4)
    best = nothing
    for t0 in (0.1, 1.0)
        res = _box_opt_fd(nll, vcat(t0, p0.log_lam, p0.coef), lower, upper)
        (best === nothing || res.minimum < best.minimum) && (best = res)
    end
    ll_full = -best.minimum; ll0 = p0.loglik
    θ = ll_full > ll0 ? best.minimizer : vcat(0.0, p0.log_lam, p0.coef)
    ll_full = max(ll_full, ll0); interior = θ[1] > 1e-6
    lrt = max(0.0, 2 * (ll_full - ll0))
    if interior
        C, V = _fd_cov(q -> loglik_rounded_gamma(q, o; per_subject = true), θ, vcat(min(1e-3, θ[1] / 2.5), fill(1e-3, 1 + p))); k = kk
    else
        C, V = _fd_cov(q -> loglik_poisson_occ(q[1], q[2:end], o), θ[2:end], fill(1e-3, 1 + p)); k = kk - 1
    end
    C = _embed(C, kk, k); V = _embed(V, kk, k); se = _se_vec(C); sr = _se_vec(V)
    return (theta = θ[1], log_lam = θ[2], coef = θ[3:end], se_theta = se[1], se_coef = se[3:end], se_coef_robust = sr[3:end],
            cov = C, cov_robust = V, loglik = ll_full, ll_subject = loglik_rounded_gamma(θ, o; per_subject = true),
            loglik_poisson = ll0, lrt = lrt, p_theta_eq_0 = lrt > 0 ? 0.5 * _chi2_1_sf(lrt) : 1.0, interior = interior,
            converged = best.converged, subject_ids = o.ids)
end

"""
    fit_rounded_nhpp(o::Occupancy)

The Weibull-trend Poisson process on occupancy data ([`loglik_rounded_nhpp`](@ref)); k = 1 is tested with an ordinary
χ²₁ likelihood-ratio test. Returns `k`, `log_sigma`, `coef`, standard errors, `cov`, `cov_robust`, `loglik`,
`ll_subject`, `lrt`, `p_k_eq_1`, `converged`.
"""
function fit_rounded_nhpp(o::Occupancy)
    p = size(o.X, 2); kk = 2 + p
    p0 = fit_poisson_occ(o); ls0 = -p0.log_lam
    nll(q) = -loglik_rounded_nhpp(q, o)
    lower = vcat(log(0.15), ls0 - 8, p0.coef .- 4); upper = vcat(log(6.0), ls0 + 8, p0.coef .+ 4)
    best = nothing
    for k0 in (0.7, 1.0, 1.4)
        res = _box_opt_fd(nll, vcat(log(k0), ls0, p0.coef), lower, upper)
        (best === nothing || res.minimum < best.minimum) && (best = res)
    end
    θ = best.minimizer; ll_full = -best.minimum; ll0 = p0.loglik
    lrt = max(0.0, 2 * (ll_full - ll0))
    C, V = _fd_cov(q -> loglik_rounded_nhpp(q, o; per_subject = true), θ, fill(1e-3, kk))
    se = _se_vec(C); sr = _se_vec(V)
    return (k = exp(θ[1]), log_k = θ[1], log_sigma = θ[2], coef = θ[3:end], se_coef = se[3:end], se_coef_robust = sr[3:end],
            cov = C, cov_robust = V, loglik = ll_full, ll_subject = loglik_rounded_nhpp(θ, o; per_subject = true),
            loglik_poisson = ll0, lrt = lrt, p_k_eq_1 = _chi2_1_sf(lrt), converged = best.converged, subject_ids = o.ids)
end
