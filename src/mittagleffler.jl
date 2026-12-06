# mittagleffler.jl — the Mittag-Leffler law by its spectral representation (port of `comes.ml` in the Python package)
# RO: legea Mittag-Leffler prin reprezentarea spectrală; aceeași grilă ca `comes.ml.spectral_grid` din pachetul Python, generică în α (ForwardDiff).
#
# S(t) = E_α(−t^α) = ∫₀^∞ e^{−rt} K_α(r) dr, K_α(r) = (1/π) r^{α−1} sin(απ) / (r^{2α} + 2 r^α cos(απ) + 1);
# trapezoidal rule in v with u = s·sinh(v), r = e^u (nodes concentrated near r = 1 when α → 1).

"""
    spectral_grid(α; h_v = 0.05, span = nothing) -> (r, w)

Nodes and weights with `S(t) ≈ Σ w_j e^{−r_j t}`. Generic in α (works with ForwardDiff duals): the number of nodes is
fixed by the value of α, the nodes and weights are smooth functions of it. Identical to the Python grid.
"""
function spectral_grid(α::T; h_v::Float64 = 0.05, span = nothing) where {T<:Real}
    if α >= 1
        return T[one(T)], T[one(T)]
    end
    width = 2π * (1 - α) / α
    s = min(max(width / 4, 1e-3), one(T) * 1.0)
    sp = span === nothing ? max(32.0, 20.0 / α) : span
    V = asinh(sp / s)
    # numpy.arange(−V, V + 1e-12, h_v): length ⌈(stop − start)/step⌉, values start + i·step
    n = ceil(Int, (_val(V) + 1e-12 - (-_val(V))) / h_v)
    v = [-V + i * h_v for i in 0:n-1]
    u = s .* sinh.(v)
    dudv = s .* cosh.(v)
    r = exp.(u)
    ra = r .^ α
    K = (1 / π) .* r .^ (α - 1) .* sin(α * π) ./ (ra .* ra .+ 2 .* ra .* cos(α * π) .+ 1)
    w = K .* r .* dudv .* h_v
    return r, w ./ sum(w)
end

"""
    MittagLeffler(α; h = 0.05)

The Mittag-Leffler distribution ML(α, λ), with survival function `S(t) = E_α(−λ t^α)`, evaluated through its spectral
representation `S(t; α, 1) = ∫₀^∞ e^{−rt} K_α(r) dr`, a continuous mixture of exponentials. The trapezoidal grid of the
integral (step `h`) is computed once for the given α; the rate λ is passed to [`ml_sf`](@ref) and [`ml_pdf`](@ref).
For α = 1 the distribution is exponential. The type is generic in α, so it works with ForwardDiff dual numbers.

# Examples
```jldoctest
julia> using Comes

julia> m = MittagLeffler(0.7);

julia> round.([ml_sf(m, t) for t in (0.5, 1.0, 2.0)]; digits = 4)
3-element Vector{Float64}:
 0.5458
 0.3996
 0.2632
```
"""
struct MittagLeffler{T<:Real}
    alpha::T
    r::Vector{T}
    w::Vector{T}
end
MittagLeffler(α::Real; h::Float64 = 0.05) = (rw = spectral_grid(α; h_v = h); MittagLeffler(α, rw[1], rw[2]))

"""
    ml_sf(m::MittagLeffler, t, lam = 1.0)

Survival function `S(t; α, λ) = E_α(−λ t^α)` of the Mittag-Leffler law `m` at `t`, with rate `lam`.
"""
function ml_sf(ml::MittagLeffler, t::Real, lam::Real = 1.0)
    ml.alpha >= 1 && return exp(-lam * t)
    ts = t * lam^(1 / ml.alpha)
    return sum(ml.w[j] * exp(-ts * ml.r[j]) for j in eachindex(ml.r))
end

"""
    ml_pdf(m::MittagLeffler, t, lam = 1.0)

Density f(t; α, λ) = −S′(t) of the Mittag-Leffler law `m` at `t`, with rate `lam`.

# Examples
```jldoctest
julia> using Comes

julia> round(ml_pdf(MittagLeffler(0.7), 1.0, 0.8); digits = 4)
0.2127
```
"""
function ml_pdf(ml::MittagLeffler, t::Real, lam::Real = 1.0)
    ml.alpha >= 1 && return lam * exp(-lam * t)
    s = lam^(1 / ml.alpha)
    ts = t * s
    return s * sum(ml.w[j] * ml.r[j] * exp(-ts * ml.r[j]) for j in eachindex(ml.r))
end

"Valoarea reală a unui număr (și a dualelor imbricate). / The plain value, also of nested duals."
_val(x::ForwardDiff.Dual) = _val(ForwardDiff.value(x))
_val(x::Real) = x

_safelog(x) = _val(x) > 1e-300 ? log(x) : log(oftype(x, 1e-300))

"""
    loglik_obs(θ, A; ml = nothing) -> Vector

Log-likelihood contributions of the complete gaps then the censored gaps, `θ = (α, log λ, β₁ … β_p)`; the subject scale is
s = (λ e^{x'β})^{1/α}: log f(g) = log s + log f₁(s·g), log S(c) = log S₁(s·c). Same order and formulas as `loglik_obs` in the Python package.
"""
function loglik_obs(θ::AbstractVector{T}, A; ml = nothing) where {T<:Real}
    a = θ[1]; ll = θ[2]; b = θ[3:end]
    m = ml === nothing ? MittagLeffler(a) : ml
    out = Vector{promote_type(T, eltype(m.r))}(undef, length(A.g) + length(A.c))
    for i in eachindex(A.g)
        s = exp((ll + dot(view(A.Xg, i, :), b)) / a)
        ts = A.g[i] * s
        f = a >= 1 ? s * exp(-ts) : s * sum(m.w[j] * m.r[j] * exp(-ts * m.r[j]) for j in eachindex(m.r))
        out[i] = _safelog(f)
    end
    ng = length(A.g)
    for i in eachindex(A.c)
        s = exp((ll + dot(view(A.Xc, i, :), b)) / a)
        ts = A.c[i] * s
        S = a >= 1 ? exp(-ts) : sum(m.w[j] * exp(-ts * m.r[j]) for j in eachindex(m.r))
        out[ng+i] = _safelog(S)
    end
    return out
end
