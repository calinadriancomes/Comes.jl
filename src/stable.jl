# stable.jl — the one-sided α-stable law and the primitives of the forward filter (port of `comes.stable` in the Python package)
# RO: densitatea stabilă unilaterală (Kanter/Zolotarev) și primitiva H_α prin gamma incompletă; tabelele pe grila log x
# cu interpolare liniară, exact ca în Python (aceleași noduri, aceeași regulă la capete).
#
# G(x) = P(D ≤ x) = (1/π) ∫₀^π exp(−x^{−α/(1−α)} A(φ)) dφ,  A(φ) = [sin(αφ)/sin φ]^{α/(1−α)} · sin((1−α)φ)/sin φ;
# H_p(x) = ∫ₓ^∞ y^{−p} g(y) dy = Γ(q) (1/π) ∫₀^π A^{1−q} P(q, A x^{−α/(1−α)}) dφ, q = 1 + p(1−α)/α (here p = α, q = 2 − α).

"""
    StableOneSided(α; n_phi = 256)

The one-sided α-stable law of `D_α(1)`, 0 < α < 1, with Laplace transform E e^{−u D} = e^{−u^α}: the law of the
subordinator whose inverse is the memory clock. The distribution function, the density and the primitives used by the
forward filter are computed from Zolotarev's integral representation with `n_phi` Gauss–Legendre nodes.

See [`stable_cdf`](@ref), [`stable_pdf`](@ref), [`stable_H`](@ref) and [`stable_table`](@ref).

# Examples
```jldoctest
julia> using Comes

julia> S = StableOneSided(0.7);

julia> round(stable_cdf(S, 1.0); digits = 4)
0.5372
```
"""
struct StableOneSided
    alpha::Float64
    phi::Vector{Float64}
    wphi::Vector{Float64}
    A::Vector{Float64}
    logA::Vector{Float64}
    r::Float64
end

function StableOneSided(α::Real; n_phi::Int = 256)
    0 < α < 1 || throw(ArgumentError("alpha must be in (0, 1)"))
    a = Float64(α)
    x, w = gauss(n_phi)                                   # Gauss–Legendre pe [−1, 1] (numpy.leggauss)
    phi = 0.5 * π .* (x .+ 1.0); wphi = 0.5 * π .* w
    A = (sin.(a .* phi) ./ sin.(phi)) .^ (a / (1 - a)) .* sin.((1 - a) .* phi) ./ sin.(phi)
    StableOneSided(a, phi, wphi, A, log.(A), a / (1 - a))
end

"""
    stable_cdf(S::StableOneSided, x)

Distribution function G(x) = P(D ≤ x) = (1/π) ∫₀^π exp(−x^{−α/(1−α)} A(φ)) dφ.
"""
function stable_cdf(S::StableOneSided, x::Real)
    x <= 0 && return 0.0
    z = x^(-S.r)
    return sum(S.wphi[j] * exp(-z * S.A[j]) for j in eachindex(S.A)) / π
end

"""
    stable_pdf(S::StableOneSided, x)

Density g(x) = G′(x) of the one-sided stable law.
"""
function stable_pdf(S::StableOneSided, x::Real)
    x <= 0 && return 0.0
    z = x^(-S.r)
    e = sum(S.A[j] * S.wphi[j] * exp(-z * S.A[j]) for j in eachindex(S.A))
    return S.r * x^(-1 / (1 - S.alpha)) * e / π
end

"""
    stable_H(S::StableOneSided, x; p = α)

The primitive `H_p(x) = ∫ₓ^∞ y^{−p} g(y) dy` (default p = α), computed through the regularised incomplete gamma
function; with G it gives the masses of the stable kernel on the cells of the operational grid in the forward filter.
"""
function stable_H(S::StableOneSided, x::Real; p::Real = S.alpha)
    q = 1 + p * (1 - S.alpha) / S.alpha
    lg = loggamma(q)
    if x <= 0
        return exp(lg) * sum(S.wphi[j] * exp((1 - q) * S.logA[j]) for j in eachindex(S.A)) / π
    end
    z = x^(-S.r)
    acc = 0.0
    for j in eachindex(S.A)
        acc += gamma_inc(q, z * S.A[j], 0)[1] * exp((1 - q) * S.logA[j]) * S.wphi[j]
    end
    return exp(lg) * acc / π
end

"""
    StableTable

Tables of G and `H_α` on a logarithmic grid of x, built by [`stable_table`](@ref) and read by [`G_fast`](@ref) and
[`H_fast`](@ref) with linear interpolation in log x (the same nodes and end rules as the Python package).
"""
struct StableTable
    lx::Vector{Float64}
    G::Vector{Float64}
    H::Vector{Float64}
    H0::Float64
    xmin::Float64
    xmax::Float64
    tailc::Float64
    alpha::Float64
end

"""
    stable_table(S::StableOneSided; xmin = 1e-8, xmax = 1e8, n = 1400) -> StableTable

Tabulates G and `H_α` at `n` points equally spaced in log x on [`xmin`, `xmax`].
"""
function stable_table(S::StableOneSided; xmin = 1e-8, xmax = 1e8, n = 1400)
    a, b = log(xmin), log(xmax); step = (b - a) / (n - 1)
    lx = [a + i * step for i in 0:n-1]; lx[end] = b    # numpy.linspace: i·step + start, ultimul exact
    x = exp.(lx)
    StableTable(lx, [stable_cdf(S, v) for v in x], [stable_H(S, v) for v in x], stable_H(S, 0.0), xmin, xmax,
                1 / (2 * gamma(1 - S.alpha)), S.alpha)
end

"""numpy.interp(v, xp, fp) for increasing xp (constant beyond the ends)."""
@inline function _interp(v::Float64, xp::Vector{Float64}, fp::Vector{Float64})
    v <= xp[1] && return fp[1]
    v >= xp[end] && return fp[end]
    j = searchsortedlast(xp, v)
    slope = (fp[j+1] - fp[j]) / (xp[j+1] - xp[j])
    return slope * (v - xp[j]) + fp[j]
end

"""
    G_fast(tab::StableTable, x)

G(x) from the table, by linear interpolation in log x (0 below `xmin`, 1 above `xmax`).
"""
function G_fast(tab::StableTable, x::Float64)
    x <= 0 && return 0.0
    x >= tab.xmax && return 1.0
    x <= tab.xmin && return 0.0
    return _interp(log(x), tab.lx, tab.G)
end

"""
    H_fast(tab::StableTable, x)

`H_α(x)` from the table, by linear interpolation in log x, with the exact limit below `xmin` and the power tail
x^{−2α} / (2 Γ(1 − α)) above `xmax`.
"""
function H_fast(tab::StableTable, x::Float64)
    x <= tab.xmin && return tab.H0
    x >= tab.xmax && return tab.tailc * x^(-2 * tab.alpha)
    return _interp(log(x), tab.lx, tab.H)
end
