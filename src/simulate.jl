# simulate.jl — the simulators: memory, frailty and trend, switching risk, contagion (session 38)
# RO: generatorii din ctrw.py și impostors.py: modelul cu memorie și concurenții lui (fragilitate gamma, linie de bază
# Weibull), riscul care comută (MMPP cu două stări) și contagiunea (Hawkes cu nucleu exponențial), cu momentele închise.
# Aceleași legi ca în Python și R; numerele aleatoare diferă (alt generator).

"""
    tau_for_mean_events(alpha, m; lam0 = 1.0)

The follow-up τ for which a subject with x = 0 expects `m` events under the memory model:
E N(τ) = λ₀ τ^α / Γ(1 + α) = m.

# Examples
```jldoctest
julia> using Comes

julia> round(tau_for_mean_events(0.7, 3.0); digits = 4)
4.1895
```
"""
tau_for_mean_events(alpha::Real, m::Real; lam0::Real = 1.0) = (m * gamma(alpha + 1) / lam0)^(1 / alpha)

"""
    positive_stable(rng, alpha) -> Float64

One draw of the standard one-sided stable law with Laplace transform E e^{−uS} = e^{−u^α} (Kanter's representation,
0 < α < 1; α = 1 gives 1).
"""
function positive_stable(rng::Random.AbstractRNG, alpha::Real)
    alpha >= 1 && return 1.0
    U = π * rand(rng); W = Random.randexp(rng)
    (sin(alpha * U) / sin(U)^(1 / alpha)) * (sin((1 - alpha) * U) / W)^((1 - alpha) / alpha)
end

function _rand_poisson(rng, mean::Float64)                # by counting unit-rate arrivals: exact, O(mean)
    mean <= 0 && return 0
    k = 0; s = Random.randexp(rng)
    while s < mean
        k += 1; s += Random.randexp(rng)
    end
    k
end

_gamma_frailty(rng, n, theta) = theta > 0 ? [_rand_gamma(rng, 1 / theta) * theta for _ in 1:n] : ones(n)

_as_subject_matrix(X::AbstractVector) = reshape(Float64.(X), :, 1)
_as_subject_matrix(X::AbstractMatrix) = Matrix{Float64}(X)
_taus(taus::Real, n) = fill(Float64(taus), n)
_taus(taus::AbstractVector, n) = (length(taus) == n || throw(ArgumentError("taus: one value per subject")); Float64.(taus))

function _pack(events, X, taus, names)
    ids = Int[]; st = Float64[]; sp = Float64[]; ev = Bool[]; rowsub = Int[]
    for (i, T) in enumerate(events)
        prev = 0.0
        for t in T
            push!(ids, i); push!(st, prev); push!(sp, t); push!(ev, true); push!(rowsub, i); prev = t
        end
        push!(ids, i); push!(st, prev); push!(sp, taus[i]); push!(ev, false); push!(rowsub, i)
    end
    nm = names === nothing ? ["x$j" for j in 1:size(X, 2)] : String.(names)
    RecurrentData(ids, st, sp, ev, X[rowsub, :], nm)
end

"""
    simulate(X, beta, taus; rng = Random.default_rng(), alpha = 1.0, lam0 = 1.0, shape = 1.0, theta = 0.0, names = nothing)

Simulate a cohort from the memory model and its competitors. Subject i has operational intensity Zᵢ λ₀ e^{xᵢ'β} with a
Weibull operational baseline Λ₀(s) = λ₀ s^k (k = `shape`; 1 is constant), runs on its own memory clock E_α(t) of order
α (1: no memory) and has a gamma frailty Zᵢ of variance θ (0: none); it is followed on [0, τᵢ]. α = 1 with `shape ≠ 1`
is the Weibull trend competitor, α = 1 with θ > 0 the gamma-frailty competitor. The physical gaps are the operational
gaps passed through the stable subordinator: an increment s^{1/α} S, S from [`positive_stable`](@ref). The same law as
`comes.simulate` in Python and `simulate_events` in R, with other random numbers.

`X` has one row per subject (a vector for one covariate); `taus` is a number or one value per subject.

# Returns
A named tuple with `data` (a [`RecurrentData`](@ref) cohort, ready for the fits), `n_events` and `Z` per subject.

# Examples
```jldoctest
julia> using Comes, Random

julia> s = simulate(vcat(zeros(50), ones(50)), [log(2.0)], 5.0; rng = Xoshiro(1), alpha = 0.7);

julia> length(s.n_events), sum(s.n_events) == sum(s.data.event)
(100, true)
```
"""
function simulate(X, beta, taus; rng::Random.AbstractRNG = Random.default_rng(), alpha::Real = 1.0, lam0::Real = 1.0,
                  shape::Real = 1.0, theta::Real = 0.0, names = nothing, max_events::Int = 10_000)
    0 < alpha <= 1 || throw(ArgumentError("simulate: alpha must be in (0, 1]"))
    Xm = _as_subject_matrix(X); n = size(Xm, 1); τ = _taus(taus, n)
    Z = _gamma_frailty(rng, n, theta)
    lam = Z .* lam0 .* exp.(Xm * Float64.(beta))
    events = Vector{Vector{Float64}}(undef, n)
    for i in 1:n
        T = 0.0; G = 0.0; s_prev = 0.0; acc = Float64[]
        for _ in 1:max_events
            if shape == 1
                gap_op = Random.randexp(rng) / lam[i]
            else                                          # Λ₀(s) = λ s^k: unit arrivals mapped through Λ₀⁻¹
                G += Random.randexp(rng); s_new = (G / lam[i])^(1 / shape)
                gap_op = s_new - s_prev; s_prev = s_new
            end
            T += alpha >= 1 ? gap_op : gap_op^(1 / alpha) * positive_stable(rng, alpha)
            T > τ[i] && break
            push!(acc, T)
        end
        events[i] = acc
    end
    (data = _pack(events, Xm, τ, names), n_events = length.(events), Z = Z)
end

"""
    simulate_mmpp(X, beta, taus, lam_lo, lam_hi, mean_lo, mean_hi; rng = Random.default_rng(), theta = 0.0, names = nothing)

Simulate a cohort from the switching-risk model: a two-state Markov-modulated Poisson process with gamma frailty. Each
subject's state alternates between quiet and active, with exponential sojourns of means `mean_lo` and `mean_hi`,
starting from the stationary law (π_hi = mean_hi / (mean_lo + mean_hi)). Events are Poisson with rate Zᵢ e^{xᵢ'β} λ_s,
Zᵢ gamma with mean 1 and variance θ. The mean count is E Nᵢ(τ) = e^{xᵢ'β} λ̄ τ, λ̄ = π_lo λ_lo + π_hi λ_hi
([`mmpp_moments`](@ref)). This is the model fitted by [`fit_mmpp`](@ref).

# Returns
A named tuple with `data`, `n_events`, `Z` and `frac_hi` (each subject's share of follow-up in the active state).

# Examples
```jldoctest
julia> using Comes, Random

julia> s = simulate_mmpp(zeros(4000), [0.0], 60.0, 0.05, 0.5, 12.0, 3.0; rng = Xoshiro(1));

julia> m, v = mmpp_moments(60.0, 0.05, 0.5, 12.0, 3.0);

julia> abs(sum(s.n_events) / 4000 - m) < 0.15
true
```
"""
function simulate_mmpp(X, beta, taus, lam_lo::Real, lam_hi::Real, mean_lo::Real, mean_hi::Real;
                       rng::Random.AbstractRNG = Random.default_rng(), theta::Real = 0.0, names = nothing)
    Xm = _as_subject_matrix(X); n = size(Xm, 1); τ = _taus(taus, n)
    Z = _gamma_frailty(rng, n, theta)
    mult = Z .* exp.(Xm * Float64.(beta))
    pi_hi = mean_hi / (mean_lo + mean_hi)
    events = Vector{Vector{Float64}}(undef, n); frac_hi = zeros(n)
    for i in 1:n
        t = 0.0; hi = rand(rng) < pi_hi; acc = Float64[]; th = 0.0
        while t < τ[i]
            e = min(t + Random.randexp(rng) * (hi ? mean_hi : mean_lo), τ[i])
            rate = mult[i] * (hi ? lam_hi : lam_lo)
            hi && (th += e - t)
            if rate > 0                                   # a Poisson process on (t, e]: exponential arrivals
                u = t + Random.randexp(rng) / rate
                while u < e
                    push!(acc, u); u += Random.randexp(rng) / rate
                end
            end
            t = e; hi = !hi
        end
        events[i] = acc; frac_hi[i] = th / τ[i]
    end
    (data = _pack(events, Xm, τ, names), n_events = length.(events), Z = Z, frac_hi = frac_hi)
end

"""
    mmpp_moments(t, lam_lo, lam_hi, mean_lo, mean_hi) -> (mean, var)

Mean and variance of the count N(t) of the stationary two-state Markov-modulated Poisson process without frailty:
E N = λ̄ t and Var N = λ̄ t + 2σ²_λ [t/q − (1 − e^{−qt})/q²], with q = 1/mean_lo + 1/mean_hi and
σ²_λ = π_lo π_hi (λ_hi − λ_lo)².
"""
function mmpp_moments(t, lam_lo, lam_hi, mean_lo, mean_hi)
    pi_hi = mean_hi / (mean_lo + mean_hi); pi_lo = 1 - pi_hi
    lb = pi_lo * lam_lo + pi_hi * lam_hi; q = 1 / mean_lo + 1 / mean_hi; s2 = pi_lo * pi_hi * (lam_hi - lam_lo)^2
    return lb .* t, lb .* t .+ 2s2 .* (t ./ q .- (1 .- exp.(-q .* t)) ./ q^2)
end

"""
    simulate_hawkes(X, beta, taus, mu, eta, omega; rng = Random.default_rng(), theta = 0.0, names = nothing, method = :branching)

Simulate a cohort from the contagion model: a self-exciting (Hawkes) process with an exponential kernel. Subject i's
intensity is λᵢ(t) = Zᵢ e^{xᵢ'β} μ + Σ_{tⱼ < t} η ω e^{−ω (t − tⱼ)}: a background rate scaled by the covariates and a gamma
frailty Zᵢ (mean 1, variance θ), plus a decaying boost after each of the subject's own events. Each event triggers on
average η further events (the branching ratio, η < 1), at delays with mean 1/ω. The process starts with no history at
time 0; its mean count is proportional to e^{xᵢ'β} ([`hawkes_moments`](@ref)). `method = :branching` uses the cluster
(immigrant–offspring) representation, `:ogata` Ogata's thinning; both draw from the same law.

# Returns
A named tuple with `data`, `n_events` and `Z`.

# Examples
```jldoctest
julia> using Comes, Random

julia> s = simulate_hawkes(zeros(2000), [0.0], 60.0, 0.05, 0.6, 1 / 3; rng = Xoshiro(1));

julia> m, v = hawkes_moments(60.0, 0.05, 0.6, 1 / 3);

julia> round(m; digits = 2), abs(sum(s.n_events) / 2000 - m) < 0.4
(6.94, true)
```
"""
function simulate_hawkes(X, beta, taus, mu::Real, eta::Real, omega::Real; rng::Random.AbstractRNG = Random.default_rng(),
                         theta::Real = 0.0, names = nothing, method::Symbol = :branching)
    0 <= eta < 1 || throw(ArgumentError("simulate_hawkes: the branching ratio eta must be in [0, 1)"))
    method in (:branching, :ogata) || throw(ArgumentError("simulate_hawkes: unknown method $method"))
    Xm = _as_subject_matrix(X); n = size(Xm, 1); τ = _taus(taus, n)
    Z = _gamma_frailty(rng, n, theta)
    nu = Z .* exp.(Xm * Float64.(beta)) .* mu
    events = Vector{Vector{Float64}}(undef, n)
    for i in 1:n
        if method == :branching
            gen = Float64[]                               # immigrants: a Poisson process of rate νᵢ on [0, τᵢ]
            if nu[i] > 0
                u = Random.randexp(rng) / nu[i]
                while u < τ[i]
                    push!(gen, u); u += Random.randexp(rng) / nu[i]
                end
            end
            acc = copy(gen)
            while !isempty(gen)
                kids = Float64[]
                for g in gen, _ in 1:_rand_poisson(rng, Float64(eta))
                    c = g + Random.randexp(rng) / omega
                    c < τ[i] && push!(kids, c)
                end
                append!(acc, kids); gen = kids
            end
            events[i] = sort!(acc)
        else
            t = 0.0; S = 0.0; acc = Float64[]             # S = the boost at time t
            while true
                bound = nu[i] + S
                bound <= 0 && break
                w = Random.randexp(rng) / bound; t += w
                t >= τ[i] && break
                S *= exp(-omega * w)
                if rand(rng) * bound <= nu[i] + S
                    push!(acc, t); S += eta * omega
                end
            end
            events[i] = acc
        end
    end
    (data = _pack(events, Xm, τ, names), n_events = length.(events), Z = Z)
end

"""
    hawkes_moments(t, mu, eta, omega; theta = 0.0) -> (mean, var)

Mean and variance of the count N(t) of the exponential-kernel Hawkes process started empty at time 0. The mean is
μ m(t), m(t) = t/(1 − η) − η (1 − e^{−(1−η) ω t}) / ((1 − η)² ω); the variance comes from the exact linear differential
equations of the moments of (N, λ), solved by a matrix exponential, and with a gamma frailty of variance θ on the
background rate it is v(t) + θ (μ m(t))². For large t, v(t) / E N(t) tends to 1/(1 − η)². `t` is a number or a vector.

# Examples
```jldoctest
julia> using Comes

julia> m, v = hawkes_moments(60.0, 0.05, 0.6, 1 / 3);

julia> round(m; digits = 3), round(v; digits = 2)
(6.938, 37.4)
```
"""
function hawkes_moments(t, mu, eta, omega; theta = 0.0)
    k = (1 - eta) * omega
    mean = mu .* (t ./ (1 - eta) .- eta .* (1 .- exp.(-k .* t)) ./ ((1 - eta)^2 * omega))
    A = zeros(6, 6)                                       # y = (E λ, E N, E λ², E Nλ, E N², 1)
    A[1, 1] = -k; A[1, 6] = omega * mu
    A[2, 1] = 1.0
    A[3, 3] = -2k; A[3, 1] = 2omega * mu + (eta * omega)^2
    A[4, 4] = -k; A[4, 2] = omega * mu; A[4, 3] = 1.0; A[4, 1] = eta * omega
    A[5, 4] = 2.0; A[5, 1] = 1.0
    y0 = [mu, 0.0, mu^2, 0.0, 0.0, 1.0]
    v(s) = (y = exp(A .* s) * y0; y[5] - y[2]^2)
    var = t isa Number ? v(t) : v.(t)
    return mean, var .+ theta .* mean .^ 2
end
