# ag.jl — Andersen–Gill and the Cox model for the first event (session 33)
# RO: port din ag.py: verosimilitatea parțială Breslow pe rânduri (start, stop], Newton–Raphson, varianța model și cea
# robustă Lin–Wei (sandwich pe reziduurile de scor adunate pe subiect); reproduce survival::coxph(..., ties = "breslow").

"""
    ag_fit(start, stop, event, X, cluster; max_iter = 60, tol = 1e-10)

The Andersen–Gill model: the Cox partial likelihood on counting-process rows `(start, stop]` with Breslow ties,
maximized by Newton–Raphson, with the model-based and the robust (Lin–Wei, clustered on `cluster`) standard errors. It
reproduces `survival::coxph(Surv(start, stop, event) ~ X + cluster(id), ties = "breslow")` of R. Under memory it
estimates a different quantity than β of the memory model.

Returns `beta`, `se_model`, `se_robust`, `loglik`, `n_events`, `n_clusters`, `converged`.

# Examples
```jldoctest
julia> using Comes

julia> d = example_cohort(); a = ag_fit(d.start, d.stop, d.event, d.X, d.id);

julia> round.(a.beta; digits = 3), round.(a.se_robust; digits = 3)
([0.808, -0.241], [0.121, 0.067])
```
"""
function ag_fit(start::AbstractVector, stop::AbstractVector, event::AbstractVector, X::AbstractMatrix, cluster::AbstractVector;
                max_iter::Int = 60, tol::Float64 = 1e-10)
    start = Float64.(start); stop = Float64.(stop); ev = Bool.(event .!= 0); X = Matrix{Float64}(X)
    n, p = size(X)
    evr = findall(ev); t_ev = stop[evr]; m = length(evr)
    Rk = [findall(k -> start[k] < t && t <= stop[k], 1:n) for t in t_ev]     # the rows at risk at each event
    beta = zeros(p); converged = false
    function parts(beta)
        w = exp.(X * beta); U = zeros(p); I = zeros(p, p); S0 = zeros(m); xbar = zeros(m, p)
        for j in 1:m
            r = Rk[j]; s0 = sum(view(w, r)); s1 = vec(sum(view(X, r, :) .* view(w, r); dims = 1))
            xb = s1 ./ s0; S0[j] = s0; xbar[j, :] = xb
            S2 = (view(X, r, :) .* view(w, r))' * view(X, r, :)
            U .+= X[evr[j], :] .- xb
            I .+= S2 ./ s0 .- xb * xb'
        end
        w, U, I, S0, xbar
    end
    for _ in 1:max_iter
        _, U, I, _, _ = parts(beta)
        step = I \ U; beta .+= step
        if maximum(abs.(step)) < tol
            converged = true; break
        end
    end
    w, _, I, S0, xbar = parts(beta)
    Iinv = inv(I)
    loglik = sum(X[evr, :] * beta) - sum(log.(S0))
    W = zeros(n, p)                                               # score residuals per row (Lin and Wei 1989)
    for j in 1:m
        W[evr[j], :] .+= X[evr[j], :] .- xbar[j, :]
        for k in Rk[j]
            W[k, :] .-= w[k] .* (X[k, :] .- xbar[j, :]) ./ S0[j]
        end
    end
    ids = sort(unique(cluster)); pos = Dict(v => i for (i, v) in enumerate(ids)); Wc = zeros(length(ids), p)
    for k in 1:n
        Wc[pos[cluster[k]], :] .+= W[k, :]
    end
    V = Iinv * (Wc' * Wc) * Iinv
    return (beta = beta, se_model = sqrt.(diag(Iinv)), se_robust = sqrt.(diag(V)), loglik = loglik, n_events = m,
            n_clusters = length(ids), converged = converged)
end

"""
    first_event_fit(d::RecurrentData)

The Cox model for the time to the first event with all covariates: each subject is followed to the end of its first row
(the first event or the censoring). Returns the [`ag_fit`](@ref) fields and `n_events`, or `nothing` when there is no
information (no event, or a covariate constant among the events).
"""
function first_event_fit(d::RecurrentData)
    first = vcat(true, d.id[2:end] .!= d.id[1:end-1])
    X = d.X[first, :]; t1 = d.stop[first]; e1 = d.event[first]
    (sum(e1) == 0 || any(length(unique(X[e1, j])) < 2 for j in 1:size(X, 2))) && return nothing
    f = try
        ag_fit(zeros(length(t1)), t1, e1, X, d.id[first])
    catch e
        e isa LinearAlgebra.SingularException || e isa LinearAlgebra.PosDefException || rethrow()
        return nothing
    end
    merge(f, (n_events = sum(e1),))
end
