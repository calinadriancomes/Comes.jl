# analysis.jl — the analysis protocol as one function (session 33)
# RO: port din analysis.py (ca sesiunea 30 în R): descrierea, diagnosticele fără model (ρ, τ_s, coada), cele trei modele
# și turneul, modelul combinat (verdictul cu patru modele), testul de grosiere și grila efectivă, concurentul MMPP
# (verdictul cu cinci modele), AG și Cox pe primul eveniment, avertismentele (textele englezești ale pachetului Python),
# bootstrapul parametric al lui α = 1 | θ și raportul (în engleză).

const Z95 = 1.959963984540054
const DECISIONS = Dict("memory" => "memory", "heterogeneity" => "heterogeneity", "trend" => "trend",
                       "poisson" => "Poisson (Cox true)", "no_memory" => "no memory, undecided between heterogeneity and trend",
                       "memory_heterogeneity" => "memory + heterogeneity",
                       "undecided" => "departure from Poisson, undecided between memory and heterogeneity",
                       "memory_or_trend" => "memory (+ heterogeneity) or trend, undecided",
                       "switching" => "switching risk (MMPP + gamma)", "memory_or_switching" => "memory or switching risk, undecided")
const MODEL4 = Dict("memory" => "memory", "heterogeneity" => "gamma", "memory_heterogeneity" => "combined",
                    "trend" => "nhpp", "memory_or_trend" => "combined")
const MEMORY_CLAIMS = ("memory", "memory_heterogeneity", "memory_or_trend")

"""
    CODES_0_3

The verdict and model codes of version 0.3.0 (Romanian, as in the Python package) mapped to the codes from 0.4.0, which
are English and the same in the Julia, Python and R packages: `"memory"`, `"heterogeneity"`, `"trend"`, `"poisson"`,
`"no_memory"`, `"memory_heterogeneity"`, `"undecided"`, `"memory_or_trend"`, `"switching"`, `"memory_or_switching"`,
and the models `"memory"`, `"gamma"`, `"combined"`, `"nhpp"`, `"mmpp"`. Use it to read results saved with 0.3.0.

```jldoctest
julia> using Comes

julia> CODES_0_3["memorie_sau_comutare"]
"memory_or_switching"
```
"""
const CODES_0_3 = Dict("memorie" => "memory", "eterogenitate" => "heterogeneity", "tendinta" => "trend",
                       "poisson" => "poisson", "fara_memorie" => "no_memory", "memorie_eterogenitate" => "memory_heterogeneity",
                       "nedecis" => "undecided", "memorie_sau_tendinta" => "memory_or_trend", "comutare" => "switching",
                       "memorie_sau_comutare" => "memory_or_switching", "combinat" => "combined", "gamma" => "gamma",
                       "nhpp" => "nhpp", "mmpp" => "mmpp")

# ---------------------------------------------------------------------------------------------------------------
# The decisions
# ---------------------------------------------------------------------------------------------------------------
"""
    tournament(p_mem, p_het, p_trend, v_mg, v_mn, v_gn) -> String

The three-model tournament: memory only if a test is significant and the memory model beats both competitors in Vuong
tests (V > 1.96); otherwise heterogeneity or trend by their Vuong comparison. Returns a decision code (see [`analyze`](@ref)).
"""
function tournament(p_mem, p_het, p_trend, v_mg, v_mn, v_gn)
    (p_mem < 0.05 || p_het < 0.05 || p_trend < 0.05) || return "poisson"
    v_mg > Z95 && v_mn > Z95 && return "memory"
    v_gn > Z95 && return "heterogeneity"
    v_gn < -Z95 && return "trend"
    return "no_memory"
end

"""
    verdict4(p_alpha_given_theta, p_theta_given_alpha, p_joint, p_trend, v_combined_vs_trend) -> String

The four-model verdict with the combined model: the two conditional tests give the base verdict (both reject: memory +
heterogeneity); a significant trend that beats the combined model wins; a significant trend that is not beaten blocks any
memory claim.
"""
function verdict4(p_alpha_given_theta, p_theta_given_alpha, p_joint, p_trend, v_combined_vs_trend)
    trend = p_trend < 0.05
    trend && v_combined_vs_trend < -Z95 && return "trend"
    a = p_alpha_given_theta < 0.05; t = p_theta_given_alpha < 0.05
    base = a && t ? "memory_heterogeneity" : a ? "memory" : t ? "heterogeneity" : (p_joint >= 0.05 ? "poisson" : "undecided")
    if trend && v_combined_vs_trend <= Z95
        return Dict("memory" => "memory_or_trend", "memory_heterogeneity" => "memory_or_trend",
                    "heterogeneity" => "no_memory", "poisson" => "trend", "undecided" => "undecided")[base]
    end
    return base
end

"""
    verdict_switching(base, v_memory_vs_mmpp) -> String

The five-model verdict: only a verdict that claims memory can change; the switching model beating the memory (or
combined) model in a Vuong test (V < −1.96) gives switching risk, an undecided test blocks the memory claim.
"""
function verdict_switching(base, v_memory_vs_mmpp)
    base in MEMORY_CLAIMS || return base
    v_memory_vs_mmpp < -Z95 && return "switching"
    v_memory_vs_mmpp <= Z95 && base != "memory_or_trend" && return "memory_or_switching"
    return base
end

function _decide(fm, fg, fn)
    v_mg = vuong(fm.ll_subject, fg.ll_subject); v_mn = vuong(fm.ll_subject, fn.ll_subject); v_gn = vuong(fg.ll_subject, fn.ll_subject)
    dec = tournament(fm.p_alpha_eq_1, fg.p_theta_eq_0, fn.p_k_eq_1, v_mg.V, v_mn.V, v_gn.V)
    chosen = dec == "memory" ? fm : dec == "trend" ? fn : fg
    return (decision = dec, V_mg = v_mg.V, V_mn = v_mn.V, V_gn = v_gn.V, p_mg = v_mg.p, p_mn = v_mn.p, p_gn = v_gn.p,
            coef = chosen.coef, se_coef = chosen.se_coef, se_coef_robust = chosen.se_coef_robust,
            model = dec == "memory" ? "memory" : dec == "trend" ? "nhpp" : "gamma")
end

# The three models on exact times (d) or on occupancy (o), the tournament, and with `combined` the combined model and
# the four-model verdict.
function _fit_three(d, o; combined::Bool = true)
    if o === nothing
        fm = fit_memory(d); fg = fit_frailty_gamma(d); fn = fit_nhpp_weibull(d)
    else
        fm = fit_rounded_ml(o); fg = fit_rounded_gamma(o); fn = fit_rounded_nhpp(o)
    end
    out = (memory = fm, gamma = fg, nhpp = fn, tournament = _decide(fm, fg, fn))
    combined || return out
    fc = o === nothing ? fit_combined(d; start = out) : fit_combined(o; start = out)
    v = vuong(fc.ll_subject, fn.ll_subject)
    dec = verdict4(fc.p_alpha_eq_1, fc.p_theta_eq_0, fc.p_joint, fn.p_k_eq_1, v.V)
    m4 = get(MODEL4, dec, "gamma")
    chosen = m4 == "memory" ? fm : m4 == "combined" ? fc : m4 == "nhpp" ? fn : fg
    return merge(out, (combined = fc, V_cn = v.V, p_cn = v.p, verdict4 = dec, coef4 = chosen.coef,
                       se_coef4_robust = chosen.se_coef_robust, model4 = m4))
end

function _fit_switching(d, block, combined, o)
    fs = o === nothing ? fit_mmpp(d; start = block.gamma) : fit_rounded_mmpp(o; start = block.gamma)
    v_m = vuong(block.memory.ll_subject, fs.ll_subject); v_n = vuong(block.nhpp.ll_subject, fs.ll_subject)
    if combined && haskey(block, :combined)
        v_c = vuong(block.combined.ll_subject, fs.ll_subject); base = block.verdict4; v_use = v_c.V
        coef = block.coef4; se = block.se_coef4_robust; model = block.model4
    else
        v_c = (V = NaN, p = NaN); base = block.tournament.decision; v_use = v_m.V
        coef = block.tournament.coef; se = block.tournament.se_coef_robust; model = block.tournament.model
    end
    dec = verdict_switching(base, v_use)
    dec == "switching" && ((coef, se, model) = (fs.coef, fs.se_coef_robust, "mmpp"))
    return (fit = fs, V_ms = v_m.V, p_ms = v_m.p, V_cs = v_c.V, p_cs = v_c.p, V_ns = v_n.V, p_ns = v_n.p, base = base,
            verdict5 = dec, coef5 = coef, se_coef5_robust = se, model5 = model, observation = o === nothing ? "exact" : "occupancy",
            grid = o === nothing ? NaN : o.Delta)
end

# ---------------------------------------------------------------------------------------------------------------
# Description and model-free diagnostics
# ---------------------------------------------------------------------------------------------------------------
# Per subject (sorted identifiers; rows in data order): the event times, the rows, and the clock at risk.
function _subject_rows(d::RecurrentData)
    ids = sort(unique(d.id)); pos = Dict(v => i for (i, v) in enumerate(ids))
    rows = [Int[] for _ in ids]
    for r in eachindex(d.id)
        push!(rows[pos[d.id[r]]], r)
    end
    map(rows) do r
        ev = d.event[r]; st = d.start[r]; sp = d.stop[r]; len = sp .- st; U = cumsum(len)
        (times = sp[ev], start = st, stop = sp, event = ev, finish = maximum(sp), gaps_risk = len, U_events = U[ev],
         U_end = isempty(U) ? 0.0 : U[end])
    end
end

"""Subject-level strata of the diagnostics: the first covariate if it is binary, otherwise a single stratum."""
function default_strata(d::RecurrentData)
    ids = sort(unique(d.id)); firstrow = [findfirst(==(v), d.id) for v in ids]
    x1 = d.X[firstrow, 1]
    all(v -> v == 0.0 || v == 1.0, x1) ? x1 : zeros(length(ids))
end

function _ranks(v)
    o = sortperm(v); r = zeros(length(v)); i = 1
    while i <= length(v)
        j = i
        while j < length(v) && v[o[j+1]] == v[o[i]]
            j += 1
        end
        r[o[i:j]] .= (i + j) / 2; i = j + 1
    end
    r
end

function _spearman(a, b)
    ra = _ranks(a); rb = _ranks(b); ma = sum(ra) / length(ra); mb = sum(rb) / length(rb)
    sum((ra .- ma) .* (rb .- mb)) / sqrt(sum((ra .- ma) .^ 2) * sum((rb .- mb) .^ 2))
end

function _weighted_spearman(pairs, h, key::Symbol)
    rhos = Float64[]; ns = Int[]
    for (a, b) in pairs
        if length(a) >= 10 && maximum(b) > minimum(b) && maximum(a) > minimum(a)
            push!(rhos, _spearman(a, b)); push!(ns, length(a))
        end
    end
    isempty(ns) && return NamedTuple{(key, :z, :n, :h)}((NaN, NaN, 0, h))
    r = sum(ns ./ sum(ns) .* rhos); n = sum(ns)
    NamedTuple{(key, :z, :n, :h)}((r, r * sqrt(max(n - 3, 1)), n, h))
end

"""
    persistence(d, h; strata = default_strata(d))

ρ: Spearman between the first gap T₁ and the second, censored at the horizon h, on the subjects with T₁ ≤ Uᵢ − h (U is
the clock at risk); 0 under a renewal process, > 0 under frailty. Stratified, the Spearman coefficients weighted by size;
z = ρ √(n − 3). Returns `(rho, z, n, h)`.
"""
function persistence(d::RecurrentData, h; strata = default_strata(d))
    subs = _subject_rows(d)
    pairs = map(sort(unique(strata))) do sv
        a = Float64[]; b = Float64[]
        for (s, lab) in zip(subs, strata)
            U = s.U_events
            if lab == sv && length(U) >= 1 && U[1] <= s.U_end - h
                push!(a, U[1]); push!(b, length(U) >= 2 ? min(U[2] - U[1], h) : h)
            end
        end
        (a, b)
    end
    _weighted_spearman(pairs, h, :rho)
end

"""
    stationarity(d, h; strata = default_strata(d))

τ_s: Spearman between the start of each gap at risk and its length censored at h, on the gaps starting before τᵢ − h;
0 under renewal, > 0 for a falling rate, < 0 for a rising one. Stratified. Returns `(tau_s, z, n, h)`.
"""
function stationarity(d::RecurrentData, h; strata = default_strata(d))
    subs = _subject_rows(d)
    pairs = map(sort(unique(strata))) do sv
        a = Float64[]; b = Float64[]
        for (s, lab) in zip(subs, strata)
            lab == sv || continue
            ok = s.start .<= s.finish - h
            append!(a, s.start[ok]); append!(b, min.(s.stop .- s.start, h)[ok])
        end
        (a, b)
    end
    _weighted_spearman(pairs, h, :tau_s)
end

"""The heavy-tail flag: max Nᵢ > 40 × max(median Nᵢ, 1) suggests an infinite mean. Returns `(flag, max_n, median_n)`."""
function tail_flag(d::RecurrentData)
    N = [length(s.times) for s in _subject_rows(d)]
    (flag = maximum(N) > 40 * max(_median(N), 1.0), max_n = maximum(N), median_n = _median(N))
end

function _quantile(v, q)                                          # numpy's default (linear) quantile
    s = sort(collect(Float64, v)); n = length(s); h = (n - 1) * q + 1; lo = floor(Int, h)
    lo >= n ? s[n] : s[lo] + (h - lo) * (s[lo+1] - s[lo])
end

"""
    describe_cohort(d; grid = nothing)

Subjects, events (their distribution per subject), the follow-up, the time at risk, the complete gaps (on the clock at
risk) and the recording step Δ against the median gap.
"""
function describe_cohort(d::RecurrentData; grid = nothing)
    subs = _subject_rows(d)
    N = [length(s.times) for s in subs]; fu = [s.finish for s in subs]; risk = [s.U_end for s in subs]
    gaps = reduce(vcat, [s.gaps_risk[s.event] for s in subs]; init = Float64[])
    med = isempty(gaps) ? NaN : _median(gaps)
    dist = Dict("0" => count(==(0), N), "1" => count(==(1), N), "2" => count(==(2), N), "3" => count(==(3), N), "4+" => count(>=(4), N))
    first_start = [s.start[1] for s in subs]
    contiguous = all(abs.(risk .- (fu .- first_start)) .<= 1e-8 .+ 1e-5 .* abs.(fu .- first_start))
    (n_subjects = length(subs), n_events = sum(N), events_per_subject = dist, max_events = maximum(N), fu_median = _median(fu),
     fu_min = minimum(fu), fu_max = maximum(fu), risk_total = sum(risk), contiguous = contiguous, gap_median = med,
     gap_q1 = isempty(gaps) ? NaN : _quantile(gaps, 0.25), gap_q3 = isempty(gaps) ? NaN : _quantile(gaps, 0.75),
     gap_min = isempty(gaps) ? NaN : minimum(gaps), delta = grid, delta_ratio = grid === nothing || grid == 0 ? 0.0 : grid / med)
end

"""
    coarsening_test(f_fine, f_coarse)

The Hausman-type coarsening test of the effective resolution, from the memory fits of two occupancy analyses (the
coarser grid a multiple of the finer): z = (α̂_coarse − α̂_fine)/√(SE²_coarse − SE²_fine), ≈ N(0, 1) at the correct
resolution; z < −1.96 (α̂ falling on coarsening, the direction of the dating error) rejects the finer grid.
"""
function coarsening_test(f_fine, f_coarse)
    a1 = f_fine.memory.alpha; s1 = f_fine.memory.se_alpha; a2 = f_coarse.memory.alpha; s2 = f_coarse.memory.se_alpha
    ok = f_fine.memory.interior && f_coarse.memory.interior && isfinite(s1) && isfinite(s2)
    vd = ok ? s2^2 - s1^2 : NaN
    z = ok && vd > 0 ? (a2 - a1) / sqrt(vd) : NaN
    (alpha_fine = a1, se_fine = s1, alpha_coarse = a2, se_coarse = s2, z = z)
end

# ---------------------------------------------------------------------------------------------------------------
# The protocol
# ---------------------------------------------------------------------------------------------------------------
_g(x) = @sprintf("%g", x)

"""
    analyze(d::RecurrentData; name = "", unit = "", grid = nothing, use_occupancy = nothing, strata = nothing,
            strata_label = nothing, h = nothing, treatment = 1, occ_threshold = 0.05, extra_grids = Float64[],
            choose_grid = true, combined = true, mmpp = false, flexible = false, bootstrap = 0, bootstrap_seed = 20261017)

The analysis protocol: describe the data, fit the competing models and decide between them. Model-free diagnostics
([`persistence`](@ref) ρ, [`stationarity`](@ref) τ_s, [`tail_flag`](@ref)); then, on the same observation, the memory
model ([`fit_memory`](@ref)), the gamma frailty model ([`fit_frailty_gamma`](@ref)), the Weibull trend model
([`fit_nhpp_weibull`](@ref)) and, by default, the combined memory + frailty model ([`fit_combined`](@ref)). Memory is
declared only when its test is significant and the memory model beats both competitors in Vuong tests ([`tournament`](@ref));
the combined model refines this into a four-model verdict ([`verdict4`](@ref)), and with `mmpp` the switching-risk
competitor ([`fit_mmpp`](@ref)) gives the five-model verdict ([`verdict_switching`](@ref)). When the times were recorded
on a grid `grid` not negligible against the gaps (Δ at least `occ_threshold` times the median gap), the primary analysis
uses the exact occupancy likelihood, and the [`coarsening_test`](@ref) chooses the effective resolution among `grid` and
its multiples `extra_grids`. Andersen–Gill and the Cox model for the first event ([`ag_fit`](@ref),
[`first_event_fit`](@ref)) are reported alongside. With `bootstrap = B > 0`, a parametric-bootstrap p-value for α = 1
given θ ([`bootstrap_alpha_given_theta`](@ref)) and the verdict recomputed with it. With `flexible` (exact times only),
the memory model with a flexible operational baseline ([`fit_memcox`](@ref), K = 4) is fitted as well, with the
baseline-constancy test. It reproduces `analyze` of the Python and R packages.

# Returns
A named tuple with `desc`, `diag`, `exact` (the fits on the recorded times: `memory`, `gamma`, `nhpp`, `tournament` and,
with `combined`, `combined`, `V_cn`, `verdict4`, `coef4`, `se_coef4_robust`, `model4`), `occupancy` and `grids` (the same
on the occupancy data), `coarsening`, `effective` (index of the primary grid, 0-based as in Python, or `nothing`),
`primary` (`"exact"` or `"occupancy"`), `ag`, `first_event`, `verdict4`, `mmpp` and `verdict5` (with `mmpp`), `flexible`
(with `flexible` on exact times, otherwise `nothing`), `bootstrap` (when requested), `warnings` (English) and the inputs. Decisions have the codes of the Python and R packages: `"memory"`
(memory), `"heterogeneity"` (heterogeneity), `"trend"` (trend), `"poisson"`, `"no_memory"` (no memory, undecided
between heterogeneity and trend), `"memory_heterogeneity"` (memory + heterogeneity), `"undecided"` (departure from Poisson,
undecided), `"memory_or_trend"` (memory or trend, undecided), `"switching"` (switching risk) and
`"memory_or_switching"` (memory or switching risk, undecided); [`report`](@ref) writes them in words. Version 0.3.0 used Romanian codes:
see [`CODES_0_3`](@ref).

# Examples
```julia
julia> r = analyze(read_cohort_csv("bladder.csv"); name = "bladder", unit = "months", grid = 1.0, extra_grids = [3.0, 6.0], mmpp = true);

julia> r.primary, r.effective, r.verdict4, r.verdict5
("occupancy", 1, "memory_heterogeneity", "memory_or_switching")

julia> print(report(r))
```
"""
function analyze(d::RecurrentData; name::AbstractString = "", unit::AbstractString = "", grid = nothing, use_occupancy = nothing,
                 strata = nothing, strata_label = nothing, h = nothing, treatment::Int = 1, occ_threshold::Float64 = 0.05,
                 extra_grids = Float64[], choose_grid::Bool = true, combined::Bool = true, mmpp::Bool = false,
                 flexible::Bool = false, bootstrap::Int = 0, bootstrap_seed::Int = 20261017)
    names = d.names
    desc = describe_cohort(d; grid = grid)
    use_occ = use_occupancy === nothing ? (grid !== nothing && grid > 0 && desc.delta_ratio >= occ_threshold) : Bool(use_occupancy)
    h = h === nothing ? 0.5 * desc.fu_median : Float64(h)
    strata_v = strata === nothing ? default_strata(d) : collect(strata)
    binary = all(v -> v == 0 || v == 1, strata_v) && maximum(strata_v) > minimum(strata_v)
    diag_ = (persistence = persistence(d, h; strata = strata_v), stationarity = stationarity(d, h; strata = strata_v),
             tail = tail_flag(d), h = h, strata_label = strata_label !== nothing ? strata_label : binary ? names[1] : "—")
    exact = _fit_three(d, nothing; combined = combined)
    grids = Any[]; coarse = Any[]; eff = nothing
    if grid !== nothing && use_occ
        for gstep in vcat(Float64(grid), sort(Float64.(collect(extra_grids))))
            o = occupancy_from_cohort(d; Delta = gstep)
            r = _fit_three(nothing, o; combined = combined)
            push!(grids, merge(r, (grid = gstep, recorded_cells = sum(o.m), delta_ratio = gstep / desc.gap_median)))
        end
        for j in 1:length(grids)-1
            c = coarsening_test(grids[j], grids[j+1])
            push!(coarse, merge(c, (grid_fine = grids[j].grid, grid_coarse = grids[j+1].grid)))
        end
        eff = 0
        if choose_grid                                            # one-sided: α̂ falling on coarsening = the dating error
            for (j, c) in enumerate(coarse)
                isfinite(c.z) && c.z < -Z95 ? (eff = j) : break
            end
        end
    end
    occ_res = isempty(grids) ? nothing : grids[eff+1]
    primary = use_occ ? occ_res : exact
    ag = ag_fit(d.start, d.stop, d.event, d.X, d.id)
    fe = first_event_fit(d)
    flex = flexible && !use_occ ? fit_memcox(d; K = 4, start = exact.memory) : nothing
    warn = String[]
    tr = primary.tournament
    diag_.tail.flag && push!(warn, "Heavy-tailed event counts (max N > 40 × median): possibly infinite mean — the AG β has no well-defined target.")
    if grid !== nothing && !use_occ && desc.delta_ratio > 0.02
        push!(warn, "Recording step Δ = $(_g(grid)) is $(@sprintf("%.0f", 100 * desc.delta_ratio))% of the median gap: exact-time results may be slightly biased.")
    end
    if eff !== nothing && eff > 0
        c = coarse[eff]
        push!(warn, "The coarsening test rejects the recorded resolution (α̂ $(@sprintf("%.3f", c.alpha_fine)) at Δ = $(_g(c.grid_fine)) vs " *
                    "$(@sprintf("%.3f", c.alpha_coarse)) at Δ = $(_g(c.grid_coarse)), z = $(@sprintf("%+.1f", c.z))): the effective resolution is " *
                    "coarser (e.g. periodic visits); the primary analysis uses Δ = $(_g(grids[eff+1].grid)).")
        if eff == length(grids) - 1 && !isempty(coarse) && isfinite(coarse[end].z) && coarse[end].z < -Z95
            push!(warn, "The test also rejects the coarsest pair of grids: the effective resolution may be coarser still.")
        end
    end
    any(c -> isfinite(c.z) && c.z > Z95, coarse) &&
        push!(warn, "α̂ rises significantly on coarsening (z > 1.96): the signature of heterogeneity in the memory model (sim09, B05), not of the resolution.")
    dr = occ_res !== nothing ? occ_res.delta_ratio : desc.delta_ratio
    dr > 2.0 && push!(warn, "Very coarse grid (Δ > 2 × median gap): α is weakly identified (sim09: SD about twice as large).")
    desc.n_events < 50 && push!(warn, "Only $(desc.n_events) events: model tests have low power; a 'Poisson' verdict may only mean lack of information.")
    rho = diag_.persistence
    if tr.decision == "memory" && isfinite(rho.z) && rho.z > Z95 && !combined
        push!(warn, "Memory wins the tournament, but a significant ρ > 0 also points to heterogeneity: run the protocol with the combined model (combined=True).")
    end
    tr.decision == "no_memory" &&
        push!(warn, "The tournament rules out memory but cannot choose between heterogeneity and trend; the reported β is the gamma model's.")
    if combined && haskey(primary, :verdict4)
        fc = primary.combined
        if primary.verdict4 != tr.decision
            push!(warn, "The combined-model verdict ($(DECISIONS[primary.verdict4])) differs from the three-model tournament's " *
                        "($(DECISIONS[tr.decision])); conditional tests: α = 1 | θ free p = $(@sprintf("%.3f", fc.p_alpha_eq_1)), " *
                        "θ = 0 | α free p = $(@sprintf("%.3f", fc.p_theta_eq_0)).")
        end
        if isfinite(fc.quad_check) && abs(fc.quad_check) > 1e-4
            push!(warn, "Combined-model quadrature check: Δ log L = $(@sprintf("%.1e", fc.quad_check)) with doubled windows (expected < 1e-6).")
        end
    end
    j = treatment
    b_proc, s_proc = combined && haskey(primary, :coef4) ? (primary.coef4[j], primary.se_coef4_robust[j]) : (tr.coef[j], tr.se_coef_robust[j])
    b_ag = ag.beta[j]
    if isfinite(s_proc) && abs(b_ag - b_proc) > s_proc
        push!(warn, "AG ($(@sprintf("%+.3f", b_ag))) differs from the procedure's β ($(@sprintf("%+.3f", b_proc))) by more than one robust standard error.")
    end
    sw = nothing
    if mmpp
        sw = use_occ ? _fit_switching(d, occ_res, combined, occupancy_from_cohort(d; Delta = occ_res.grid)) :
                       _fit_switching(d, exact, combined, nothing)
        if sw.verdict5 != sw.base
            push!(warn, "The MMPP + gamma competitor changes the verdict: $(DECISIONS[sw.base]) → $(DECISIONS[sw.verdict5]) " *
                        "(Vuong memory / MMPP V = $(@sprintf("%+.2f", combined ? sw.V_cs : sw.V_ms))).")
        end
    end
    boot = nothing
    if bootstrap > 0 && combined && haskey(primary, :combined)
        fc = primary.combined
        boot = try
            b = bootstrap_alpha_given_theta(d, primary.gamma, fc.lrt_alpha; B = bootstrap, grid = grid,
                                            delta = use_occ ? primary.grid : nothing, seed = bootstrap_seed)
            v4 = verdict4(b.p, fc.p_theta_eq_0, fc.p_joint, primary.nhpp.p_k_eq_1, primary.V_cn)
            if (b.p < 0.05) != (fc.p_alpha_eq_1 < 0.05)
                push!(warn, "The bootstrap p for α = 1 | θ ($(@sprintf("%.3f", b.p)), B = $(b.B)) and the asymptotic one " *
                            "($(@sprintf("%.3f", fc.p_alpha_eq_1))) fall on either side of 0.05: the bootstrap verdict is '$(DECISIONS[v4])'.")
            end
            merge(b, (verdict4 = v4,))
        catch e
            e isa ArgumentError || rethrow()
            (error = sprint(showerror, e),)
        end
    end
    return (name = name, unit = unit, names = names, treatment = treatment, desc = desc, diag = diag_, exact = exact,
            occupancy = occ_res, grids = grids, coarsening = coarse, effective = eff, primary = use_occ ? "occupancy" : "exact",
            ag = ag, first_event = fe, warnings = warn, combined = combined, verdict4 = combined ? primary.verdict4 : nothing,
            mmpp = sw, verdict5 = sw === nothing ? nothing : sw.verdict5, flexible = flex, bootstrap = boot)
end

# ---------------------------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------------------------
_fn(x, nd = 3; signed = false) = (x === nothing || !isfinite(x)) ? "—" : Printf.format(Printf.Format(signed ? "%+.$(nd)f" : "%.$(nd)f"), x)
_fp(p) = (p === nothing || !isfinite(p)) ? "—" : p < 0.001 ? "< 0.001" : _fn(p, 3)

"""
    report(res) -> String

The report of an [`analyze`](@ref) result as Markdown text (English): the data, the model-free diagnostics, the three
models and the tournament on each observation, the coarsening test, the combined model, the switching-risk competitor,
the covariate effects of every model (with Andersen–Gill and first-event Cox) and the warnings.
"""
function report(res)
    L = String[]; u = res.unit; dsc = res.desc; dg = res.diag
    prim = res.primary == "occupancy" ? res.occupancy : res.exact; tr = prim.tournament
    push!(L, "## $(res.name)\n", "### The data\n", "| quantity | value |\n|---|---|",
          "| subjects | $(dsc.n_subjects) |", "| events | $(dsc.n_events) (max $(dsc.max_events) per subject) |")
    ds = dsc.events_per_subject
    push!(L, "| subjects with 0 / 1 / 2 / 3 / ≥ 4 events | $(ds["0"]) / $(ds["1"]) / $(ds["2"]) / $(ds["3"]) / $(ds["4+"]) |",
          "| follow-up, median (min–max) | $(_fn(dsc.fu_median, 1)) ($(_fn(dsc.fu_min, 0))–$(_fn(dsc.fu_max, 0))) $u |",
          "| gap between events, median [Q1, Q3] | $(_fn(dsc.gap_median, 1)) [$(_fn(dsc.gap_q1, 1)), $(_fn(dsc.gap_q3, 1))] $u |")
    dsc.delta !== nothing && push!(L, "| recording step Δ / median gap ($u) | $(_g(dsc.delta)) / $(_fn(dsc.gap_median, 1)) = $(_fn(dsc.delta_ratio, 2)) |")
    push!(L, "| primary analysis | $(res.primary == "occupancy" ? "cell-occupancy likelihood" : "exact times") |\n")
    pr = dg.persistence; st = dg.stationarity; tl = dg.tail
    push!(L, "### Model-free diagnostics\n", "| statistic | value | z | n | reading |\n|---|---|---|---|---|",
          "| ρ (persistence, h = $(_fn(dg.h, 1)) $u) | $(_fn(pr.rho, 3; signed = true)) | $(_fn(pr.z, 2; signed = true)) | $(pr.n) | > 0: heterogeneity; 0: renewal |",
          "| τ_s (stationarity) | $(_fn(st.tau_s, 3; signed = true)) | $(_fn(st.z, 2; signed = true)) | $(st.n) | > 0: rate falls; < 0: rises |",
          "| tail flag (max N / median N) | $(tl.max_n) / $(_fn(tl.median_n, 0)) | | | $(tl.flag ? "yes" : "no") |\n",
          "Stratified by: $(dg.strata_label).\n")
    blocks = Any[("exact (recorded times)", res.exact)]
    res.occupancy !== nothing && push!(blocks, ("occupancy, Δ = $(_g(res.occupancy.grid)) $u", res.occupancy))
    push!(L, "### The three models and the tournament\n", "| model | shape parameter | test (boundary) | log L |\n|---|---|---|---|")
    for (tag, b) in blocks
        t = b.tournament
        push!(L, "| memory — $tag | α̂ = $(_fn(b.memory.alpha)) (SE $(_fn(b.memory.se_alpha))) | α = 1: p $(_fp(b.memory.p_alpha_eq_1)) | $(_fn(b.memory.loglik, 1)) |",
              "| heterogeneity — $tag | θ̂ = $(_fn(b.gamma.theta)) | θ = 0: p $(_fp(b.gamma.p_theta_eq_0)) | $(_fn(b.gamma.loglik, 1)) |",
              "| trend — $tag | k̂ = $(_fn(b.nhpp.k)) | k = 1: p $(_fp(b.nhpp.p_k_eq_1)) | $(_fn(b.nhpp.loglik, 1)) |",
              "| Vuong — $tag | mem./gamma V = $(_fn(t.V_mg, 2; signed = true)); mem./trend V = $(_fn(t.V_mn, 2; signed = true)); gamma/trend V = $(_fn(t.V_gn, 2; signed = true)) | **$(DECISIONS[t.decision])** | |")
    end
    if length(res.grids) > 1
        push!(L, "", "#### The effective resolution: the coarsening test\n",
              "| Δ ($u) | Δ / median | occupied cells | α̂ (SE) | θ̂ | k̂ | verdict | z coarsening |\n|---|---|---|---|---|---|---|---|")
        for (k, g) in enumerate(res.grids)
            zc = k >= 2 ? res.coarsening[k-1].z : NaN; star = k - 1 == something(res.effective, 0) ? " ◀" : ""
            push!(L, "| $(_g(g.grid))$star | $(_fn(g.delta_ratio, 2)) | $(g.recorded_cells) | $(_fn(g.memory.alpha)) ($(_fn(g.memory.se_alpha))) | " *
                     "$(_fn(g.gamma.theta)) | $(_fn(g.nhpp.k)) | $(DECISIONS[g.tournament.decision]) | $(_fn(zc, 1; signed = true)) |")
        end
        push!(L, "", "◀ = grid of the primary analysis. z = (α̂_coarse − α̂_fine)/√(SE²_coarse − SE²_fine): ≈ N(0, 1) at the correct resolution; z < −1.96 rejects the finer grid (one-sided).")
    end
    push!(L, "", "Verdict of the three-model tournament: **$(DECISIONS[tr.decision])**.\n")
    if res.combined && haskey(prim, :combined)
        push!(L, "### The combined memory + heterogeneity model\n",
              "| observation | α̂ (SE) | θ̂ (SE) | log L | α = 1 \\| θ free | θ = 0 \\| α free | (α, θ) = (1, 0) | Vuong combined/trend | verdict (4 models) |\n|---|---|---|---|---|---|---|---|---|")
        for (tag, b) in blocks
            haskey(b, :combined) || continue
            fc = b.combined
            push!(L, "| $tag | $(_fn(fc.alpha)) ($(_fn(fc.se_alpha))) | $(_fn(fc.theta)) ($(_fn(fc.se_theta))) | $(_fn(fc.loglik, 1)) | " *
                     "LRT $(_fn(fc.lrt_alpha, 2)), p $(_fp(fc.p_alpha_eq_1)) | LRT $(_fn(fc.lrt_theta, 2)), p $(_fp(fc.p_theta_eq_0)) | " *
                     "LRT $(_fn(fc.lrt_joint, 2)), p $(_fp(fc.p_joint)) | V = $(_fn(b.V_cn, 2; signed = true)) | **$(DECISIONS[b.verdict4])** |")
        end
        push!(L, "", "Verdict of the procedure with the combined model: **$(DECISIONS[prim.verdict4])**.\n")
        bt = res.bootstrap
        if bt !== nothing && haskey(bt, :p)
            push!(L, "Parametric bootstrap for α = 1 | θ (B = $(bt.B), from the fitted Poisson–gamma null): p = $(_fp(bt.p)) " *
                     "(asymptotic $(_fp(bt.p_asymptotic)); 95th percentile of LRT* = $(_fn(bt.q95, 2))); verdict with this p: **$(DECISIONS[bt.verdict4])**.\n")
        elseif bt !== nothing
            push!(L, "The bootstrap for α = 1 | θ could not be run: $(bt.error).\n")
        end
    end
    sw = res.mmpp
    if sw !== nothing
        fs = sw.fit
        push!(L, "### The switching-risk competitor: MMPP + gamma\n",
              "| θ̂ | λ_lo, λ_hi (ratio) | mean sojourns quiet / active ($u) | π_hi | log L | LRT against gamma | Vuong memory/MMPP | Vuong combined/MMPP | Vuong trend/MMPP |\n|---|---|---|---|---|---|---|---|---|")
        rates = fs.reduces_to_gamma ? "$(_fn(fs.theta)) | — (reduces to gamma) | — | — " :
                "$(_fn(fs.theta)) | $(_fn(fs.lam_lo, 4)), $(_fn(fs.lam_hi, 4)) ($(_fn(fs.ratio, 1))) | $(_fn(fs.mean_lo, 1)) / $(_fn(fs.mean_hi, 1)) | $(_fn(fs.pi_hi, 2)) "
        push!(L, "| $(rates)| $(_fn(fs.loglik, 1)) | $(_fn(fs.lrt_gamma, 2)) | V = $(_fn(sw.V_ms, 2; signed = true)) | V = $(_fn(sw.V_cs, 2; signed = true)) | V = $(_fn(sw.V_ns, 2; signed = true)) |", "")
        obs = sw.observation == "exact" ? "On the recorded times." : "On the occupancy, at Δ = $(_g(sw.grid)) $u."
        push!(L, obs * " At λ_lo = λ_hi the switching rates are not identified, so the LRT against gamma has no χ² reference; Vuong V < −1.96 = MMPP beats the memory model.", "",
              "Verdict of the procedure with five models: **$(DECISIONS[sw.verdict5])**.\n")
    end
    push!(L, "### Covariate effects (β, robust SE, rate ratio [95% CI])\n")
    cols = Any[]
    sw !== nothing && push!(cols, ("procedure (5 models)", sw.coef5, sw.se_coef5_robust))
    if res.combined && haskey(prim, :combined)
        push!(cols, ("procedure (4 models)", prim.coef4, prim.se_coef4_robust), ("tournament (3 models)", tr.coef, tr.se_coef_robust),
              ("combined", prim.combined.coef, prim.combined.se_coef_robust))
    else
        push!(cols, ("procedure", tr.coef, tr.se_coef_robust))
    end
    push!(cols, ("memory", prim.memory.coef, prim.memory.se_coef_robust), ("gamma", prim.gamma.coef, prim.gamma.se_coef_robust),
          ("NHPP", prim.nhpp.coef, prim.nhpp.se_coef_robust))
    sw !== nothing && push!(cols, ("MMPP + gamma", sw.fit.coef, sw.fit.se_coef_robust))
    push!(cols, ("AG", res.ag.beta, res.ag.se_robust))
    res.first_event !== nothing && push!(cols, ("Cox, first event", res.first_event.beta, res.first_event.se_model))
    fx = get(res, :flexible, nothing)
    fx !== nothing && push!(cols, ("memory, flexible baseline", fx.coef, fx.se_coef_robust))
    push!(L, "| covariate | " * join(first.(cols), " | ") * " |", "|---"^(length(cols) + 1) * "|")
    for (j, nm) in enumerate(res.names)
        cells = map(cols) do c
            b = c[2][j]; s = c[3][j]
            lo = isfinite(s) ? exp(b - Z95 * s) : NaN; hi = isfinite(s) ? exp(b + Z95 * s) : NaN
            "$(_fn(b, 3; signed = true)) ($(_fn(s))); $(_fn(exp(b), 2)) [$(_fn(lo, 2)), $(_fn(hi, 2))]"
        end
        push!(L, "| $nm | " * join(cells, " | ") * " |")
    end
    push!(L, "")
    fx !== nothing && push!(L, "Flexible baseline (K = $(fx.K)): baseline-constancy LRT = $(_fn(fx.lrt_baseline, 2)) ($(fx.K - 1) df); " *
                               "memory with flexible baseline: α̂ = $(_fn(fx.alpha, 3)), LRT = $(_fn(fx.lrt_memory, 2)).\n")
    if !isempty(res.warnings)
        push!(L, "### Warnings\n")
        foreach(w -> push!(L, "* " * w), res.warnings)
        push!(L, "")
    end
    join(L, "\n")
end

# ---------------------------------------------------------------------------------------------------------------
# The parametric bootstrap of α = 1 given θ
# ---------------------------------------------------------------------------------------------------------------
"""
    bootstrap_alpha_given_theta(d, gamma_fit, lrt_obs; B = 200, grid = nothing, delta = nothing, seed = 20261017)

A parametric-bootstrap p-value for the test of α = 1 given θ in the combined model: `B` data sets simulated from the
fitted null model (Poisson with gamma frailty `gamma_fit`), with the observed covariates and follow-up, recorded on
`grid` (events in the same cell merged) and analysed at `delta` exactly as the data were; p = (1 + #{LRT* ≥ LRT_obs})/(B + 1).
It corrects the level of the asymptotic ½χ²₁ reference. The follow-up must be contiguous from 0. Data set b uses its own
random stream (`Xoshiro(seed + b)`), so the result does not depend on the number of threads; the random numbers are
Julia's, so the statistics differ from those of the Python and R packages, but the p-value estimates the same quantity.
Returns `p`, `p_asymptotic`, `lrt_obs`, `lrt`, `q95`, `q99`, `frac_zero`, `B`, `grid`, `delta`, `seed`.
"""
function bootstrap_alpha_given_theta(d::RecurrentData, gamma_fit, lrt_obs::Real; B::Int = 200, grid = nothing, delta = nothing,
                                     seed::Int = 20261017)
    subs = _subject_rows(d)
    for s in subs
        (abs(s.start[1]) > 1e-9 || any(abs.(s.start[2:end] .- s.stop[1:end-1]) .> 1e-9)) &&
            throw(ArgumentError("bootstrap: the follow-up must be contiguous from 0 (no periods out of the risk set)"))
    end
    ids = sort(unique(d.id)); X = d.X[[findfirst(==(v), d.id) for v in ids], :]; taus = [s.finish for s in subs]
    theta = gamma_fit.theta; rate0 = exp.(gamma_fit.log_lam .+ X * gamma_fit.coef); n = length(taus)
    lrt = zeros(B)
    Threads.@threads for b in 1:B
        rng = Random.Xoshiro(seed + b)
        id = Int[]; st = Float64[]; sp = Float64[]; ev = Bool[]
        for i in 1:n
            z = theta > 1e-8 ? _rand_gamma(rng, 1 / theta) * theta : 1.0
            rate = z * rate0[i]; t = Float64[]; s = 0.0
            while true                                            # the event times of a Poisson process on [0, τᵢ]
                s += Random.randexp(rng) / rate
                s < taus[i] || break
                push!(t, s)
            end
            if grid !== nothing
                t = unique(min.(ceil.(t ./ grid .- 1e-12) .* grid, taus[i])); t = t[t .> 0]
            end
            prev = 0.0
            for tt in t
                tt <= prev && continue
                push!(id, i); push!(st, prev); push!(sp, tt); push!(ev, true); prev = tt
            end
            taus[i] > prev && (push!(id, i); push!(st, prev); push!(sp, taus[i]); push!(ev, false))
        end
        sim = RecurrentData(id, st, sp, ev, X[id, :], d.names)
        fc = delta !== nothing ? fit_combined(occupancy_from_cohort(sim; Delta = Float64(delta)); check = false) :
                                 fit_combined(sim; check = false)
        lrt[b] = fc.lrt_alpha
    end
    p = (1 + count(>=(lrt_obs - 1e-9), lrt)) / (B + 1)
    return (p = p, B = B, lrt_obs = Float64(lrt_obs), lrt = lrt, q95 = _quantile(lrt, 0.95), q99 = _quantile(lrt, 0.99),
            frac_zero = count(<(1e-8), lrt) / B, grid = grid, delta = delta, seed = seed,
            p_asymptotic = lrt_obs > 0 ? 0.5 * _chi2_1_sf(lrt_obs) : 1.0)
end

# A Gamma(shape, 1) variate (Marsaglia and Tsang 2000; shape < 1 by the boost U^{1/shape}).
function _rand_gamma(rng, shape::Float64)
    shape < 1 && return _rand_gamma(rng, shape + 1) * rand(rng)^(1 / shape)
    dd = shape - 1 / 3; c = 1 / sqrt(9 * dd)
    while true
        x = Random.randn(rng); v = (1 + c * x)^3
        v <= 0 && continue
        u = rand(rng)
        log(u) < 0.5 * x^2 + dd - dd * v + dd * log(v) && return dd * v
    end
end
