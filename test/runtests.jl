# runtests.jl — Comes.jl față de pachetul Python comes / against the Python package (session 17)
# References: test/python_refs.json and the files in test/refs/ (values computed with the Python package, test cohorts);
# the tests read only files shipped with the package.
# Run: `using Pkg; Pkg.test("Comes")`, or `julia --project=test test/runtests.jl` from the package directory.
using Test, JSON3, ForwardDiff
using Comes
import Random
using SpecialFunctions: gamma

const HERE = @__DIR__
const REFS = joinpath(HERE, "refs")                              # reference files shipped with the package
const REF = JSON3.read(read(joinpath(HERE, "python_refs.json"), String))
const SIM = read_cohort_csv(joinpath(REFS, "simulated.csv"))

function subset(d::RecurrentData, nsub)
    keep = Set(sort(unique(d.id))[1:nsub]); m = [i in keep for i in d.id]
    RecurrentData(d.id[m], d.start[m], d.stop[m], d.event[m], d.X[m, :], d.names)
end

@testset "Comes.jl" begin
    @testset "Mittag-Leffler (grila spectrală, sf, pdf)" begin
        for a in (0.5, 0.7, 0.9)
            r = REF[Symbol("ml_$a")]
            ml = MittagLeffler(a)
            @test length(ml.r) == r.n_nodes
            @test ml.r[1] ≈ r.r_first rtol = 1e-11
            @test ml.r[end] ≈ r.r_last rtol = 1e-11     # r ≈ 1e17 = e^39: ultimul bit al lui u, amplificat
            for (k, t) in enumerate(r.t)
                @test ml_sf(ml, t, 1.3) ≈ r.sf[k] rtol = 1e-11 atol = 1e-300
                @test ml_pdf(ml, t, 1.3) ≈ r.pdf[k] rtol = 1e-11 atol = 1e-300
            end
        end
    end

    @testset "log L al reînnoirii în puncte fixe" begin
        A = gap_arrays(SIM)
        for pt in REF.loglik_obs
            @test sum(loglik_obs(collect(Float64, pt.theta), A)) ≈ pt.ll atol = 1e-8
        end
    end

    @testset "fit_memory față de fit_ml_cov" begin
        f = fit_memory(SIM); r = REF.fit_ml_cov
        @test f.loglik >= r.loglik - 1e-6                  # optimul Julia nu e mai slab
        @test f.loglik ≈ r.loglik atol = 1e-4
        @test f.alpha ≈ r.alpha atol = 2e-4
        @test f.log_lam ≈ r.log_lam atol = 5e-4
        @test all(isapprox.(f.coef, collect(r.coef); atol = 2e-4))
        @test f.loglik_exp ≈ r.loglik_exp atol = 1e-6
        @test f.se_alpha ≈ r.se_alpha rtol = 2e-2         # Hessiana exactă față de diferențe finite
        @test all(isapprox.(f.se_coef, collect(r.se_coef); rtol = 2e-2))
        @test all(isapprox.(f.se_coef_robust, collect(r.se_coef_robust); rtol = 2e-2))
    end

    @testset "legea stabilă și tabelele" begin
        for a in (0.6, 0.7)
            r = REF[Symbol("stable_$a")]; S = StableOneSided(a); tab = stable_table(S)
            @test stable_H(S, 0.0) ≈ r.H0 rtol = 1e-12
            for (k, x) in enumerate(r.x)
                @test stable_cdf(S, x) ≈ r.cdf[k] rtol = 1e-10 atol = 1e-300
                @test stable_pdf(S, x) ≈ r.pdf[k] rtol = 1e-10 atol = 1e-300
                @test stable_H(S, x) ≈ r.H[k] rtol = 1e-10 atol = 1e-300
                @test H_fast(tab, x) ≈ r.H_fast[k] rtol = 1e-10 atol = 1e-300
                @test G_fast(tab, x) ≈ r.G_fast[k] rtol = 1e-10 atol = 1e-300
            end
        end
    end

    @testset "filtrul înainte în puncte fixe" begin
        r = REF.filter; d80 = subset(SIM, r.n_subjects)
        coh = FilterCohort(d80); grid = OperationalGrid(coh.tau; h = r.h, alpha_min = r.alpha_min)
        @test grid.S == r.S && grid.nfft == r.nfft
        @test grid.s_max ≈ r.s_max rtol = 1e-12
        cuts = collect(Float64, r.cuts)
        # punctul 2: zgomotul FFT e mic, deci Python e o referință exactă și pentru convoluția directă
        θ2 = collect(Float64, r.points[2].theta); py2 = collect(Float64, r.points[2].ll_subject)
        @test maximum(abs.(loglik_filter(θ2, coh, grid, cuts; per_subject = true) .- py2)) < 1e-5
        @test maximum(abs.(loglik_filter(θ2, coh, grid, cuts; per_subject = true, direct = false) .- py2)) < 1e-4
        # punctul 1: FFT-ul (Python și Julia) are zgomot de rotunjire de ordinul 1e-2; convoluția directă e netedă
        θ1 = collect(Float64, r.points[1].theta); py1 = collect(Float64, r.points[1].ll_subject)
        sd1 = loglik_filter(θ1, coh, grid, cuts; per_subject = true)
        @test maximum(abs.(sd1 .- py1)) < 0.05
        @test maximum(abs.(loglik_filter(θ1, coh, grid, cuts; per_subject = true, direct = false) .- sd1)) < 0.05
        vals = [loglik_filter((q = copy(θ1); q[7] += e; q), coh, grid, cuts) for e in range(-1e-4, 1e-4, length = 9)]
        @test maximum(abs.(vals .- (vals[1] .+ (vals[end] - vals[1]) .* (0:8) ./ 8))) < 1e-5
        # gradientul exact (ForwardDiff prin convoluția directă) față de diferențe centrale
        θ = θ1; K = length(cuts) + 1
        f(φ) = loglik_filter(θ[1], φ[1:K], φ[K+1:end], coh, grid, cuts)
        φ0 = θ[2:end]; g = ForwardDiff.gradient(f, φ0)
        for k in eachindex(φ0)
            e = zeros(length(φ0)); e[k] = 1e-5
            @test g[k] ≈ (f(φ0 .+ e) - f(φ0 .- e)) / 2e-5 rtol = 1e-5 atol = 1e-6
        end
    end

    @testset "fit_memcox (optimizarea comună) față de fit_memcox (Python)" begin
        r = REF.filter; d80 = subset(SIM, r.n_subjects); rp = REF.fit_memcox
        m = fit_memcox(d80; cuts = collect(Float64, r.cuts))
        @info "fit_memcox" m.alpha m.coef m.loglik rp.loglik_grid m.seconds rp.seconds
        @test m.loglik ≈ -211.104079 atol = 1e-4            # optimul profilului în α (fit_memcox_profile, aceeași cohortă)
        @test m.loglik >= rp.loglik_grid - 0.05           # suprafața Python (FFT) are zgomot de ordinul 1e-2
        @test m.alpha ≈ rp.alpha_grid atol = 0.02
        @test all(isapprox.(m.coef, collect(rp.coef); atol = 0.02))
    end

    @testset "concurenții și modelul combinat (sesiunea 31) față de Python" begin
        R26 = JSON3.read(read(joinpath(REFS, "python_ref26.json"), String))
        R27 = JSON3.read(read(joinpath(REFS, "python_ref27.json"), String))
        nums(x) = Float64[v === nothing ? NaN : Float64(v) for v in x]
        for (nm, d) in (("example", example_cohort()), ("bladder", read_cohort_csv(joinpath(REFS, "bladder.csv"))))
            P26 = R26[Symbol(nm)]; P27 = R27[Symbol(nm)]
            s = subject_design(d); A = gap_arrays(d); ex = ExactData(d)
            for (k, v) in pairs(P26.fixed)
                ks = String(k)
                val = startswith(ks, "memory") ? sum(loglik_obs(nums(v.theta), A)) :
                      startswith(ks, "gamma") ? sum(loglik_frailty_gamma(Float64(v.theta), Float64(v.log_lam), nums(v.beta), s)) :
                      sum(loglik_nhpp_weibull(Float64(v.log_k), Float64(v.log_sigma), nums(v.beta), s))
                @test val ≈ Float64(v.loglik) atol = 1e-10
            end
            for (k, v) in pairs(P27.fixed)
                startswith(String(k), "combined_exact") || continue
                @test maximum(abs.(loglik_combined_exact(nums(v.par), ex) .- nums(v.ll))) < 1e-11
            end
            F = P26.fits
            fm = fit_memory(d); fg = fit_frailty_gamma(d); fn = fit_nhpp_weibull(d)
            @test fg.theta ≈ F.gamma.theta atol = 1e-4
            @test all(isapprox.(fg.coef, nums(F.gamma.coef); atol = 1e-4))
            @test fg.loglik ≈ F.gamma.loglik atol = 1e-7
            @test fg.loglik_pois ≈ F.gamma.loglik_pois atol = 1e-7
            @test fn.k ≈ F.trend.k atol = 1e-4
            @test all(isapprox.(fn.coef, nums(F.trend.coef); atol = 1e-4))
            @test fn.loglik ≈ F.trend.loglik atol = 1e-7
            @test all(isapprox.(fg.se_coef_robust, nums(F.gamma.se_coef_robust); rtol = 1e-3))
            @test vuong(fm, fg).V ≈ F.vuong.memory_gamma atol = 1e-3
            @test vuong(fm, fn).V ≈ F.vuong.memory_trend atol = 1e-3
            C = P27.fits.combined_exact
            fc = fit_combined(d; start = (memory = fm, gamma = fg))
            @test fc.which == String(C.which)
            @test fc.loglik ≈ C.loglik atol = 1e-6
            @test fc.lrt_alpha ≈ C.lrt_alpha atol = 1e-5
            @test fc.lrt_theta ≈ C.lrt_theta atol = 1e-5
            @test all(isapprox.(fc.coef, nums(C.coef); atol = 1e-3))
        end
        # the limits of the combined model and the equal-rates checks
        d = example_cohort(); ex = ExactData(d); s = subject_design(d)
        q = [0.8, 0.0, -0.4, 0.3, -0.2]
        @test sum(loglik_combined_exact(q, ex)) ≈ sum(loglik_obs([0.8, -0.4, 0.3, -0.2], gap_arrays(d))) rtol = 1e-12
        q = [1.0, 0.6, -0.4, 0.3, -0.2]
        @test sum(loglik_combined_exact(q, ex)) ≈ sum(loglik_frailty_gamma(0.6, -0.4, [0.3, -0.2], s)) rtol = 1e-12
        q = [0.75, 0.6, -0.4, 0.3, -0.2]
        @test sum(loglik_combined_exact(q, ex; safety = 2.0)) ≈ sum(loglik_combined_exact(q, ex)) atol = 1e-8
        @test sum(chibar2_weights(0.3)) ≈ 1.0
        # at θ = 0 the gamma model is the Poisson regression: Newton and the gradient agree
        g = ForwardDiff.gradient(z -> sum(loglik_frailty_gamma(0.0, z[1], z[2:end], s)), [-0.4, 0.3, -0.2])
        e = 1e-6; num = [(sum(loglik_frailty_gamma(0.0, -0.4 + e * (j == 1), [0.3 + e * (j == 2), -0.2 + e * (j == 3)], s)) -
                          sum(loglik_frailty_gamma(0.0, -0.4 - e * (j == 1), [0.3 - e * (j == 2), -0.2 - e * (j == 3)], s))) / (2e) for j in 1:3]
        @test all(isapprox.(g, num; rtol = 1e-6))
    end

    @testset "datele pe grilă (sesiunea 32) față de Python" begin
        R27 = JSON3.read(read(joinpath(REFS, "python_ref27.json"), String))
        nums(x) = Float64[v === nothing ? NaN : Float64(v) for v in x]
        for ef in R27.efun
            a = Float64(ef.alpha); f = EFun(a)
            @test all(isapprox.([efun_e(f, c) for c in nums(ef.c)], nums(ef.e); rtol = 1e-11))
            @test all(isapprox.([efun_divdiff(f, x, y) for (x, y) in zip(nums(ef.A), nums(ef.B))], nums(ef.divdiff); rtol = 1e-11))
            x, w = gauss_jacobi(64, a - 1, 0.0)
            @test maximum(abs.(x .- nums(ef.jacobi_x))) < 1e-13
            rt, logw, M = ml_transition(a, 0.37)
            @test all(isapprox.(vec(sum(M; dims = 2)), nums(ef.trans_M_rowsums); rtol = 1e-10))
        end
        for (nm, D) in (("example", 0.25), ("bladder", 3.0))
            d = nm == "example" ? example_cohort() : read_cohort_csv(joinpath(REFS, "bladder.csv"))
            o = occupancy_from_cohort(d; Delta = D); R = R27[Symbol(nm)]
            @test o.Ks == Int.(nums(R.occ.Ks)) && o.m == Int.(nums(R.occ.m))
            for (k, v) in pairs(R.fixed)
                ks = String(k); par = nums(v.par)
                startswith(ks, "combined_exact") && continue
                ll = startswith(ks, "rounded_ml") ? loglik_rounded_ml(par, o; per_subject = true) :
                     startswith(ks, "rounded_gamma") ? loglik_rounded_gamma(par, o; per_subject = true) :
                     startswith(ks, "rounded_nhpp") ? loglik_rounded_nhpp(par, o; per_subject = true) :
                     ks == "poisson_occ" ? loglik_poisson_occ(par[1], par[2:end], o) : loglik_combined_occ(par, o)
                @test maximum(abs.(ll .- nums(v.ll))) < 1e-10
            end
            P = R.fits
            g = fit_rounded_gamma(o)
            @test g.theta ≈ P.rounded_gamma.theta atol = 1e-3
            @test g.loglik ≈ P.rounded_gamma.loglik atol = 1e-6
            w = fit_rounded_nhpp(o)
            @test w.k ≈ P.rounded_nhpp.k atol = 1e-3
            @test w.loglik ≈ P.rounded_nhpp.loglik atol = 1e-6
            if nm == "bladder"
                m = fit_rounded_ml(o)
                @test m.alpha ≈ P.rounded_ml.alpha atol = 1e-3
                @test m.loglik ≈ P.rounded_ml.loglik atol = 1e-6
                c = fit_combined(o; start = (memory = m, gamma = g))
                @test c.which == String(P.combined_occ.which)
                @test round(c.alpha; digits = 2) == 0.81 && round(c.theta; digits = 2) == 0.84
                @test c.lrt_alpha ≈ P.combined_occ.lrt_alpha atol = 1e-4
                @test c.loglik ≈ P.combined_occ.loglik atol = 1e-6
            end
        end
        # the projected L-BFGS: a quadratic with its minimum outside the box (one active bound) and a Rosenbrock inside
        qf(x) = (x[1] - 2)^2 + 3 * (x[2] + 0.5)^2 + x[1] * x[2]
        r = Comes._box_opt_fd(qf, [0.2, 0.2], [0.0, 0.0], [1.0, 1.0]; g_tol = 1e-8, f_reltol = 1e-15)
        @test r.converged && isapprox(r.minimizer, [1.0, 0.0]; atol = 1e-6)
        rb(x) = 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2
        r = Comes._lbfgsb(rb, (x, f) -> [-400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1]), 200 * (x[2] - x[1]^2)],
                          [-1.2, 1.0], [-2.0, -2.0], [2.0, 2.0]; ftol = 1e-15, pgtol = 1e-9)
        @test isapprox(r.minimizer, [1.0, 1.0]; atol = 1e-6)
        # the limits and the thread independence
        o = occupancy_from_cohort(example_cohort(); Delta = 0.5)
        @test loglik_combined_occ([0.8, 0.0, -0.4, 0.3, -0.2], o) ≈ loglik_rounded_ml([0.8, -0.4, 0.3, -0.2], o; per_subject = true)
        @test loglik_combined_occ([1.0, 0.7, -0.4, 0.3, -0.2], o) ≈ loglik_rounded_gamma([0.7, -0.4, 0.3, -0.2], o; per_subject = true)
        @test loglik_rounded_ml([1.0, -0.3, 0.4, -0.1], o) ≈ loglik_rounded_nhpp([0.0, 0.3, 0.4, -0.1], o) rtol = 1e-12
    end

    @testset "riscul care comută și protocolul (sesiunea 33) față de Python" begin
        R29 = JSON3.read(read(joinpath(REFS, "python_ref29.json"), String))
        nums(x) = Float64[v === nothing ? NaN : Float64(v) for v in x]
        x, w = gauss_legendre(64)
        @test maximum(abs.(x .- nums(R29.legendre64.x))) < 1e-13 && maximum(abs.(w .- nums(R29.legendre64.w))) < 1e-13
        @test round.(mmpp_count_pmf(10.0, 3, 0.1, 1.0, 8.0, 2.0); digits = 4) == [0.1565, 0.2157, 0.1836, 0.1362]
        pm = R29.count_pmf[Symbol("t5.0_th0.7")]; a = nums(pm.args)    # with a gamma frailty, against Python
        @test maximum(abs.(mmpp_count_pmf(a[1], Int(a[2]), a[3], a[4], a[5], a[6]; theta = a[7], mult = a[8]) .- nums(pm.p))) < 1e-12
        bl = read_cohort_csv(joinpath(REFS, "bladder.csv"))
        for (nm, d) in (("example", example_cohort()), ("bladder", bl))
            R = R29[Symbol(nm)]; o = occupancy_from_cohort(d; Delta = Float64(R.Delta))
            for (k, v) in pairs(R.fixed)
                ks = String(k); ks == "layout" && continue
                par = nums(v.par); b = nums(v.beta)
                ll = startswith(ks, "exact") ? loglik_mmpp(d, par..., b) : loglik_rounded_mmpp(o, par..., b)
                @test maximum(abs.(ll .- nums(v.ll))) < 1e-10
            end
        end
        # equal rates: the gamma models; the exact gradient through the frailty rule against central differences
        d = example_cohort(); g = fit_frailty_gamma(d)
        @test loglik_mmpp(d, g.theta, exp(g.log_lam), exp(g.log_lam), 1.0, 1.0, g.coef) ≈ g.ll_subject atol = 1e-10
        s = subject_design(d); lay = Comes._mmpp_layout(d)
        q = [0.4, -1.5, 1.2, 0.3, -0.5, 0.7, -0.2]
        f(q) = sum(Comes._mmpp_loglik_vec(q, s.N, s.T, s.X, lay))
        gfd = [(e = zeros(7); e[j] = 1e-5; (f(q .+ e) - f(q .- e)) / 2e-5) for j in 1:7]
        @test maximum(abs.(ForwardDiff.gradient(f, q) .- gfd)) < 1e-5
        o = occupancy_from_cohort(d; Delta = 0.25)
        fo(q) = sum(Comes._mmpp_occ_loglik_vec(q, o))
        gfo = [(e = zeros(7); e[j] = 1e-5; (fo(q .+ e) - fo(q .- e)) / 2e-5) for j in 1:7]
        @test maximum(abs.(ForwardDiff.gradient(fo, q) .- gfo)) < 1e-5
        # the occupancy rule at small θ (the span is widened only when degenerate; session 33)
        par = (0.0207254653, 0.9621752682, 2.1605106363, 2.3237232220, [0.6470615084, -0.2345476685])
        ll0 = sum(loglik_rounded_mmpp(o, 0.0, par...))
        for th in (1.5e-6, 1e-5, 1e-4)
            a = sum(loglik_rounded_mmpp(o, th, par...)); b = sum(loglik_rounded_mmpp(o, th, par...; n_nodes = 256))
            @test abs(a - b) < 1e-8 && abs(a - ll0) < 0.05
        end
        # the fits: Julia's maximum at least Python's (exact derivatives), the bladder five-model comparison
        P = R29.bladder.fits; ob = occupancy_from_cohort(bl; Delta = 3.0)
        fe = fit_mmpp(bl)
        @test fe.reduces_to_gamma && isapprox(fe.loglik, P.mmpp.loglik; atol = 1e-6)
        fo_ = fit_rounded_mmpp(ob)
        @test !fo_.reduces_to_gamma && fo_.loglik >= P.rounded_mmpp.loglik - 1e-6 && fo_.loglik - P.rounded_mmpp.loglik < 1e-4
        @test fo_.ratio ≈ P.rounded_mmpp.ratio rtol = 1e-3
        @test vuong(fit_combined(ob).ll_subject, fo_.ll_subject).V ≈ R29.bladder.vuong_combined_vs_mmpp_occ atol = 1e-4
        # Andersen–Gill and the decisions
        a = ag_fit(d.start, d.stop, d.event, d.X, d.id)
        @test round.(a.beta; digits = 3) == [0.808, -0.241] && round.(a.se_robust; digits = 3) == [0.121, 0.067]
        @test tournament(0.01, 0.5, 0.5, 3.0, 2.5, 0.0) == "memory" && tournament(0.2, 0.2, 0.2, 0, 0, 0) == "poisson"
        @test verdict4(0.01, 0.01, 0.001, 0.5, 0.0) == "memory_heterogeneity"
        @test verdict4(0.01, 0.5, 0.01, 0.01, 1.0) == "memory_or_trend"
        @test verdict_switching("memory_heterogeneity", -0.06) == "memory_or_switching"
        @test verdict_switching("memory", -2.5) == "switching" && verdict_switching("heterogeneity", -5.0) == "heterogeneity"
        # the codes of 0.3.0 (Romanian) map onto the decision codes and the model codes of 0.4.0
        @test Set(CODES_0_3[k] for k in ("memorie", "eterogenitate", "tendinta", "poisson", "fara_memorie",
                                        "memorie_eterogenitate", "nedecis", "memorie_sau_tendinta", "comutare",
                                        "memorie_sau_comutare")) == Set(keys(Comes.DECISIONS))
        @test all(v -> v in values(CODES_0_3), values(Comes.MODEL4))
        # the protocol on cgd: the Python verdict and the same warning texts
        R30 = JSON3.read(read(joinpath(REFS, "python_ref30.json"), String))
        cgd = read_cohort_csv(joinpath(REFS, "cgd.csv"))
        r = analyze(cgd; name = "cgd", unit = "days", grid = 1.0, mmpp = true)
        # the reference was written by the Python package 0.3, with its codes
        @test r.primary == R30.cgd.primary && r.verdict4 == CODES_0_3[String(R30.cgd.verdict4)] &&
              r.verdict5 == CODES_0_3[String(R30.cgd.verdict5)]
        @test r.warnings == [String(w) for w in R30.cgd.warnings_en]
        @test isapprox(r.diag.persistence.rho, R30.cgd.diag.rho; atol = 1e-12) && isapprox(r.diag.stationarity.tau_s, R30.cgd.diag.tau_s; atol = 1e-12)
        @test occursin("Verdict of the procedure with five models", report(r))
        # the bootstrap: reproducible and independent of the number of threads (each data set has its own stream)
        b1 = bootstrap_alpha_given_theta(bl, fit_frailty_gamma(bl), 2.0; B = 4, seed = 7)
        b2 = bootstrap_alpha_given_theta(bl, fit_frailty_gamma(bl), 2.0; B = 4, seed = 7)
        @test b1.lrt == b2.lrt && 0 < b1.p <= 1
    end
    @testset "intervalele, diagnosticele și simulatoarele (sesiunea 38) față de Python" begin
        R35 = JSON3.read(read(joinpath(REFS, "python_ref35.json"), String))
        nm35(x) = Float64[v === nothing ? NaN : Float64(v) for v in x]
        bl = read_cohort_csv(joinpath(REFS, "bladder.csv"))
        for (key, d) in ((:example, example_cohort()), (:bladder, bl))
            P = R35[key]; gd = gap_design(d)
            for fx in values(P.fixed)                     # log L at fixed parameters, with and without frailty
                q = nm35(fx.q)
                @test loglik_weibull_gap(q[1], q[2], q[3], q[4:end], gd) ≈ nm35(fx.ll) rtol = 1e-12
            end
            w = fit_weibull_gap_frailty(d); W = P.weibull_gap
            @test w.interior == W.interior && isapprox(w.theta, W.theta; atol = 1e-4) && isapprox(w.k, W.k; atol = 1e-4)
            @test isapprox(w.coef, nm35(W.coef); atol = 1e-4) && w.loglik >= W.loglik - 1e-6 && w.loglik - W.loglik < 1e-5
            @test isapprox(w.se_coef_robust, nm35(W.se_coef_robust); rtol = 1e-3) && w.aft_coef ≈ -w.coef ./ w.k
            w0 = fit_weibull_gap_frailty(d; frailty = false)
            @test w0.theta == 0 && isapprox(w0.loglik, P.weibull_gap_no_frailty.loglik; atol = 1e-6) && w0.loglik == w.loglik_no_frailty
            fd = frailty_diagnostic(d)
            @test isapprox(fd.theta_cal, P.frailty_diagnostic.theta_cal; atol = 1e-4) && isapprox(fd.theta_gap, P.frailty_diagnostic.theta_gap; atol = 1e-4)
        end
        cgd = read_cohort_csv(joinpath(REFS, "cgd.csv"))
        for (key, d) in ((:example, example_cohort()), (:bladder, bl), (:cgd, cgd))
            P = R35[key].exchangeability                  # the contrasts are deterministic: identical to Python
            r = exchangeability_test(d; rng = Random.Xoshiro(1), n_perm = 999)
            @test r.n_triplets == P.n_triplets && maximum(abs.(r.d .- nm35(P.dk))) < 1e-12
            @test isapprox(r.T, P.T; atol = 1e-12) && isapprox(r.z, P.z; atol = 1e-10) && 0 < r.p <= 1
        end
        r1 = exchangeability_test(bl; rng = Random.Xoshiro(3), n_perm = 199); r2 = exchangeability_test(bl; rng = Random.Xoshiro(3), n_perm = 199)
        @test r1.p == r2.p
        @test tau_for_mean_events(0.7, 3.0) ≈ R35.tau.value rtol = 1e-14
        @test tau_for_mean_events(0.5, 2.0; lam0 = 0.4) ≈ R35.tau2.value rtol = 1e-14
        # the simulators: the format, reproducibility and the closed-form moments (4000 subjects, |z| < 4)
        zstat(N, m, v) = (sum(N) / length(N) - m) / sqrt(v / length(N))
        X = vcat(zeros(2000), ones(2000))
        s = simulate(X, [log(2.0)], tau_for_mean_events(0.7, 3.0); rng = Random.Xoshiro(11), alpha = 0.7)
        @test sum(s.data.event) == sum(s.n_events) && length(unique(s.data.id)) == 4000 && all(s.data.stop .> s.data.start)
        @test s.n_events == simulate(X, [log(2.0)], tau_for_mean_events(0.7, 3.0); rng = Random.Xoshiro(11), alpha = 0.7).n_events
        a = 0.7; t = tau_for_mean_events(0.7, 3.0); μ = t^a / gamma(1 + a); v = μ + t^(2a) * (2 / gamma(1 + 2a) - 1 / gamma(1 + a)^2)
        @test abs(zstat(s.n_events[X .== 0], μ, v)) < 4
        s = simulate(X, [log(2.0)], 3.0; rng = Random.Xoshiro(12), theta = 0.5)
        @test abs(zstat(s.n_events[X .== 1], 6.0, 6.0 + 0.5 * 36)) < 4
        s = simulate_mmpp(zeros(4000), [0.0], 60.0, 0.05, 0.5, 12.0, 3.0; rng = Random.Xoshiro(13))
        m, v = mmpp_moments(60.0, 0.05, 0.5, 12.0, 3.0)
        @test abs(zstat(s.n_events, m, v)) < 4 && abs(sum(s.frac_hi) / 4000 - 0.2) < 0.02
        for meth in (:branching, :ogata)
            s = simulate_hawkes(zeros(4000), [0.0], 60.0, 0.05, 0.6, 1 / 3; rng = Random.Xoshiro(14), method = meth)
            m, v = hawkes_moments(60.0, 0.05, 0.6, 1 / 3)
            @test abs(zstat(s.n_events, m, v)) < 4
        end
        m, v = hawkes_moments([1e-3, 60.0, 2000.0], 0.05, 0.6, 1 / 3)
        @test v[1] ≈ m[1] rtol = 1e-2
        @test v[3] / m[3] ≈ 1 / 0.4^2 rtol = 0.02
        @test_throws ArgumentError simulate_hawkes(zeros(2), [0.0], 1.0, 0.1, 1.0, 1.0)
        # the flexible baseline: the α = 1 boundary in closed form, the default cuts, a fit on the boundary
        R36 = JSON3.read(read(joinpath(REFS, "python_ref36.json"), String))
        for (key, d) in ((:example, example_cohort()), (:bladder, bl))
            P = R36[key]; coh = FilterCohort(d); cu = nm35(P.cuts); pr = nm35(P.nhpp.params)
            @test loglik_nhpp_piecewise(pr[1:4], pr[5:end], coh, cu; per_subject = true) ≈ nm35(P.nhpp.ll) rtol = 1e-12
            @test default_cuts(clamp(fit_memory(d).alpha, 0.5, 0.95), coh.tau, 4) ≈ nm35(P.fit.cuts) rtol = 1e-4
        end
        @test merge_sparse_cuts([1.0, 2.0, 3.0], [0.5, 0.6, 1.5, 2.5, 2.6, 2.7, 3.5, 3.6], 2) == [2.0, 3.0]
        @test merge_sparse_cuts([1.0, 2.0, 3.0], [0.5, 0.6, 1.5, 2.5, 2.6, 2.7, 3.5, 3.6], 3) == [2.0]
        R38 = JSON3.read(read(joinpath(REFS, "ref38_python.json"), String))
        dp = read_cohort_csv(joinpath(REFS, "poisson38.csv"))
        m = fit_memcox(dp)
        @test m.boundary && m.alpha == 1.0 && isapprox(m.loglik, R38.poisson.fit.loglik; atol = 1e-6)
        @test isapprox(m.coef, nm35(R38.poisson.fit.coef); atol = 1e-4) && m.loglik == m.loglik_alpha1
        @test isapprox(m.se_coef_robust, nm35(R38.poisson.fit.se_coef_robust); rtol = 1e-3)
        # a simulated cohort goes straight into the fits
        @test fit_frailty_gamma(simulate(vcat(zeros(200), ones(200)), [0.5], 3.0; rng = Random.Xoshiro(15), theta = 0.5).data).theta > 0.2
    end
end
