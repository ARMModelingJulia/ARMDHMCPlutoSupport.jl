struct TestModel
    y::Vector{Float64}
end

loglik_terms(m::TestModel, θ) = logpdf.(Normal(θ.mu, θ.sigma), m.y)
(m::TestModel)(θ) = logpdf(Normal(0, 5), θ.mu) + logpdf(Exponential(1), θ.sigma) +
    sum(x -> logpdf(Normal(0, 1), x), θ.b) + sum(loglik_terms(m, θ))

@testset "DynamicHMC.jl helpers" begin
    m = TestModel(randn(Xoshiro(1), 50) .+ 3)
    t = as((mu = asℝ, sigma = asℝ₊, b = as(Vector, 2)))
    r = dhmc_sample(m, t; ndraws = 500, nchains = 2, rng = Xoshiro(1))
    post = posterior_df(r)

    @testset "posterior_df" begin
        @test names(post) == ["mu", "sigma", "b.1", "b.2"]
        @test nrow(post) == 1000
        @test mean(post.mu) ≈ 3 atol = 0.5
        @test all(post.sigma .> 0)
        A = draws_array(r)
        @test size(A) == (500, 2, 4)
        @test post.sigma == vec(A[:, :, 2])      # chains stacked
    end

    @testset "posterior_df with added quantities" begin
        p2 = posterior_df(θ -> (total = θ.mu + θ.b[1], S = θ.sigma .* [1 2; 3 4]), r)
        @test names(p2) == [names(post); "total"; "S.1.1"; "S.2.1"; "S.1.2"; "S.2.2"]
        @test p2[:, names(post)] == post
        @test p2.total ≈ post.mu .+ post[:, "b.1"]
        @test p2[:, "S.2.1"] ≈ 3 .* post.sigma
        @test dhmc_elapsed(p2) == dhmc_elapsed(r)
    end

    @testset "nested posterior_df" begin
        pn = posterior_df(r; nested = true)
        @test names(pn) == ["mu", "sigma", "b"] && nrow(pn) == 1000
        @test pn.mu == post.mu && first.(pn.b) == post[:, "b.1"]
        @test dhmc_elapsed(pn) == dhmc_elapsed(r)
    end

    @testset "elapsed time" begin
        @test length(r.elapsed) == 2 && all(r.elapsed .> 0)
        @test dhmc_elapsed(r) == sum(r.elapsed)
        @test dhmc_elapsed(post) == dhmc_elapsed(r)
        @test dhmc_elapsed(post[:, ["mu", "sigma"]]) == dhmc_elapsed(r)
        @test ismissing(dhmc_elapsed(DataFrame(mu = [1.0])))
    end

    @testset "summaries" begin
        s = dhmc_summary(r)
        @test s.parameters == names(post)
        @test all(s.rhat .< 1.05)
        @test occursin("acceptance rate", sprint(show, tree_summary(r)))
        # The same from a table of draws, also with a computed column
        ps = copy(post)
        @test Matrix(dhmc_summary(ps; nchains = 2)[:, 2:end]) ≈ Matrix(s[:, 2:end])
        @test dhmc_summary(r, [:b, :mu]) == s[[3, 4, 1], :]
        @test dhmc_summary(ps, ["b.2"]; nchains = 2).parameters == ["b.2"]
        ps.two_mu = 2 .* ps.mu
        @test last(dhmc_summary(ps; nchains = 2).mean) ≈ 2 * s.mean[1]
    end

    @testset "names" begin
        flat_names = ARMDHMCPlutoSupport.flat_names
        # Matrices: column-major, as in CmdStan
        θ = TransformVariables.transform(as((S = as(Array, 2, 2),)), zeros(4))
        @test flat_names(θ) == ["S.1.1", "S.2.1", "S.1.2", "S.2.2"]
        # An empty vector has no names, and the names stay Strings
        θ0 = TransformVariables.transform(as((a = asℝ, b = as(Vector, 0))), zeros(1))
        @test flat_names(θ0) == ["a"] && flat_names(θ0) isa Vector{String}
    end

    @testset "loglik" begin
        ll = loglik(θ -> loglik_terms(m, θ), r)
        @test size(ll) == (1000, 50)
        @test ll[:, 7] ≈ logpdf.(Normal.(post.mu, post.sigma), m.y[7])
        @test isfinite(waic(ll).WAIC) && isfinite(psisloo(ll)[1])
    end

    @testset "init" begin
        ri = dhmc_sample(m, t; ndraws = 200, nchains = 1, rng = Xoshiro(3),
            init = (mu = 3.0, sigma = 1.0, b = [0.0, 0.0]))
        @test mean(posterior_df(ri).mu) ≈ 3 atol = 0.5
    end

    @testset "init per chain" begin
        # Two modes far apart: a chain stays in the one where it starts
        modes(θ) = log(pdf(Normal(-20, 1), θ.mu) + pdf(Normal(20, 1), θ.mu))
        ri = dhmc_sample(modes, as((; mu = asℝ)); ndraws = 200, nchains = 2, rng = Xoshiro(3),
            init = [(; mu = 20.0), (; mu = -20.0)])
        mu = draws_array(ri)[:, :, 1]
        @test all(mu[:, 1] .> 0) && all(mu[:, 2] .< 0)
        @test_throws ArgumentError dhmc_sample(m, t; nchains = 2, init = [(mu = 3.0, sigma = 1.0, b = [0.0, 0.0])])
    end

    @testset "delta" begin
        accepted(r) = tree_summary(r).a_mean
        high = dhmc_sample(m, t; nchains = 2, rng = Xoshiro(4), delta = 0.99)
        @test accepted(high) > 0.95 > accepted(r)
    end

    @testset "rejected steps" begin
        # Throws a DomainError where mu < 0, so also at about half of the random starting points
        f(θ) = logpdf(Normal(0, 1), θ.mu) + 0 * sqrt(θ.mu)
        rj = dhmc_sample(f, as((; mu = asℝ)); rng = Xoshiro(5), delta = 0.95)
        mu = posterior_df(rj).mu
        @test all(mu .>= 0)
        @test mean(mu) ≈ sqrt(2 / π) atol = 0.1
        @test_throws "starting point" dhmc_sample(θ -> sqrt(-1 - θ.mu^2), as((; mu = asℝ)))
        # Other errors are not hidden
        @test_throws UndefVarError dhmc_sample(θ -> θ.mu + undefined_name, as((; mu = asℝ)))
    end

    @testset "ReverseDiff" begin
        y = [1.2, 0.3, -0.4, 2.1, 0.9]
        mf(θ) = logpdf(Normal(0, 2), θ.mu) + logpdf(Exponential(1), θ.sigma) +
            sum(logpdf.(Normal(θ.mu, θ.sigma), y))
        tf = as((mu = asℝ, sigma = asℝ₊))
        rf = dhmc_summary(dhmc_sample(mf, tf; rng = Xoshiro(3)))
        rr = dhmc_summary(dhmc_sample(mf, tf; rng = Xoshiro(3), ad = :ReverseDiff))
        @test rr.mean ≈ rf.mean rtol = 0.05
    end

    @testset "as_interval" begin
        ti, ta = as((; r = as_interval(-1, 3))), as((; r = as(Real, -1, 3)))
        for x in (-1.3, 0.4)
            @test TransformVariables.transform(ti, [x]).r ≈ TransformVariables.transform(ta, [x]).r
            @test TransformVariables.transform_and_logjac(ti, [x])[2] ≈
                TransformVariables.transform_and_logjac(ta, [x])[2]
        end
        @test TransformVariables.inverse(ti, (; r = 2.0)) ≈ TransformVariables.inverse(ta, (; r = 2.0))
        @test_throws ArgumentError as_interval(1, 1)
        # r has a normal(1, 0.5) distribution, truncated (hardly) at -1 and 3
        f(θ) = logpdf(Normal(1, 0.5), θ.r)
        rr = posterior_df(dhmc_sample(f, ti; rng = Xoshiro(6), ad = :ReverseDiff)).r
        @test mean(rr) ≈ 1 atol = 0.05
        @test std(rr) ≈ 0.5 atol = 0.05
        # A compiled tape is not valid for a transformation or a model with a branch
        @test_throws "wrong gradient" dhmc_sample(θ -> logpdf(Normal(0, 1), θ.r), ta; ad = :ReverseDiff)
        g(θ) = θ.a > 0 ? -θ.a^2 : -5 * θ.a^2
        @test_throws "wrong gradient" dhmc_sample(g, as((; a = asℝ)); ad = :ReverseDiff)
    end

    @testset "OrderedVector" begin
        tord = as((c = OrderedVector(4),))
        x = [0.3, -1.0, 0.2, 0.5]
        c = TransformVariables.transform(tord, x).c
        @test c ≈ cumsum([0.3, exp(-1.0), exp(0.2), exp(0.5)])
        @test TransformVariables.inverse(tord, (c = c,)) ≈ x
        @test TransformVariables.transform_and_logjac(tord, x)[2] ≈ -1.0 + 0.2 + 0.5
        @test TransformVariables.dimension(tord) == 4
    end
end
