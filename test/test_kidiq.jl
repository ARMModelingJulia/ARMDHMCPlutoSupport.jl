# Section 3.1: kid_score ~ mom_iq, with flat priors
struct KidIQ
    x::Vector{Float64}
    y::Vector{Float64}
end

(m::KidIQ)(θ) = sum(logpdf(Normal(θ.a + θ.b * x, θ.sigma), y) for (x, y) in zip(m.x, m.y))

@testset "Section 3.1: kid_score ~ mom_iq" begin
    kidiq = CSV.read(arm_datadir("KidIQ", "kidiq.csv"), DataFrame)
    t = as((a = asℝ, b = asℝ, sigma = asℝ₊))
    r = dhmc_sample(KidIQ(kidiq.mom_iq, kidiq.kid_score), t; rng = Xoshiro(1))
    post = posterior_df(r)
    @test names(post) == ["a", "b", "sigma"]
    @test all(dhmc_summary(r).rhat .< 1.02)
    # The book's fit: 26 + 0.6 mom_iq, residual sd 18.3
    @test mean(post.a) ≈ 25.8 atol = 1.0
    @test mean(post.b) ≈ 0.61 atol = 0.02
    @test mean(post.sigma) ≈ 18.3 atol = 0.3

    if haskey(ENV, "CMDSTAN")
        prog = "
            data { int N; vector[N] x; vector[N] y; }
            parameters { real a; real b; real<lower=0> sigma; }
            model { y ~ normal(a + b * x, sigma); }"
        res = compare_with_stan("kidiq.test", prog,
            (N = nrow(kidiq), x = kidiq.mom_iq, y = kidiq.kid_score), post; seed = 1)
        @test res.comparison.model == fill("kidiq.test", 3)
        @test all(abs.(res.comparison.z) .< 0.15)
        @test res.timing.model == "kidiq.test"
        @test res.timing.dhmc_s == dhmc_elapsed(post)
        @test res.timing.stan_s > 0 && res.timing.stan_chains_s > 0 && res.timing.stan_compile_s >= 0
        @test res.model isa StanModel
        # A second fit with the same program
        again = compare_with_stan("again", res.model,
            (N = nrow(kidiq), x = kidiq.mom_iq, y = kidiq.kid_score), post; seed = 2)
        @test again.model === res.model && again.timing.stan_compile_s == 0
    else
        @info "CMDSTAN not set: skipping the comparison with Stan"
    end
end
