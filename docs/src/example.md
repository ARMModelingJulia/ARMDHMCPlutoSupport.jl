# Example

The regression of a child's test score on the mother's IQ score, from section 3.1. In Stan it is:

```stan
data { int N; vector[N] x; vector[N] y; }
parameters { real a; real b; real<lower=0> sigma; }
model { y ~ normal(a + b * x, sigma); }
```

For DynamicHMC.jl, a struct holds the data, and calling it with the parameters `θ` returns the log density. The transformation has the constraints of the `parameters` block:

```julia
using CairoMakie
using ARMDHMCPlutoSupport     # ARMModeling.jl and DynamicHMC.jl

kidiq = CSV.read(arm_datadir("KidIQ", "kidiq.csv"), DataFrame)

struct OnePredictor
    y::Vector{Float64}
    x::Vector{Float64}
end

function (m::OnePredictor)(θ)
    (; a, b, sigma) = θ
    sum(logpdf(Normal(a + b * m.x[i], sigma), m.y[i]) for i in eachindex(m.y))
end

t = as((a = asℝ, b = asℝ, sigma = asℝ₊))

fit = dhmc_sample(OnePredictor(kidiq.kid_score, kidiq.mom_iq), t)
dhmc_summary(fit)

post = posterior_df(fit)
model_summary(post, [:a, :b, :sigma])
trankplot(post, "b")
```

A prior is a term of the log density: `b ~ normal(0, 1)` becomes `logpdf(Normal(0, 1), b)`.
