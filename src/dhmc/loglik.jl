# Pointwise log likelihoods, for `lppd`, `psisloo` and `waic`.

"""
    loglik(f, r::DHMCResult) -> Matrix{Float64}

The pointwise log likelihood, draws × observations: row `s` is `f(θ)` for draw `s`,
with `θ` the NamedTuple of parameters of that draw. `f` returns the log likelihood of
each observation, as a `log_lik` vector in a Stan program's `generated quantities`
does. The draws are in the order of `posterior_df(r)` (chains stacked).

The result can be passed to `lppd`, `psisloo` and `waic`.

### Example
```julia
ll = loglik(θ -> logpdf.(Normal.(θ.a .+ θ.b .* x, θ.sigma), y), r)
waic(ll)
```
"""
function loglik(f, r::DHMCResult)
    rows = [f(TransformVariables.transform(r.transformation, q))
            for ch in r.chains for q in eachcol(ch.posterior_matrix)]
    Matrix{Float64}(permutedims(reduce(hcat, rows)))
end
