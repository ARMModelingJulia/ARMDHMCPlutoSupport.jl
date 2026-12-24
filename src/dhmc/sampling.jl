# Sampling a translated model with DynamicHMC.jl, and the diagnostics of the result.

"""
The result of [`dhmc_sample`](@ref): the transformation, the parameter names
in Stan's column order, one DynamicHMC result per chain and the elapsed time
of each chain in seconds (warmup included).
"""
struct DHMCResult{T,R}
    transformation::T
    names::Vector{String}
    chains::Vector{R}
    elapsed::Vector{Float64}
end

"""
    dhmc_sample(model, t; ndraws = 1000, nchains = 4, rng = default_rng(),
                ad = :ForwardDiff, reporter = NoProgressReport(),
                warmup_stages = default_warmup_stages(), init = nothing) -> DHMCResult

Sample `model` (a callable returning the log density for a NamedTuple of
parameters) with DynamicHMC's NUTS, using transformation `t` for the
constraints. The Jacobian of `t` is added by `TransformedLogDensity`, so the
model itself is written on the constrained scale, as in Stan.

Chains run one after another; `ndraws` is per chain, after warmup. The
elapsed time of each chain is kept in `elapsed` (see [`dhmc_elapsed`](@ref));
the first chain of a model also includes Julia's compilation of its code.

`init` is a NamedTuple of starting values for the parameters, as Stan's
`init`; every chain starts there. By default DynamicHMC draws a random starting
point on the unconstrained scale for each chain.

`ad` is the automatic differentiation backend. The default, ForwardDiff, is
fastest for models with up to a few dozen parameters. `ad = :ReverseDiff` uses
ReverseDiff with a compiled tape, which is much faster for models with
hundreds of parameters; a compiled tape is only valid when the log density has
no `if`s or loops whose path depends on the parameter values.
"""
function dhmc_sample(model, t; ndraws::Integer = 1000, nchains::Integer = 4,
        rng::AbstractRNG = Random.default_rng(), ad = :ForwardDiff,
        reporter = NoProgressReport(),
        warmup_stages = default_warmup_stages(), init = nothing)
    ℓ = TransformedLogDensity(t, model)
    # ReverseDiff with a compiled tape: much faster for models with many parameters,
    # valid when the log density has no branches that depend on the parameter values
    ∇ℓ = ad === :ReverseDiff ?
        ADgradient(:ReverseDiff, ℓ; compile = Val(true), x = zeros(TransformVariables.dimension(t))) :
        ADgradient(ad, ℓ)
    initialization = isnothing(init) ? () :
        (q = collect(Float64, TransformVariables.inverse(t, init)),)
    elapsed = Float64[]
    chains = map(1:nchains) do _
        t0 = time_ns()
        ch = mcmc_with_warmup(rng, ∇ℓ, ndraws; reporter, warmup_stages, initialization)
        push!(elapsed, (time_ns() - t0) / 1e9)
        ch
    end
    x = first(chains).posterior_matrix[:, 1]
    names = flat_names(TransformVariables.transform(t, x))
    DHMCResult(t, names, chains, elapsed)
end

# Stan-style column names: "mu", "b.1", "S.1.2" (column-major, like CmdStan).
flat_names(θ::NamedTuple) =
    reduce(vcat, [flat_names(string(k), v) for (k, v) in pairs(θ)]; init = String[])
flat_names(name, ::Real) = String[name]
flat_names(name, v::AbstractArray) =
    String[join((name, Tuple(i)...), ".") for i in vec(CartesianIndices(v))]

flat_values(θ::NamedTuple) =
    reduce(vcat, [flat_values(v) for v in values(θ)]; init = Float64[])
flat_values(x::Real) = [x]
flat_values(v::AbstractArray) = vec(collect(v))

"""
    draws_array(r::DHMCResult) -> Array{Float64,3}

The draws on the constrained scale as a `draws × chains × parameters` array,
parameters in the order of `r.names`.
"""
function draws_array(r::DHMCResult)
    nd = size(first(r.chains).posterior_matrix, 2)
    A = Array{Float64}(undef, nd, length(r.chains), length(r.names))
    for (c, ch) in enumerate(r.chains), d in 1:nd
        A[d, c, :] = flat_values(TransformVariables.transform(r.transformation, ch.posterior_matrix[:, d]))
    end
    A
end

"""
    dhmc_summary(r::DHMCResult) -> DataFrame

Mean, standard deviation, bulk ESS and R̂ per parameter element.
"""
function dhmc_summary(r::DHMCResult)
    A = draws_array(r)
    res = ess_rhat(A)
    DataFrame(parameters = r.names,
              mean = vec(mean(A; dims = (1, 2))),
              std = [std(vec(A[:, :, p])) for p in axes(A, 3)],
              ess = res.ess, rhat = res.rhat)
end

"""
    dhmc_summary(post::DataFrame; nchains = 4) -> DataFrame

The same summary for a table of draws with the chains stacked, as
`posterior_df(r)` returns it, so columns computed from the draws (transformed
parameters, generated quantities) can be summarized too.
"""
function dhmc_summary(post::DataFrame; nchains::Integer = 4)
    n = nrow(post) ÷ nchains
    A = reshape(Matrix{Float64}(post), n, nchains, ncol(post))
    res = ess_rhat(A)
    DataFrame(parameters = names(post),
              mean = vec(mean(A; dims = (1, 2))),
              std = [std(vec(A[:, :, p])) for p in axes(A, 3)],
              ess = res.ess, rhat = res.rhat)
end

"""
    tree_summary(r::DHMCResult)

DynamicHMC's summary of the NUTS tree statistics (acceptance rate, tree
depth, divergences), over all chains.
"""
tree_summary(r::DHMCResult) =
    DynamicHMC.Diagnostics.summarize_tree_statistics(
        reduce(vcat, [ch.tree_statistics for ch in r.chains]))

"""
    dhmc_elapsed(r::DHMCResult) -> Float64
    dhmc_elapsed(post::DataFrame) -> Union{Float64, Missing}

The elapsed time in seconds of all chains of a DynamicHMC run (they run one
after another). `posterior_df(r)` keeps it as the metadata `"dhmc_elapsed"`
of the DataFrame, so it can be found from the draws; `missing` for a DataFrame
without it, e.g. draws from a prior.
"""
dhmc_elapsed(r::DHMCResult) = sum(r.elapsed)
dhmc_elapsed(post::DataFrame) = metadata(post, "dhmc_elapsed", missing)
