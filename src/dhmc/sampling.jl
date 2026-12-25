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

# As in Stan, a step to parameter values where the model throws a `DomainError` (such as a
# standard deviation that overflows to `Inf`, or `NaN`) is rejected: the log density is -Inf there.
struct RejectDomainErrors{L}
    ℓ::L
end

LogDensityProblems.capabilities(::Type{RejectDomainErrors{L}}) where {L} =
    LogDensityProblems.capabilities(L)
LogDensityProblems.dimension(p::RejectDomainErrors) = LogDensityProblems.dimension(p.ℓ)
function LogDensityProblems.logdensity_and_gradient(p::RejectDomainErrors, q)
    try
        LogDensityProblems.logdensity_and_gradient(p.ℓ, q)
    catch e
        e isa DomainError || rethrow()
        (-Inf, zeros(length(q)))
    end
end

# A random starting point on the unconstrained scale, uniform between -2 and 2. As in Stan,
# up to 100 points are tried until the log density and its gradient are finite.
function random_start(rng, ∇ℓ)
    for _ in 1:100
        q = 4 .* rand(rng, LogDensityProblems.dimension(∇ℓ)) .- 2
        ℓq, g = LogDensityProblems.logdensity_and_gradient(∇ℓ, q)
        isfinite(ℓq) && all(isfinite, g) && return q
    end
    error("No starting point with a finite log density and gradient in 100 attempts. " *
          "Check the model, or set starting values with `init`.")
end

# Compare the gradient of the compiled tape with that of a newly recorded one. They differ if
# the log density takes another branch at `q` than where the tape was recorded.
function check_tape(ℓ, ∇ℓ, q)
    ℓq, g = LogDensityProblems.logdensity_and_gradient(∇ℓ, q)
    isfinite(ℓq) && all(isfinite, g) || return
    new = try
        ReverseDiff.gradient(x -> LogDensityProblems.logdensity(ℓ, x), q)
    catch e
        e isa DomainError || rethrow()
        return
    end
    isapprox(g, new; rtol = 1e-6) || throw(ArgumentError(
        "`ad = :ReverseDiff` gives a wrong gradient for this model: its log density has a " *
        "branch that depends on the parameters. Use `as_interval(a, b)` in the place of " *
        "`as(Real, a, b)`, or `ad = :ForwardDiff`."))
    return
end

"""
    dhmc_sample(model, t; ndraws = 1000, nchains = 4, delta = 0.8, init = nothing,
                ad = :ForwardDiff, rng = default_rng(), reporter = NoProgressReport(),
                warmup_stages = …) -> DHMCResult

Sample `model` (a callable returning the log density for a NamedTuple of
parameters) with DynamicHMC's NUTS, using transformation `t` for the
constraints. The Jacobian of `t` is added by `TransformedLogDensity`, so the
model itself is written on the constrained scale, as in Stan.

Chains run one after another; `ndraws` is per chain, after warmup. The
elapsed time of each chain is kept in `elapsed` (see [`dhmc_elapsed`](@ref));
the first chain of a model also includes Julia's compilation of its code.

`delta` is the target acceptance rate of the warmup, as Stan's `delta`. A value closer to 1
gives smaller steps, which prevents divergences. `warmup_stages` replaces the whole warmup
(see `DynamicHMC.default_warmup_stages`); `delta` is not used then.

`init` is a NamedTuple of starting values for the parameters, as Stan's
`init`; every chain starts there. A vector of NamedTuples has the starting values of each
chain. By default each chain starts at a random point on the unconstrained scale, uniform
between -2 and 2, as in Stan.

As in Stan, steps to parameter values where the model throws a `DomainError` are rejected.

`ad` is the automatic differentiation backend. The default, ForwardDiff, is
fastest for models with up to a few dozen parameters. `ad = :ReverseDiff` uses
ReverseDiff with a compiled tape, which is much faster for models with
hundreds of parameters; a compiled tape is only valid when the log density has
no `if`s or loops whose path depends on the parameter values. That also holds for the
transformation: use [`as_interval`](@ref)`(a, b)` in the place of `as(Real, a, b)`, which has
such a branch. Each chain first checks the gradient at two points, and throws an error if the
compiled tape is not valid there.
"""
function dhmc_sample(model, t; ndraws::Integer = 1000, nchains::Integer = 4,
        rng::AbstractRNG = Random.default_rng(), ad = :ForwardDiff,
        reporter = NoProgressReport(), delta::Real = 0.8,
        warmup_stages = default_warmup_stages(;
            stepsize_adaptation = DualAveraging(; δ = Float64(delta))),
        init = nothing)
    init isa AbstractVector && length(init) != nchains &&
        throw(ArgumentError("`init` has starting values for $(length(init)) chains, not $nchains"))
    ℓ = TransformedLogDensity(t, model)
    # ReverseDiff with a compiled tape: much faster for models with many parameters,
    # valid when the log density has no branches that depend on the parameter values
    ∇ℓ = RejectDomainErrors(ad === :ReverseDiff ?
        ADgradient(:ReverseDiff, ℓ; compile = Val(true), x = zeros(TransformVariables.dimension(t))) :
        ADgradient(ad, ℓ))
    start(chain) =
        isnothing(init) ? random_start(rng, ∇ℓ) :
        collect(Float64, TransformVariables.inverse(t, init isa AbstractVector ? init[chain] : init))
    check(q) = ad === :ReverseDiff && check_tape(ℓ, ∇ℓ, q)
    elapsed = Float64[]
    chains = map(1:nchains) do chain
        t0 = time_ns()
        q = start(chain)
        check(q); check(-q)
        initialization = (; q)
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
    dhmc_summary(r::DHMCResult, pars = nothing) -> DataFrame
    dhmc_summary(post::DataFrame, pars = nothing; nchains = 4) -> DataFrame

Mean, standard deviation, bulk ESS and R̂ per parameter element. The second method does the
same for a table of draws with the chains stacked, as `posterior_df(r)` returns it, so
columns computed from the draws (transformed parameters, generated quantities) can be
summarized too.

`pars` (Symbols or Strings) selects parameters. A name selects the scalar of that name and
every element of a container (`:b` selects `"b.1"`, `"b.2"`, …), in the order of `pars`.
"""
dhmc_summary(r::DHMCResult, pars = nothing) =
    summary_df(draws_array(r), r.names, pars)
function dhmc_summary(post::DataFrame, pars = nothing; nchains::Integer = 4)
    A = reshape(Matrix{Float64}(post), nrow(post) ÷ nchains, nchains, ncol(post))
    summary_df(A, names(post), pars)
end

function summary_df(A, names, pars)
    if !isnothing(pars)
        i = reduce(vcat, [findall(n -> n == p || startswith(n, p * "."), names)
                          for p in string.(pars)]; init = Int[])
        A, names = A[:, :, i], names[i]
    end
    res = ess_rhat(A)
    DataFrame(parameters = names,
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
