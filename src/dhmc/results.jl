# DynamicHMC results in the layout the notebooks use for CmdStan.jl fits.

"""
    posterior_df(r::DHMCResult; nested = false) -> DataFrame

The draws as a `DataFrame` with one column per parameter element, chains
stacked; the same layout as `posterior_df` of a CmdStan.jl fit, so
`model_summary` and the plotting code work unchanged. The elapsed time of the
run is kept as the metadata `"dhmc_elapsed"` (see [`dhmc_elapsed`](@ref)).

With `nested = true` there is one column per parameter, and the elements of a column are
vectors or matrices for a parameter that is one.
"""
function posterior_df(r::DHMCResult; nested::Bool = false)
    if nested
        df = DataFrame([TransformVariables.transform(r.transformation, q)
                        for ch in r.chains for q in eachcol(ch.posterior_matrix)])
        return metadata!(df, "dhmc_elapsed", dhmc_elapsed(r); style = :note)
    end
    A = draws_array(r)
    nd, nc, np = size(A)
    df = DataFrame(reshape(A, nd * nc, np), r.names)
    metadata!(df, "dhmc_elapsed", dhmc_elapsed(r); style = :note)
end

"""
    posterior_df(f, r::DHMCResult) -> DataFrame

The draws with the quantities of `f` added as columns, after the parameters. `f` gets the
NamedTuple `θ` of parameters of a draw and returns a NamedTuple, as Stan's
`transformed parameters` and `generated quantities` blocks do. A vector or matrix gives a
column for each element (`"b.1"`, `"b.2"`, …).

### Example
```julia
post = posterior_df(r) do θ
    b = R_inv * θ.theta
    (; b, a = θ.a_c - dot(x_mean, b))
end
```
"""
function posterior_df(f, r::DHMCResult)
    df = posterior_df(r)
    extra = [f(TransformVariables.transform(r.transformation, q))
             for ch in r.chains for q in eachcol(ch.posterior_matrix)]
    names = flat_names(first(extra))
    values = reduce(hcat, flat_values.(extra))
    for (name, column) in zip(names, eachrow(values))
        df[!, name] = collect(column)
    end
    df
end
