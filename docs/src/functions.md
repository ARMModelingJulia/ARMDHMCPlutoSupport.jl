```@meta
CurrentModule = ARMDHMCPlutoSupport
```

# Functions

The functions this package adds. Those of ARMModeling.jl are in [its documentation](https://armmodelingjulia.github.io/ARMModeling.jl/dev/functions/).

```@docs
ARMDHMCPlutoSupport
```

## Sampling

```@docs
dhmc_sample
DHMCResult
OrderedVector
as_interval
```

## Results

```@docs
posterior_df(::DHMCResult)
posterior_df(::Any, ::DHMCResult)
draws_array
dhmc_summary
tree_summary
dhmc_elapsed
loglik(::Any, ::DHMCResult)
```

## Comparison with Stan

```@docs
compare_with_stan
```
