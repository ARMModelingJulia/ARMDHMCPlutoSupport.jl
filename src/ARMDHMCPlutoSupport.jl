"""
    ARMDHMCPlutoSupport

The package the ARMDHMCPluto notebooks load (Gelman and Hill, *Data Analysis Using
Regression and Multilevel/Hierarchical Models*, with the models of the ARMCmdStanPluto
notebooks translated to DynamicHMC.jl).

It re-exports ARMModeling.jl (the datasets and the functions the notebook projects share),
DynamicHMC.jl, TransformVariables.jl and the LogDensityProblems packages a translated model
needs, and adds the DynamicHMC code: `dhmc_sample`, `posterior_df` and `loglik` of its
results, `dhmc_summary`, `tree_summary`, `OrderedVector` and
`as_interval`.

Running the Stan version of a model next to its translation (`compare_with_stan`) needs
`using CmdStan`.
"""
module ARMDHMCPlutoSupport

using Reexport

@reexport using ARMModeling
@reexport using DynamicHMC, LogDensityProblems, TransformVariables, TransformedLogDensities

import ARMModeling: posterior_df, loglik
using LogDensityProblemsAD: ADgradient
using MCMCDiagnosticTools: ess_rhat
import ForwardDiff
import ReverseDiff

# Translated models: sampling with DynamicHMC.jl and its results
include("dhmc/sampling.jl")
include("dhmc/results.jl")
include("dhmc/loglik.jl")
include("dhmc/ordered.jl")
include("dhmc/interval.jl")

# compare_with_stan, implemented in the CmdStan extension
include("stan/stubs.jl")

function __init__()
    Base.Experimental.register_error_hint(cmdstan_error_hint, MethodError)
end

export
    DHMCResult,
    dhmc_sample,
    draws_array,
    dhmc_summary,
    tree_summary,
    dhmc_elapsed,
    OrderedVector,
    as_interval,
    compare_with_stan

end # module
