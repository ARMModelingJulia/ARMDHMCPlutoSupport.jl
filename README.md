# ARMDHMCPlutoSupport.jl

![Lifecycle](https://img.shields.io/badge/lifecycle-active-green.svg)
[![Docs stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://armmodelingjulia.github.io/ARMDHMCPlutoSupport.jl/stable)
[![Docs dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://armmodelingjulia.github.io/ARMDHMCPlutoSupport.jl/dev)
[![CI](https://github.com/ARMModelingJulia/ARMDHMCPlutoSupport.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/ARMModelingJulia/ARMDHMCPlutoSupport.jl/actions/workflows/CI.yml)
[![Coverage](https://codecov.io/gh/ARMModelingJulia/ARMDHMCPlutoSupport.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/ARMModelingJulia/ARMDHMCPlutoSupport.jl)

The support package of the [ARMDHMCPluto.jl](https://github.com/ARMModelingJulia/ARMDHMCPluto.jl) notebooks, which work through Gelman and Hill's *Data Analysis Using Regression and Multilevel/Hierarchical Models* with [DynamicHMC.jl](https://github.com/tpapp/DynamicHMC.jl) and [Pluto](https://plutojl.org). It re-exports [ARMModeling.jl](https://github.com/ARMModelingJulia/ARMModeling.jl), the shared base of the ARM notebook projects, and the packages a model needs: DynamicHMC.jl, TransformVariables.jl, LogDensityProblems.jl and TransformedLogDensities.jl. It adds the functions that sample a model and summarize the draws.

The models are translations of the Stan models in [ARMCmdStanPluto.jl](https://github.com/ARMModelingJulia/ARMCmdStanPluto.jl). Stan is not needed, except to check a translation: `compare_with_stan` becomes available with `using CmdStan`.

## Usage

To work through the book, you don't install this package yourself: use the [ARMDHMCPluto.jl](https://github.com/ARMModelingJulia/ARMDHMCPluto.jl) notebooks. Their project depends on this package, and each notebook loads it with one `using` line.

## Installation (for updates or maintenance)

The package is not registered yet. It expects ARMModeling.jl in the folder next to it, as in `~/.julia/dev/ARMModeling` and `~/.julia/dev/ARMDHMCPlutoSupport`:

```julia
using Pkg
Pkg.develop(path = expanduser("~/.julia/dev/ARMModeling"))
Pkg.develop(path = expanduser("~/.julia/dev/ARMDHMCPlutoSupport"))
```

Julia 1.11 or later. The tests that compare with Stan run only when the environment variable `CMDSTAN` is set to the folder of a [CmdStan](https://mc-stan.org/docs/cmdstan-guide/installation.html) installation (≥ 2.40).

## Documentation

* [Contents](https://armmodelingjulia.github.io/ARMDHMCPlutoSupport.jl/dev/contents/): what the package gives a notebook, with the Stan counterparts;
* [Example](https://armmodelingjulia.github.io/ARMDHMCPlutoSupport.jl/dev/example/): the regression of a child's test score on the mother's IQ score;
* [Functions](https://armmodelingjulia.github.io/ARMDHMCPlutoSupport.jl/dev/functions/): the docstrings.

## License

The code in this package is released under the [MIT License](LICENSE.md). The datasets come with ARMModeling.jl and remain under the terms of their original sources.

## Acknowledgements

The functions were copied from [StatisticalRethinkingDHMCPlutoSupport.jl](https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingDHMCPlutoSupport.jl) and adapted. DynamicHMC.jl, TransformVariables.jl and the LogDensityProblems packages are by Tamás K. Papp and contributors.

## Questions and issues

Please open an [issue](https://github.com/ARMModelingJulia/ARMDHMCPlutoSupport.jl/issues) for problems or questions. Pull requests are welcome.
