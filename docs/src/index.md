# ARMDHMCPlutoSupport.jl

The support package of the [ARMDHMCPluto.jl](https://github.com/ARMModelingJulia/ARMDHMCPluto.jl) notebooks, which work through Gelman and Hill's *Data Analysis Using Regression and Multilevel/Hierarchical Models* with [DynamicHMC.jl](https://github.com/tpapp/DynamicHMC.jl) and [Pluto](https://plutojl.org). It re-exports [ARMModeling.jl](https://github.com/ARMModelingJulia/ARMModeling.jl), the shared base of the ARM notebook projects, and DynamicHMC.jl, and adds the functions that sample a model and summarize the draws.

To work through the book, you don't install this package yourself: use the notebook project, which depends on it.

* [Contents](@ref): what the package gives a notebook;
* [Example](@ref): the regression of a child's test score on the mother's IQ score;
* [Functions](@ref): the docstrings.

## License

The code in this package is released under the [MIT License](https://github.com/ARMModelingJulia/ARMDHMCPlutoSupport.jl/blob/main/LICENSE.md). The datasets come with ARMModeling.jl and remain under the terms of their original sources.
