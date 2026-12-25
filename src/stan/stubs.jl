# compare_with_stan is implemented in the CmdStan extension (ext/CmdStanExt.jl),
# loaded with `using CmdStan`. Without CmdStan.jl it has no methods; an error hint
# (see `cmdstan_error_hint`, registered in `__init__`) says to load it.

"""
    compare_with_stan(name, prog, data, post; method = Sample(),
                      params = Symbol.(names(post)), kwargs...)
        -> (comparison, timing, fit, model)

Compile the Stan program `prog` and run it with CmdStan.jl (`kwargs` go to
`stan`, e.g. `seed` or `init`), then compare its posterior with the DynamicHMC
draws `post` (see `compare_posteriors`).

* `comparison`: the `compare_posteriors` table, with a first column `model = name`.
* `timing`: a NamedTuple of elapsed seconds, a row of a timing table:
  * `dhmc_s`: the DynamicHMC run, chains one after another (`dhmc_elapsed(post)`;
    `missing` when `post` has no time).
  * `stan_s`: the CmdStan run, chains in parallel.
  * `stan_chains_s`: Stan's own time of the chains (warmup and sampling), summed:
    the time the chains would take one after another, as `dhmc_s`.
  * `stan_compile_s`: compiling the Stan program; close to 0 when CmdStan.jl
    reuses an executable it built earlier.
* `fit`: the CmdStan.jl result; `model`: the compiled `StanModel`.

`prog` can also be a `StanModel`, for example the `model` of an earlier result, to compare
several fits of one program without compiling it again.

Implemented in the CmdStan extension: needs `using CmdStan` and a CmdStan installation.
"""
function compare_with_stan end

const CMDSTAN_FUNCTIONS = (:compare_with_stan,)

function cmdstan_error_hint(io, exc, argtypes, kwargs)
    f = exc.f
    if f isa Function && nameof(f) in CMDSTAN_FUNCTIONS && parentmodule(f) === (@__MODULE__) &&
            Base.get_extension((@__MODULE__), :CmdStanExt) === nothing
        print(io, "\n$(nameof(f)) needs CmdStan.jl: load it with `using CmdStan` ",
            "(running a Stan model also needs a CmdStan installation).")
    end
end
