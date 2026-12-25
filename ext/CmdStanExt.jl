module CmdStanExt

# The part of ARMDHMCPlutoSupport that needs CmdStan.jl, loaded
# with `using CmdStan` (in the notebooks: when `compare_stan` is true). The
# methods for CmdStan.jl results (posterior_df, fit_summary, distr, loglik) are in
# ARMModeling.jl's own CmdStan extension.

using ARMDHMCPlutoSupport
using ARMDHMCPlutoSupport: dhmc_elapsed
import ARMDHMCPlutoSupport: compare_with_stan
using ARMDHMCPlutoSupport.DataFrames: DataFrame, insertcols!
using CmdStan: StanModel, Sample, stan, stan_metadata

function compare_with_stan(name::AbstractString, prog::AbstractString, data, post::DataFrame; kwargs...)
    stan_name = replace(name, r"[^A-Za-z0-9_]" => "_") * "s"
    compile_s = @elapsed sm = StanModel(stan_name, prog)
    compare_with_stan(name, sm, data, post; compile_s, kwargs...)
end

function compare_with_stan(name::AbstractString, sm::StanModel, data, post::DataFrame;
        method = Sample(), params = Symbol.(names(post)), compile_s = 0.0, kwargs...)
    stan_s = @elapsed fit = stan(sm, method; data, kwargs...)
    comparison = insertcols!(compare_posteriors(post, posterior_df(fit), params;
        labels = ("dhmc", "stan")), 1, :model => name)
    chains_s = sum(t -> get(t, "Total", get(t, "Warm-up", 0.0) + get(t, "Sampling", 0.0)),
        stan_metadata(fit).timing; init = 0.0)
    timing = (model = String(name), dhmc_s = dhmc_elapsed(post), stan_s = stan_s,
        stan_chains_s = chains_s, stan_compile_s = compile_s)
    (; comparison, timing, fit, model = sm)
end

end # module
