using ARMDHMCPlutoSupport
using Test

# Before CmdStan.jl is loaded: the package works without it
@testset "Without CmdStan.jl" begin
    @test Base.get_extension(ARMDHMCPlutoSupport, :CmdStanExt) === nothing
    @test !isdefined(@__MODULE__, :StanModel)
    err = try
        compare_with_stan("m", "", nothing, DataFrame())
    catch e
        e
    end
    @test err isa MethodError
    @test occursin("using CmdStan", sprint(showerror, err))
end

using CmdStan

@testset "ARMDHMCPlutoSupport" begin
    @testset "Re-exports" begin
        for f in (:arm_datadir, :posterior_df, :model_summary, :compare_posteriors, :loglik,
                  :jitter, :CSV, :DataFrame, :Normal, :as, :asℝ₊, :mcmc_with_warmup)
            @test isdefined(@__MODULE__, f)
        end
        @test Base.get_extension(ARMDHMCPlutoSupport, :CmdStanExt) !== nothing
        @test isfile(arm_datadir("KidIQ", "kidiq.csv"))
    end
    include("test_dhmc.jl")
    include("test_kidiq.jl")
end
