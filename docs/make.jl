using ARMDHMCPlutoSupport, Documenter

makedocs(
    sitename = "ARMDHMCPlutoSupport.jl",
    authors = "Rob J Goedman and contributors.",
    modules = [ARMDHMCPlutoSupport],
    checkdocs = :exports,
    repo = Remotes.GitHub("ARMModelingJulia", "ARMDHMCPlutoSupport.jl"),
    format = Documenter.HTML(prettyurls = haskey(ENV, "GITHUB_ACTIONS"), edit_link = "main"),
    pages = ["Home" => "index.md", "Contents" => "contents.md", "Example" => "example.md",
        "Functions" => "functions.md"],
)

deploydocs(
    repo = "github.com/ARMModelingJulia/ARMDHMCPlutoSupport.jl.git",
    devbranch = "main",
    push_preview = true,
)
