# Docs build script for Documenter.jl
# Render plots without opening GUI windows on CI or local docs builds.
ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
using KPMru
using Documenter

makedocs(
    sitename = "KPMru",
    format   = Documenter.HTML(edit_link="main"),
    modules  = [KPMru],
    pages    = [
        "Getting started" => "index.md",
        "How KPM works" => "theory.md",
        "Tutorials" => "tutorials.md",
        "API reference" => "api.md",
    ],
    build    = joinpath("build", "dev"),
)
