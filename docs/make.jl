# make.jl — the manual of Comes.jl (Documenter.jl).
# HTML: julia --project=docs docs/make.jl          → docs/build/index.html   (once before: julia docs/setup_docs.jl)
# PDF:  julia --project=docs docs/make.jl pdf      writes the LaTeX source; xelatex compiles it
# On GitHub Actions (.github/workflows/CI.yml) the HTML manual of the package's repository is deployed to GitHub Pages:
# https://calinadriancomes.github.io/Comes.jl/ (dev: the main branch; stable: the latest registered version).
# The chapters on the model, the function index and the references are shared with the Python and R manuals. In the
# package's own repository they are shipped ready in docs/src/shared/. In the COMES project they are regenerated here
# from docs/shared/*.md at the root of the project, their $…$ math converted to Documenter's syntax.
using Documenter, Comes

const SHARED = joinpath(@__DIR__, "..", "..", "..", "docs", "shared")
const GEN = joinpath(@__DIR__, "src", "shared")
const SHARED_PAGES = ("model.md", "functions.md", "references.md")

"""Dollar math (myst, R Markdown) → Documenter math: \$\$…\$\$ → ```math``` blocks, \$…\$ → ``…``."""
function documenter_math(s::AbstractString)
    s = replace(s, r"\$\$(.+?)\$\$"s => m -> "```math\n" * strip(m[3:end-2]) * "\n```")
    return replace(s, r"\$([^\$\n]+?)\$" => s"``\1``")
end

const IN_PROJECT = all(f -> isfile(joinpath(SHARED, f)), SHARED_PAGES)
if IN_PROJECT                                                    # inside the COMES project: regenerate the pages
    mkpath(GEN)
    for f in SHARED_PAGES
        write(joinpath(GEN, f), documenter_math(read(joinpath(SHARED, f), String)))
    end
else                                                             # the package's own repository: the pages are shipped
    all(f -> isfile(joinpath(GEN, f)), SHARED_PAGES) || error("the shared chapters are missing from docs/src/shared/")
end

const PDF = "pdf" in ARGS
const SITE = "https://calinadriancomes.github.io/Comes.jl/"
# Source links: to the package's repository when built there; none inside the COMES project (another repository).
const SOURCES = IN_PROJECT ? (; remotes = nothing) : (; repo = Remotes.GitHub("calinadriancomes", "Comes.jl"))
makedocs(;
    sitename = "Comes.jl",
    authors = "Calin-Adrian Comes",
    modules = [Comes],
    format = PDF ? Documenter.LaTeX(platform = "none") :
             Documenter.HTML(prettyurls = get(ENV, "CI", nothing) == "true", canonical = SITE * "stable/"),
    pages = ["Home" => "index.md",
             "The model" => "shared/model.md",
             "Getting started" => "tutorial.md",
             "Reference" => "api.md",
             "Function index across languages" => "shared/functions.md",
             "References" => "shared/references.md"],
    doctest = "fix" in ARGS ? :fix : true,          # "fix": write the computed outputs into the sources (review them)
    checkdocs = :exports,
    SOURCES...,
)

# Deployment happens only on GitHub Actions (elsewhere deploydocs reports that it skips).
if !PDF && !IN_PROJECT
    deploydocs(repo = "github.com/calinadriancomes/Comes.jl.git", devbranch = "main", push_preview = false)
end
