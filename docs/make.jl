# make.jl — the manual of Comes.jl (Documenter.jl).
# HTML: julia --project=docs docs/make.jl          → docs/build/index.html   (once before: julia docs/setup_docs.jl)
# PDF:  julia --project=docs docs/make.jl pdf      writes the LaTeX source; xelatex compiles it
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

if all(f -> isfile(joinpath(SHARED, f)), SHARED_PAGES)          # inside the COMES project: regenerate the pages
    mkpath(GEN)
    for f in SHARED_PAGES
        write(joinpath(GEN, f), documenter_math(read(joinpath(SHARED, f), String)))
    end
else                                                             # the package's own repository: the pages are shipped
    all(f -> isfile(joinpath(GEN, f)), SHARED_PAGES) || error("the shared chapters are missing from docs/src/shared/")
end

const PDF = "pdf" in ARGS
makedocs(
    sitename = "Comes.jl",
    authors = "Calin-Adrian Comes",
    modules = [Comes],
    format = PDF ? Documenter.LaTeX(platform = "none") : Documenter.HTML(prettyurls = false),
    pages = ["Home" => "index.md",
             "The model" => "shared/model.md",
             "Getting started" => "tutorial.md",
             "Reference" => "api.md",
             "Function index across languages" => "shared/functions.md",
             "References" => "shared/references.md"],
    doctest = "fix" in ARGS ? :fix : true,          # "fix": write the computed outputs into the sources (review them)
    checkdocs = :exports,
    remotes = nothing,                                # no public repository yet (set repo = ... after publishing)
)
