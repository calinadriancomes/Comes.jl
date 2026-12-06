# setup_docs.jl — the environment of the manual: Documenter.jl and this copy of the package.
# Run once, from the package directory: julia --startup-file=no docs/setup_docs.jl
using Pkg
Pkg.activate(@__DIR__)
Pkg.develop(path = joinpath(@__DIR__, ".."))
Pkg.add("Documenter")
Pkg.instantiate()
using Documenter
println("Documenter ", pkgversion(Documenter))
