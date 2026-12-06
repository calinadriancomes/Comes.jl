# data.jl — the cohort format (counting-process rows) and the gap arrays
# RO: formatul cohortei (rânduri start/stop/event pe subiect) și intervalele complete / cenzurate.

"""
    RecurrentData(id, start, stop, event, X[, names])

A cohort of recurrent events in counting-process form: one row per (start, stop] interval, ordered by subject and
time, with `event = true` when the interval ends with an event and `false` when it ends with censoring. `X` is
rows × p (the covariates of the subject, repeated on its rows) and `names` the covariate names (default `x1`, `x2`, …).
The same format as the Python package (`id`, `start`, `stop`, `event`, `X`, `covariates`).

# Fields
- `id::Vector{Int}`, `start::Vector{Float64}`, `stop::Vector{Float64}`, `event::Vector{Bool}`
- `X::Matrix{Float64}`, `names::Vector{String}`

# Examples
```jldoctest
julia> using Comes

julia> d = RecurrentData([1, 1, 2], [0.0, 0.7, 0.0], [0.7, 2.0, 2.0], [true, false, false], reshape([1.0, 1.0, 0.0], :, 1));

julia> d.names, sum(d.event)
(["x1"], 1)
```
"""
struct RecurrentData
    id::Vector{Int}
    start::Vector{Float64}
    stop::Vector{Float64}
    event::Vector{Bool}
    X::Matrix{Float64}
    names::Vector{String}
end

RecurrentData(id, start, stop, event, X::AbstractMatrix) =
    RecurrentData(Vector{Int}(id), Vector{Float64}(start), Vector{Float64}(stop), Vector{Bool}(event .!= 0),
                  Matrix{Float64}(X), ["x$j" for j in 1:size(X, 2)])

"""
    read_cohort_csv(path) -> RecurrentData

Reads a cohort from a CSV file with the columns `id`, `start`, `stop`, `event`, then one column per covariate (the
counting-process layout, one row per interval). The covariate names come from the header.
"""
function read_cohort_csv(path::AbstractString)
    lines = readlines(path)
    header = [strip(h, '"') for h in split(lines[1], ',')]
    rows = [split(l, ',') for l in lines[2:end] if !isempty(strip(l))]
    col(j) = [parse(Float64, strip(r[j], '"')) for r in rows]
    covs = header[5:end]
    X = reduce(hcat, [col(4 + j) for j in 1:length(covs)])
    X = X isa Vector ? reshape(X, :, 1) : X
    RecurrentData(Int.(col(1)), col(2), col(3), col(4) .!= 0, Matrix{Float64}(X), String.(covs))
end

"""Complete gaps (events) and censored gaps (the last interval of each subject), with their covariate rows and ids."""
function gap_arrays(d::RecurrentData)
    gap = d.stop .- d.start
    ev = d.event
    (g = gap[ev], Xg = d.X[ev, :], idg = d.id[ev], c = gap[.!ev], Xc = d.X[.!ev, :], idc = d.id[.!ev])
end

nsubjects(d::RecurrentData) = length(unique(d.id))

"""
    example_cohort() -> RecurrentData

The simulated example cohort shipped with the package (the same data in the Python, Julia and R manuals): 200
subjects with memory of order α = 0.7, a binary covariate `x1` (probability 0.5, true coefficient log 2 ≈ 0.693) and a
standard normal covariate `x2` (true coefficient −0.3), operational rate λ = 0.8 at x = 0, follow-up τᵢ uniform on
[3, 6], exact times.

# Examples
```jldoctest
julia> using Comes

julia> d = example_cohort();

julia> length(unique(d.id)), sum(d.event), d.names
(200, 779, ["x1", "x2"])
```
"""
example_cohort() = read_cohort_csv(joinpath(@__DIR__, "..", "data", "example_cohort.csv"))
