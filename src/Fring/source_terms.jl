# ── The source terms of the bandpass and adhoc solves ────────────────────────
#
# Both solves hold one source coherence `S` per (scan, station pair, feed
# pair). Each `S` is its own unknown, so the model needs no polarization basis.
# An `AbstractSourceModel` says what `S` is; an `AbstractStrategy` says how the
# fit removes the unknowns it does not report.

"""
    AbstractSourceModel

The model of the source terms of the bandpass and adhoc solves:
[`ConstantSource`](@ref).
"""
abstract type AbstractSourceModel end

"""
    ScanPower()

The `power` of a [`ConstantSource`](@ref) fit to the data: one `P` per scan and
pair of receptor types, such as `R` with `L`, shared by the scan's station
pairs whatever their order. Needs [`MarginalizePhases`](@ref).
"""
struct ScanPower end

"""
    ConstantSource(power = nothing)

Each source term constant over the scan. Without `power` it has no prior, so
each term counts as its data do. With `power`, the source term as the data
would show it at the RMS gain amplitude of its correlations, `T = a S` with
`a² = Σ w|g_a g_b|² / Σ w`, is a complex Gaussian of mean zero and variance `P`
per real part. `power` maps each source name to its `P` over
`(AntennaPair, FeedPair)`, in the squared units of the visibilities, as
[`source_power`](@ref) estimates it from data at the a priori calibration;
every station pair and feed pair a scan fits must have an entry. With
`power = `[`ScanPower`](@ref)`()` the solve fits `P` itself.

A level that `S` absorbs from a station's gain amplitudes moves `a` with it, so
the prior does not set the gains' level, and with `S` integrated out (or at its
maximum a posteriori) the fit is the profiled fit with each term's weights
scaled by `W P/(1 + W P)`, `W = Σ w` the term's total weight: a term whose
expected signal-to-noise ratio `√(W P)` is small hardly informs the gains.
`P = 0` takes that source term as zero, so its data drop out.

The variances must be on the scale of the weights, which must be inverse
variances of each visibility component ([`weight_scales`](@ref Gustavo.weight_scales)).
"""
struct ConstantSource{P <: Union{Nothing, ScanPower, AbstractDict}} <: AbstractSourceModel
    power::P
    function ConstantSource{P}(power) where {P}
        _check_source_power(power)
        return new{P}(power)
    end
end
ConstantSource(power = nothing) = ConstantSource{typeof(power)}(power)

_check_source_power(::Union{Nothing, ScanPower}) = nothing
function _check_source_power(power::AbstractDict)
    for (source, table) in power
        table isa AbstractDimArray && DimensionalData.hasdim(table, AntennaPair) && DimensionalData.hasdim(table, FeedPair) &&
            ndims(table) == 2 || throw(ArgumentError("the source power of $source must be a DimArray over (AntennaPair, FeedPair)"))
        all(x -> isfinite(x) && x >= 0, table) || throw(
            ArgumentError("the source power of $source must be finite and ≥ 0"),
        )
    end
    return nothing
end

"""
    AbstractStrategy

How the bandpass and adhoc solves treat the source terms, and the adhoc solve
the station phases: [`MAPSource`](@ref), [`MarginalizeSource`](@ref) or, for the
adhoc solve, [`MarginalizePhases`](@ref).
"""
abstract type AbstractStrategy end

"""
    MAPSource()

Each source term at its maximum a posteriori for any gains. Without a prior,
that is its best fit, so the source terms are profiled out. For a
[`ConstantSource`](@ref) the gains are those of [`MarginalizeSource`](@ref).
"""
struct MAPSource <: AbstractStrategy end

"""
    MarginalizeSource()

Each source term integrated out of the fit under its source model's prior. For
a [`ConstantSource`](@ref) the gains are those of [`MAPSource`](@ref): with
the prior on the source term at the RMS gain amplitude, the volume of the
integral does not depend on the gains.
"""
struct MarginalizeSource <: AbstractStrategy end

"""
    MarginalizePhases(; tolerance = 1.0e-2, max_sweeps = 500)

The station phases of an adhoc solve averaged over their posterior, with the
source terms integrated out, so the fit commits to no single phase track: at
low signal-to-noise the most probable track is one of very many local maxima.
For [`Adhoc`](@ref Gustavo.Adhoc) with a model whose phase prior is a
first-order [`RandomWalkPrior`](@ref) without an `init` (the phase starts
uniform on the circle), and a [`ConstantSource`](@ref) with a source power. A
log-amplitude component takes any prior that the other strategies do.

The posterior is approximated by a product of one factor per phase track and
one per source term, updated in turn from zero phases; each track is smoothed
with von Mises densities. Each track's random-walk rate and each fitted source
power are set to their most probable values given the factors. The reported
phase is the mean direction of the track's factor. The fit stops once
no baseline's `E[e^{iφ_a}]·E[e^{−iφ_b}]` moves by more than `tolerance` over a
sweep, and warns after `max_sweeps`.

The log-amplitudes are at their most probable values given the averages over
the phases and the source terms, with their priors' hyperparameters at their
type-II MAP, started from constant amplitudes at the medians of the
hyperpriors. Their fit and the phases' alternate until neither moves a
correlation by more than `tolerance`.

On a weak scan the approximation can have several local solutions, and the order
of the stations can decide which one the fit reaches; a poor one can lower the
coherence below that of the uncorrected data.

The weights must be inverse variances of each visibility component
([`weight_scales`](@ref Gustavo.weight_scales)).
"""
struct MarginalizePhases <: AbstractStrategy
    tolerance::Float64
    max_sweeps::Int
    function MarginalizePhases(tolerance, max_sweeps)
        tolerance > 0 || throw(ArgumentError("MarginalizePhases: tolerance must be positive, got $tolerance"))
        max_sweeps >= 1 || throw(ArgumentError("MarginalizePhases: max_sweeps must be at least 1, got $max_sweeps"))
        return new(tolerance, max_sweeps)
    end
end
MarginalizePhases(; tolerance = 1.0e-2, max_sweeps = 500) = MarginalizePhases(tolerance, max_sweeps)

"""
    default_source(strategy) -> AbstractSourceModel

The source model a solve takes by default under `strategy`:
`ConstantSource(ScanPower())` for [`MarginalizePhases`](@ref), which needs a
source power, and `ConstantSource()` otherwise.
"""
default_source(::AbstractStrategy) = ConstantSource()
default_source(::MarginalizePhases) = ConstantSource(ScanPower())

# Whether a solve can treat the source terms of `source` by `strategy`.
_check_strategy(::AbstractSourceModel, ::AbstractStrategy) = nothing
_check_strategy(::ConstantSource{ScanPower}, ::Union{MAPSource, MarginalizeSource}) = throw(
    ArgumentError("a source power fit to the data, ScanPower(), needs strategy = MarginalizePhases()"),
)
_check_strategy(::ConstantSource{Nothing}, ::MarginalizePhases) = throw(
    ArgumentError(
        "MarginalizePhases needs a prior on the source terms: source = ConstantSource(ScanPower()), " *
            "or ConstantSource(power) with a table of source powers",
    ),
)

# The data `(; r, w)` over `(Scan, AntennaPair, FeedPair, cell)` with each
# source term's cells reweighted as `source` and `strategy` remove it, with
# `fields[i]` the source of the `i`th scan.
function _source_weighted(source::AbstractSourceModel, strategy::AbstractStrategy, fields, r, w)
    _check_strategy(source, strategy)
    c = _term_weights(source, fields, w)
    isnothing(c) && return (; r, w)
    return (; r = DimensionalData.rebuild(r, parent(r) .* c), w = DimensionalData.rebuild(w, parent(w) .* c))
end

# The weight `W P/(1 + W P)` of each source term over `w`'s
# `(Scan, AntennaPair, FeedPair)`, `W` its total weight, shaped to broadcast
# over the cells; `nothing` without a prior. A source term without data needs
# no entry in the source power.
_term_weights(::ConstantSource{Nothing}, fields, w) = nothing
function _term_weights(source::ConstantSource, fields, w)
    length(fields) == size(w, Scan) || throw(
        DimensionMismatch("one source per scan is needed: $(length(fields)) sources for $(size(w, Scan)) scans"),
    )
    pairs_, feeds = lookup(w, AntennaPair), lookup(w, FeedPair)
    c = ones(real(eltype(w)), size(w, Scan), length(pairs_), length(feeds), 1)
    for (si, field) in zip(axes(c, 1), fields)
        for (bi, (a, b)) in pairs(pairs_), (fi, fp) in pairs(feeds)
            a == b && continue
            W = sum(x -> x > 0 ? x : zero(x), view(w, Scan(si), AntennaPair(bi), FeedPair(fi)))
            W > 0 || continue
            WP = W * _table_power(source.power, field, (a, b), fp)
            c[si, bi, fi, 1] = WP / (1 + WP)
        end
    end
    return c
end

function _table_power(power::AbstractDict, field, (a, b), fp)
    haskey(power, field) || throw(
        ArgumentError("the source power has no entry for source $field; it has $(join(keys(power), ", "))"),
    )
    table = power[field]
    (a, b) in lookup(table, AntennaPair) && fp in lookup(table, FeedPair) || throw(
        ArgumentError("the source power of $field has no entry for $(a)–$(b), feed pair $fp"),
    )
    return table[AntennaPair(At((a, b))), FeedPair(At(fp))]
end

# ── The source power over a track ────────────────────────────────────────────

"""
    source_power_statistics(group::XRadio.ProcessingSet) -> NamedTuple

One scan's incoherent power per (station pair, feed pair), from the
frequency-averaged visibilities per AP `y = r/w` that the adhoc stage fits:
`x = mean(|y|² − 2/w)` over the APs with weight, an unbiased estimate of the
scan's `|S|²` whatever the phases do, and `v`, its variance
`Σ ((2/w)² + 2|S|²·2/w)/n²` with `|S|²` at `max(x, 0)`. The weights must be
inverse variances of each visibility component ([`weight_scales`](@ref Gustavo.weight_scales)), and
the data corrected as for the adhoc stage, so that frequency averaging is
coherent.

Returns `(; source, x, v)`, `x` and `v` over `(AntennaPair, FeedPair)`, `NaN`
where a pair has no data. [`source_power`](@ref) combines them over a track.
"""
function source_power_statistics(group::XRadio.ProcessingSet; executor = SerialScheduler())
    sources = unique(only(XRadio.sources(ms)) for ms in values(group))
    length(sources) == 1 || throw(ArgumentError("a scan group observes several sources: $(join(sources, ", "))"))
    geom = DataGeometry(group)
    (; rbar, wbar) = _ap_sums(group, geom; executor)
    plane = (dims(rbar, AntennaPair), dims(rbar, FeedPair))
    x, v = fill(NaN, plane), fill(NaN, plane)
    for bi in eachindex(lookup(rbar, AntennaPair)), fi in eachindex(lookup(rbar, FeedPair))
        a, b = lookup(rbar, AntennaPair)[bi]
        a == b && continue
        r, w = view(rbar, bi, fi, :), view(wbar, bi, fi, :)
        n = count(>(0), w)
        n > 0 || continue
        xs = sum(t -> w[t] > 0 ? abs2(r[t] / w[t]) - 2 / w[t] : 0.0, eachindex(w)) / n
        s2 = max(xs, 0.0)
        x[bi, fi] = xs
        v[bi, fi] = sum(t -> w[t] > 0 ? (2 / w[t])^2 + 4s2 / w[t] : 0.0, eachindex(w)) / n^2
    end
    return (; source = String(only(sources)), x, v)
end

"""
    source_power(statistics) -> Dict{String, DimArray}

The variance `P` per real part of each source's coherence per (station pair,
feed pair), for [`ConstantSource`](@ref), from the per-scan
[`source_power_statistics`](@ref) of a track.

The scans of one source are taken as draws of a complex Gaussian `S` of
variance `P` per real part, so that `|S|²` has mean `2P` and variance `(2P)²`,
each measured as `x` with variance `v`: `x ~ N(2P, (2P)² + v)`. `P` is the
maximum of that likelihood times a half-Cauchy prior on `√P`, whose scale is
the moment estimate `√(max(mean x, 0)/2)` of the strongest feed pair on the
same station pair. A feed pair without signal then fits near `P = 0`, and one
with signal is held by its data rather than the prior. A station pair whose
feed pairs all average to no power gets `P = 0` on all of them.
"""
function source_power(statistics)
    return Dict(source => _source_power(filter(s -> s.source == source, collect(statistics))) for source in unique(s.source for s in statistics))
end

function _source_power(stats)
    pairs_ = unique(reduce(vcat, [collect(lookup(s.x, AntennaPair)) for s in stats]))
    feeds = sort!(unique(reduce(vcat, [collect(lookup(s.x, FeedPair)) for s in stats])))
    P = zeros(AntennaPair(pairs_), FeedPair(feeds))
    for (bi, pair) in pairs(pairs_)
        samples = map(feeds) do fp
            xv = [
                (s.x[AntennaPair(At(pair)), FeedPair(At(fp))], s.v[AntennaPair(At(pair)), FeedPair(At(fp))])
                    for s in stats if pair in lookup(s.x, AntennaPair) && fp in lookup(s.x, FeedPair)
            ]
            filter(t -> isfinite(first(t)), xv)
        end
        moment = [isempty(xv) ? 0.0 : max(mean(first.(xv)), 0.0) / 2 for xv in samples]
        scale = sqrt(maximum(moment; init = 0.0))
        scale > 0 || continue
        for (fi, xv) in pairs(samples)
            isempty(xv) || (P[bi, fi] = _power_map(first.(xv), last.(xv), scale)^2)
        end
    end
    return P
end

# The maximum over `a = √P ≥ 0` of `Σ log N(x; 2a², 4a⁴ + v)` plus the log of a
# half-Cauchy density of scale `c` on `a`, between `c·10⁻⁴` and `c·10³` or zero.
function _power_map(x, v, c)
    f(a) = sum(((xs, vs),) -> -log(4a^4 + vs) / 2 - (xs - 2a^2)^2 / (2 * (4a^4 + vs)), zip(x, v)) - log1p((a / c)^2)
    grid = [0.0; c .* exp10.(range(-4, 3; length = 701))]
    return _refined_argmax(f, grid)
end

# Where `f` is largest over `grid`, refined by golden section between that
# point's neighbors.
function _refined_argmax(f, grid)
    values_ = f.(grid)
    i = argmax(values_)
    lo, hi = grid[max(i - 1, 1)], grid[min(i + 1, length(grid))]
    ϕ = (sqrt(5) - 1) / 2
    for _ in 1:60
        m1, m2 = hi - ϕ * (hi - lo), lo + ϕ * (hi - lo)
        f(m1) < f(m2) ? (lo = m1) : (hi = m2)
    end
    a = (lo + hi) / 2
    return f(a) >= values_[i] ? a : grid[i]
end
