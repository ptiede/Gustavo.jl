# ── The source term of the adhoc solve ───────────────────────────────────────
#
# The adhoc model holds one source coherence `S` per (station pair, feed pair)
# over a scan. A `SourceModel` says what is known about it before the fit: with
# a `FreeLevel` nothing, so `S` is profiled out; with a `GaussianLevel` it is a
# complex Gaussian of known variance, integrated out. Each `S` stays its own
# unknown per station pair and feed pair, so either way the model needs no
# polarization basis.

"""
    AbstractSourceLevel

What [`SourceModel`](@ref) takes as known about the level of each source term:
[`FreeLevel`](@ref) or [`GaussianLevel`](@ref).
"""
abstract type AbstractSourceLevel end

"""
    FreeLevel()

Each source term free: profiled out of the fit, at its optimum for any gains.
"""
struct FreeLevel <: AbstractSourceLevel end

"""
    GaussianLevel(power)

Each source term a complex Gaussian of mean zero and variance `P` per real
part, integrated out of the fit. `power` maps each source name to its `P` over
`(AntennaPair, FeedPair)`, in the squared units of the visibilities, as
[`source_power`](@ref) estimates it; every station pair and feed pair a scan
fits must have an entry. `P = 0` takes that source term as zero, so its data
do not inform the gains.

The variances must be on the scale of the weights, which must be inverse
variances of each visibility component ([`weight_scales`](@ref Gustavo.weight_scales)). A weak source
term then pulls on the gains in proportion to its expected signal-to-noise
ratio, where a free one pulls as much as a strong one.
"""
struct GaussianLevel{P <: AbstractDict} <: AbstractSourceLevel
    power::P
    function GaussianLevel{P}(power) where {P}
        for (source, table) in power
            table isa AbstractDimArray && DimensionalData.hasdim(table, AntennaPair) && DimensionalData.hasdim(table, FeedPair) &&
                ndims(table) == 2 || throw(ArgumentError("the source power of $source must be a DimArray over (AntennaPair, FeedPair)"))
            all(x -> isfinite(x) && x >= 0, table) || throw(
                ArgumentError("the source power of $source must be finite and ≥ 0"),
            )
        end
        return new{P}(power)
    end
end
GaussianLevel(power::AbstractDict) = GaussianLevel{typeof(power)}(power)

"""
    SourceModel(; level = FreeLevel())

The adhoc stage's model of the source coherence `S` of each (station pair,
feed pair): constant over a scan, with `level` what is known about it before
the fit. [`FreeLevel`](@ref) profiles it out; [`GaussianLevel`](@ref)
integrates it out under a complex Gaussian prior of known variance.
"""
struct SourceModel{L <: AbstractSourceLevel}
    level::L
end
SourceModel(; level::AbstractSourceLevel = FreeLevel()) = SourceModel(level)

# The prior precision `λ = 1/P` of each source term of the AP sums `r`, over
# `r`'s `(Scan, AntennaPair, FeedPair)`, for the scan of source `field`; `nothing`
# for a free level.
_source_precision(::SourceModel{FreeLevel}, field, r) = nothing
function _source_precision(model::SourceModel{<:GaussianLevel}, field, r)
    power = model.level.power
    haskey(power, field) || throw(
        ArgumentError("the GaussianLevel source power has no entry for source $field; it has $(join(keys(power), ", "))"),
    )
    table = power[field]
    pairs_, feeds = lookup(r, AntennaPair), lookup(r, FeedPair)
    known_pairs, known_feeds = Set(lookup(table, AntennaPair)), Set(lookup(table, FeedPair))
    λ = zeros(size(r, Scan), length(pairs_), length(feeds))
    for (bi, (a, b)) in pairs(pairs_), (fi, fp) in pairs(feeds)
        a == b && continue
        ((a, b) in known_pairs && fp in known_feeds) || throw(
            ArgumentError("the GaussianLevel source power of $field has no entry for $(a)–$(b), feed pair $fp"),
        )
        λ[:, bi, fi] .= inv(table[AntennaPair(At((a, b))), FeedPair(At(fp))])
    end
    return λ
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
feed pair), for [`GaussianLevel`](@ref), from the per-scan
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
# half-Cauchy density of scale `c` on `a`: the best of a grid from `c·10⁻⁴` to
# `c·10³` and zero, refined by golden section between its neighbors.
function _power_map(x, v, c)
    f(a) = sum(((xs, vs),) -> -log(4a^4 + vs) / 2 - (xs - 2a^2)^2 / (2 * (4a^4 + vs)), zip(x, v)) - log1p((a / c)^2)
    grid = [0.0; c .* exp10.(range(-4, 3; length = 701))]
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
