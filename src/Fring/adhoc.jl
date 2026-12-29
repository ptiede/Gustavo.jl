# ── Per-integration station gains (adhoc) ────────────────────────────────────
#
# After the per-scan fringe solution a fast, time-variable gain per station
# remains: atmospheric phase turbulence, which a per-scan constant cannot
# follow, and amplitude changes within a scan (pointing, opacity, phased-array
# efficiency). Each scan is solved on its own by the joint solver
# (`solve_joint_gains!`): the residual visibilities, frequency-averaged to one
# weighted sum per (station pair, feed pair, AP), are fit by one phase and one
# log-amplitude per (station, feed node, AP), with the source coherence per
# (station pair, feed pair) eliminated and each station's priors along time.
#
# The source coherence stays its own unknown per (station pair, feed pair) and
# constant over the scan, as its `AbstractSourceModel` says, and removed from
# the fit by an `AbstractStrategy`: that keeps the model independent of the
# polarization basis, since the source EVPA, the D-terms and the source's
# closure phase land in it rather than in the station phases, and it holds the
# source's flux, so an amplitude change common to every station within a scan
# lands on the stations. The data see only phase differences within an AP; the priors hold
# the common phase and the gauge sets it after the fit.

"""
    default_adhoc_model(; strategy = MarginalizePhases(), feed = SharedFeeds(),
                        phase = default_adhoc_phase_prior(strategy),
                        logamp = default_adhoc_logamp_prior()) -> GainModel

The default [`Adhoc`](@ref Gustavo.Adhoc) model: one per-AP constant phase and
one per-AP constant log-amplitude over the global band — `phase.adhoc` and
`logamp.adhoc` components with `Ti = PerIntegration()`. `feed` is their feed
tying: `SharedFeeds()` (the default) solves one track per station — residual
atmospheric phase is non-birefringent, and a feed-common track contributes zero
inter-feed phase in any feed basis, where a `PerFeed()` solve lets per-AP noise
differ between feeds and so scatters the inter-feed phase. `PerFeed()` fits
each feed's own tracks when the per-feed structure is real.

`phase` and `logamp` are the components' priors along time, with weakly
informative hyperpriors: by default the phase prior `strategy` takes
([`default_adhoc_phase_prior`](@ref)) and an [`OUPrior`](@ref) on the
log-amplitude ([`default_adhoc_logamp_prior`](@ref)); `logamp = nothing` leaves
the logamp out, a phase-only model. Under [`MarginalizePhases`](@ref) the phase
prior is a first-order [`RandomWalkPrior`](@ref) without an `init`. Otherwise,
and for the log-amplitude, any prior the joint solve accepts will do: an
`IIDPrior` fits every AP on its own, and a state-space prior along `Ti` must
have a proper start (an `OUPrior`, a `CARMAPrior`, or a `RandomWalkPrior` with
an `init`).

The adhoc stage solves exactly one phase component and at most one logamp
component.
"""
function default_adhoc_model(;
        strategy::AbstractStrategy = MarginalizePhases(), feed::AbstractFeedTying = SharedFeeds(),
        phase = default_adhoc_phase_prior(strategy), logamp = default_adhoc_logamp_prior(),
    )
    component(prior) = GainComponent(ConstantTerm(); Ti = PerIntegration(), Feed = feed, prior)
    return GainModel(; phase = (; adhoc = component(phase)), logamp = isnothing(logamp) ? (;) : (; adhoc = component(logamp)))
end

"""
    default_adhoc_phase_prior(strategy = MarginalizePhases()) -> AbstractPrior

The default prior of the adhoc phase along time under `strategy`. For
[`MarginalizePhases`](@ref), a first-order [`RandomWalkPrior`](@ref) that starts
uniform on the circle, whose `σ` has a `LogNormal` hyperprior with median
0.17 rad per √s. Otherwise an [`OUPrior`](@ref) whose `scale` has a `LogNormal`
hyperprior with median 10 s and whose `σ` has one with median 0.3 rad. Each
hyperprior has log-standard deviation 1.
"""
default_adhoc_phase_prior(::MarginalizePhases = MarginalizePhases()) = RandomWalkPrior(; σ = LogNormal(log(0.17), 1.0))
default_adhoc_phase_prior(::AbstractStrategy) = OUPrior(; scale = LogNormal(log(10.0), 1.0), σ = LogNormal(log(0.3), 1.0))

"""
    default_adhoc_logamp_prior() -> OUPrior

The default prior of the adhoc log-amplitude along time: an [`OUPrior`](@ref)
whose `scale` has a `LogNormal` hyperprior with median 60 s and whose `σ` has
one with median 0.05 (5% in amplitude), each with log-standard deviation 1.
"""
default_adhoc_logamp_prior() = OUPrior(; scale = LogNormal(log(60.0), 1.0), σ = LogNormal(log(0.05), 1.0))

# The component the adhoc stage fits: one constant per (feed node, AP) over the
# global band, under a prior the strategy's solve accepts.
_fits_adhoc_track(tc, strategy) =
    tc.term isa ConstantTerm && tc.Ti isa PerIntegration && tc.Frequency isa GlobalFrequency &&
    (tc.Feed isa PerFeed || tc.Feed isa SharedFeeds) && _adhoc_prior(tc, strategy)

_adhoc_prior(tc, ::AbstractStrategy) = _joint_prior(tc)
_adhoc_prior(tc, ::MarginalizePhases) = _circular_walk(tc) || _joint_prior(tc)

# Whether `solve_joint_gains!` takes `tc`'s prior.
function _joint_prior(tc)
    tc.prior isa IIDPrior && return true
    p = resolve_prior(tc)
    return p isa NamedTuple && keys(p) == (:Ti,) && _proper_prior(p.Ti)
end

# The structure of every adhoc model: exactly one per-integration phase
# component and at most one per-integration logamp component.
function _validate_adhoc_model(model)
    ph = Calibration._flatten_components(model.phase)
    la = Calibration._flatten_components(model.logamp)
    length(ph) == 1 || throw(
        ArgumentError(
            "the adhoc stage solves exactly one per-integration phase component; the " *
                "model's phase group holds $(length(ph)). A second (e.g. per-scan) " *
                "component is not identifiable: a constant on an antenna's track trades " *
                "against every baseline's free source term. `default_adhoc_model()` is " *
                "the standard model.",
        ),
    )
    length(la) <= 1 || throw(
        ArgumentError(
            "the adhoc stage solves at most one per-integration logamp component; the " *
                "model's logamp group holds $(length(la)). A second (e.g. per-scan) " *
                "component is not identifiable: a constant on an antenna's track trades " *
                "against every baseline's free source term.",
        ),
    )
    return nothing
end

# The adhoc components' plans, `(; phase, logamp)`: the per-integration phase
# term, and the per-integration logamp term or `nothing` without one.
function _adhoc_plans(model, layout)
    i = findfirst(tc -> tc.Ti isa PerIntegration, phase_components(model))
    j = findfirst(tc -> tc.Ti isa PerIntegration, logamp_components(model))
    return (; phase = layout.plans[i], logamp = isnothing(j) ? nothing : layout.plans[layout.nphase + j])
end

# Fit the adhoc components `blocks` (`(; phase, logamp)`, each its station
# blocks, `logamp` `nothing` without one) to one scan's weighted sums
# `rbar = Σ w·v` and `wbar = Σ w` over `(AntennaPair, FeedPair, Ti)`, AP `k` at
# the global time index `ti[k]`, and return per observable the prior each
# (station, feed) was fit under, over `(AntennaName, Feed)`, `nothing` where it
# carries no data or the observable is not fit, with what else `strategy`
# reports, `report`. `receptors[f, a]` is the type of station `a`'s feed `f`.
function _solve_adhoc!(
        strategy::AbstractStrategy, blocks, rbar, wbar, ti, geom::DataGeometry, gauge::AbstractGauge;
        source::AbstractSourceModel, field, receptors, tolerance = 0.1, kw...,
    )
    cell_dims = (AntennaPair, FeedPair, Ti)
    r, w = map((rbar, wbar)) do x
        y = permutedims(x, cell_dims)
        DimArray(reshape(parent(y), 1, size(y)...), (Scan(1:1), DimensionalData.dims(y)...))
    end
    data = _source_weighted(source, strategy, [field], r, w)
    amp = !isnothing(blocks.logamp)
    fits = solve_joint_gains!(
        (; phase = [blocks.phase], logamp = amp ? [blocks.logamp] : typeof(blocks.phase)[]), data, geom;
        cover = [(t, 1) for _ in 1:1, t in ti], gauge, tolerance, kw...,
    )
    (; sg) = fits.gains
    priors = (;
        phase = _fit_priors(fits.phase, blocks.phase, geom, sg, fits.gains.phase),
        logamp = amp ? _fit_priors(fits.amp, blocks.logamp, geom, sg, fits.gains.amp) : _unfit_priors(geom),
    )
    return (; priors, report = (;))
end

# The prior each (station, feed) of `blocks` was fit under, over
# `(AntennaName, Feed)`, `nothing` where it carries no data: a state-space
# prior from the solve's `chains`, an `IIDPrior` (which has none) on the feeds
# of each station gain of `sg` with a value in `x`.
function _fit_priors(chains, blocks, geom, sg, x)
    prior = _unfit_priors(geom)
    tying = first(blocks).plan.tying
    for chain in chains, f in 1:geom.nfeed
        _feed_node(tying, f) == chain.node || continue
        prior[blocks[chain.block].antennas[chain.station], f] = chain.prior
    end
    stated(p) = p isa NamedTuple ? only(values(p)) : p
    iid = Dict(a => stated(p) for b in blocks for (a, p) in zip(b.antennas, b.plan.priors) if stated(p) isa IIDPrior)
    for (n, (a, f, _)) in pairs(sg.at), f′ in 1:geom.nfeed
        (haskey(iid, a) && isfinite(x[n]) && _feed_node(tying, f′) == _feed_node(tying, f)) && (prior[a, f′] = iid[a])
    end
    return prior
end

_unfit_priors(geom) = DimArray(
    Union{Nothing, AbstractPrior}[nothing for _ in geom.antennas, _ in 1:geom.nfeed], (AntennaName(geom.antennas), Feed(1:geom.nfeed)),
)

"""
    solve_adhoc(rbar, wbar, antennas; gauge, strategy = MarginalizePhases(),
                model = default_adhoc_model(; strategy), source = default_source(strategy),
                field = nothing, receptors = nothing, kw...) -> DimStack

The per-AP station gains of one scan: `rbar = Σ w·v` and `wbar = Σ w`, the
weighted sums of the residual visibilities over frequency, over `AntennaPair`,
`FeedPair` and `Ti` (the AP epochs in seconds), fit by `model`'s adhoc
components ([`default_adhoc_model`](@ref)) with `antennas` the station names.
`receptors[f, a]` names the type of station `a`'s feed `f`, by which
[`ScanPower`](@ref) groups the source terms; without it the feed numbers do.
`kw` passes on to the joint solve ([`solve_joint_gains!`](@ref)), whose
`tolerance` defaults here to 0.1: the fit stops once a cycle moves no gain by
a tenth of its standard error. [`MarginalizePhases`](@ref) takes the
`executor`, `hyper_optimizer` and `hyper_tolerance` of its log-amplitude fit.

The model is `V_ab,p(t) = exp(η_na(t) + η_nb(t) + i(φ_na(t) − φ_nb(t)))·S_ab,p`
with `S` per (station pair, feed pair) as `source` models it
([`AbstractSourceModel`](@ref)), removed from the fit by `strategy`
([`AbstractStrategy`](@ref)), `field` the source the scan observes
(needed by a prior on `S`),
`n` a station's feed node, and each station's priors on its own phase and
log-amplitude along time.
The data see only the phase differences within an AP: the priors hold each
AP's common phase, and `gauge` then sets it (`PinAntenna` holds the reference
at 0, `ZeroSumPhase` centers each AP on zero mean). A constant on a station's
track trades against its `S`, so the priors set it too. `S` is constant over
the scan, so a change of the source's flux within it lands on the stations'
log-amplitudes. Without a logamp component the model is phase-only.

Returns `phase` and `logamp` over `(AntennaName, Feed, Ti)`, feeds sharing a
node carrying the same values and `NaN` where a station has no data (all of
`logamp` without a logamp component), and `phase_prior` and `logamp_prior`,
the prior each (station, feed) was fit under, its hyperparameters resolved,
over `(AntennaName, Feed)`. [`MarginalizePhases`](@ref) adds `resultant`, the
mean resultant length `|E[e^{iφ}]|` of each phase over
`(AntennaName, Feed, Ti)` (0 where it is unknown, 1 where it is certain), and
`power`, the source power `P` over `(AntennaPair, FeedPair)`, both `NaN`
without data.
"""
function solve_adhoc(
        rbar::DimensionalData.AbstractDimArray{<:Complex, 3},
        wbar::DimensionalData.AbstractDimArray{<:Real, 3},
        antennas::AbstractVector;
        gauge::AbstractGauge, strategy::AbstractStrategy = MarginalizePhases(), model::GainModel = default_adhoc_model(; strategy),
        source::AbstractSourceModel = default_source(strategy), field = nothing, receptors = nothing, kw...,
    )
    _check_strategy(source, strategy)
    _check_adhoc_model(strategy, model)
    times = collect(Float64, lookup(rbar, Ti))
    nfeed = maximum(maximum, lookup(rbar, FeedPair))
    geom = DataGeometry(; times, channel_freqs = [0.0], antennas = String.(antennas), nfeed)
    layout = plan_parameters(model, geom.antennas, geom)
    plans = _adhoc_plans(model, layout)
    θ = zeros(layout.nθ)
    blocks = map(p -> isnothing(p) ? nothing : antenna_blocks(layout, θ, p.path...), plans)
    types = isnothing(receptors) ? [string(f) for f in 1:nfeed, _ in antennas] : receptors
    (; priors, report) = _solve_adhoc!(
        strategy, blocks, rbar, wbar, eachindex(times), geom, _gauge_for(gauge, plans.phase.path); source, field, receptors = types, kw...,
    )
    station = Dict(n => i for (i, n) in pairs(geom.antennas))
    covered = falses(length(antennas), nfeed, length(times))
    for I in CartesianIndices(wbar)
        wbar[I] > 0 || continue
        a, b = lookup(wbar, AntennaPair)[I[DimensionalData.dimnum(wbar, AntennaPair)]]
        a == b && continue
        fa, fb = lookup(wbar, FeedPair)[I[DimensionalData.dimnum(wbar, FeedPair)]]
        t = I[DimensionalData.dimnum(wbar, Ti)]
        covered[station[a], fa, t] = covered[station[b], fb, t] = true
    end
    phase, logamp = (fill(NaN, AntennaName(geom.antennas), Feed(1:nfeed), Ti(times)) for _ in 1:2)
    foreach(b -> _write_adhoc_values!(phase, b, covered), blocks.phase)
    isnothing(blocks.logamp) || foreach(b -> _write_adhoc_values!(logamp, b, covered), blocks.logamp)
    return DimensionalData.DimStack((; phase, logamp, phase_prior = priors.phase, logamp_prior = priors.logamp, report...))
end

# The type of each station's feed, such as "R", over `(feed, station)` in
# `geom`'s numbering; empty where the group states none.
function _receptor_types(group::XRadio.ProcessingSet, geom::DataGeometry)
    types = fill("", geom.nfeed, length(geom.antennas))
    for ms in values(group)
        stated = XRadio.polarization_types(ms)
        for (i, name) in pairs(XRadio.antennas(ms))
            a = something(findfirst(==(String(name)), geom.antennas))
            types[axes(stated, 1), a] .= String.(stated[:, i])
        end
    end
    return types
end

# Whether any cross-correlation of the AP sums carries weight.
_has_cross_data(wbar) = any(pairs(lookup(wbar, AntennaPair))) do (i, (a, b))
    a != b && any(>(0), selectdim(wbar, DimensionalData.dimnum(wbar, AntennaPair), i))
end

# Writes block `b`'s values into `out` at each (station, feed, AP) whose feed
# node has data on some feed (`covered`).
function _write_adhoc_values!(out, b, covered)
    feeds = axes(covered, 2)
    for (ai, a) in pairs(b.antennas), f in feeds, t in axes(covered, 3)
        node = _feed_node(b.plan.tying, f)
        node == 0 && continue
        any(f′ -> _feed_node(b.plan.tying, f′) == node && covered[a, f′, t], feeds) || continue
        out[a, f, t] = b.θ[1, node, 1, t, ai]
    end
    return out
end

"""
    adhoc_scan!(θ, group::XRadio.ProcessingSet, geom::DataGeometry, setup, gauge;
                executor = SerialScheduler(), strategy = MarginalizePhases(), source = default_source(strategy),
                kw...) -> NamedTuple

The adhoc solve of one scan group, on data already gain-corrected: sum the
per-(station pair, feed pair, AP) inverse-variance residual over every band
(`weighted_sums`), fit the adhoc components under each station's priors, the
source terms as `source` models them and treated by `strategy`, with `kw` for
that strategy's solve (for `solve_joint_gains!` the `hyper_optimizer` and
`hyper_tolerance` of its hyperparameters), and write this scan's `PerIntegration` θ entries
(disjoint per scan, so scan groups may solve in parallel). `setup` holds the
parameter `layout` and the adhoc components' `plans` (`(; phase, logamp)`).

Returns per observable (`(; phase, logamp)`) the prior each (station, feed)
was fit under, over `(AntennaName, Feed, Ti)` with the scan's first AP epoch as
its one `Ti` value, `nothing` for an observable the model leaves out, and the
other layers of [`solve_adhoc`](@ref) that `strategy` adds, `power` with the
same one `Ti` value. A scan
with no unflagged cross-correlation keeps its θ entries, with a warning, and every prior
`nothing`.
"""
function adhoc_scan!(
        θ, group::XRadio.ProcessingSet, geom::DataGeometry, setup, gauge;
        executor = SerialScheduler(), strategy::AbstractStrategy = MarginalizePhases(), source::AbstractSourceModel = default_source(strategy), kw...,
    )
    (; rbar, wbar, ti) = _ap_sums(group, geom; executor)
    t0 = minimum(gti -> geom.times[gti], ti)
    per_scan(x) = cat(x; dims = Ti([t0]))
    if !_has_cross_data(wbar)
        scans = join(unique(String(s) for ms in values(group) for s in ms[:scan_name]), ", ")
        @warn "Adhoc: scan $scans carries no unflagged cross-correlation; its gains are not solved."
        return map(_ -> per_scan(_unfit_priors(geom)), setup.plans)
    end
    blocks = map(p -> isnothing(p) ? nothing : antenna_blocks(setup.layout, θ, p.path...), setup.plans)
    field = String(only(unique(only(XRadio.sources(ms)) for ms in values(group))))
    (; priors, report) = _solve_adhoc!(
        strategy, blocks, rbar, wbar, ti, geom, _gauge_for(gauge, setup.plans.phase.path);
        source, field, receptors = _receptor_types(group, geom), executor, kw...,
    )
    return (; map(per_scan, priors)..., map(x -> DimensionalData.hasdim(x, Ti) ? x : per_scan(x), report)...)
end
