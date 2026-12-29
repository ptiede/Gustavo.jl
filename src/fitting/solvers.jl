# ── Built-in solvers ─────────────────────────────────────────────────────────
#
# The bandpass and adhoc solves as `AbstractSolver`s: each declares its model
# components and implements `solve`, reading the data through `each_group`.

"""
    Bandpass(; model, gauge = ZeroSumPhase(), smoother = JointSmoother(), source = ConstantSource(),
             strategy = MAPSource())

The bandpass stage: the time-global phase / log-amplitude station bandpass,
solved from the residual of whichever earlier solutions have already been
applied, over every scan it is given. What is fit
is `model`, a [`GainModel`](@ref) whose every component carries a prior — see
[`Fring.JointSmoother`](@ref) for the components it accepts; a prior along
frequency states how a component's values relate within a spectral window. How it is solved
lives on `smoother`, a [`Fring.JointSmoother`](@ref), which fits the complex visibilities
against an explicit per-scan source coherence and so does not assume the
calibrator is unresolved and unpolarized. That source coherence, one per
scan, station pair and feed pair, is as `source` models it, an
[`AbstractSourceModel`](@ref), and removed from the fit by `strategy`, an
[`AbstractStrategy`](@ref): profiled out by default; with a source power
([`ConstantSource`](@ref)), each term's data count by its expected
signal-to-noise ratio. `gauge`, an
[`AbstractGauge`](@ref), references the bandpass phase: `JointSmoother`
moves the solved phases onto its constraints after the fit, along the phases
the data leave free. A phase-only or amplitude-only model holds the other half
at zero. The model is self-contained, so fitting the bandpass
before or after the fringe closure is equally legal.

The phase the data leave free is a spectrum common to every station.
`PinAntenna` moves the reference station's bandpass into every other station's
track, and so into its prior, which suits a reference with a clean, stable
bandpass; `ZeroSumPhase()` takes the mean over stations and biases none.

The bandpass is fit on data the fringe solution has already corrected, for
example on calibrator scans held in memory:

    fr = fit(FringeClosure(; gauge), fit(FringeSearch(), calibrator_scans))
    bp = fit(Bandpass(; model, gauge), calibrate(fr, calibrator_scans; flag_bad = false, apply_flags = false))
"""
Base.@kwdef struct Bandpass{M <: GainModel, G <: AbstractGauge, S <: AbstractSourceModel, T <: AbstractStrategy} <: AbstractSolver
    model::M
    smoother::Fring.JointSmoother = Fring.JointSmoother()
    gauge::G = ZeroSumPhase()
    source::S = ConstantSource()
    strategy::T = MAPSource()
    function Bandpass(model::M, smoother, gauge::G, source::S, strategy::T) where {M, G, S, T}
        _check_solver_gauge(gauge, model)
        strategy isa MarginalizePhases && throw(ArgumentError("Bandpass: MarginalizePhases applies to Adhoc only"))
        Fring._check_strategy(source, strategy)
        return new{M, G, S, T}(model, smoother, gauge, source, strategy)
    end
end

"""
    Adhoc(; strategy = MarginalizePhases(), model = default_adhoc_model(; strategy),
          gauge = ZeroSumPhase(), source = default_source(strategy), hyper_optimizer, hyper_tolerance)

The per-integration station-gain stage (adhoc): solves each scan's per-AP
station phases and log-amplitudes on the fringe/bandpass residual. What is fit
is `model`, a [`GainModel`](@ref) holding the adhoc phase component, an
optional adhoc logamp component, and their priors — see
[`Fring.default_adhoc_model`](@ref) for the default (feed-common, priors along
time) form. Each scan is fit on its frequency-averaged visibilities, with the
source coherence per station pair and feed pair as `source` models it, an
[`AbstractSourceModel`](@ref), and treated by `strategy`, an
[`AbstractStrategy`](@ref), with the priors' hyperparameters resolved per
(station, feed node, scan). By default ([`MarginalizePhases`](@ref)) the fit
averages over the station phases and the source terms, with one source power
per scan and pair of receptor types fit to the data, which needs the weights to
be inverse variances ([`weight_scales`](@ref Gustavo.weight_scales)).
`strategy = MAPSource()` instead takes the most probable phase tracks, each
scan one joint solve ([`Fring.solve_joint_gains!`](@ref)) with the source terms
profiled out, under the model and source that strategy takes by default. The data see only the phase
differences within an AP, so the priors hold each AP's common phase; `gauge`,
an [`AbstractGauge`](@ref), then sets it, so the applied correction does not
depend on it: `PinAntenna` holds the reference at 0, and `ZeroSumPhase`
centers every AP on zero mean. The source coherence is constant over the scan,
so a change of the source's flux within a scan lands on the stations'
log-amplitudes.

The solution's info holds `nscans` and `priors`: per observable (`phase`,
`logamp`) the prior each (station, feed) was fit under, its hyperparameters
resolved, over `(AntennaName, Feed, Ti)` with one `Ti` value per scan, its
first AP epoch (`nothing` where not fit). With [`MarginalizePhases`](@ref),
which averages over the station phases instead of taking their most probable
track, it also holds `resultant`, the mean resultant length `|E[e^{iφ}]|` of
each phase over `(AntennaName, Feed, Ti)`, from 0 where the data leave it
unknown to 1 where it is certain, and `power`, the source powers over
`(AntennaPair, FeedPair, Ti)`, `NaN` where a scan has no such product.

The priors' hyperparameters are at their type-II MAP, fit on their Laplace
evidence by `hyper_optimizer`, an [Optimization.jl](https://docs.sciml.ai/Optimization/stable/)
optimizer that takes a gradient and bounds (L-BFGS-B by default), until a
Newton step would gain less than `hyper_tolerance` nats of log evidence (5 by
default, and 0.1 with [`MarginalizePhases`](@ref), which sets the phase's in
its own sweeps and only the log-amplitude's this way).
"""
struct Adhoc{M <: GainModel, G <: AbstractGauge, S <: AbstractSourceModel, T <: AbstractStrategy, O} <: AbstractSolver
    model::M
    gauge::G
    source::S
    strategy::T
    hyper_optimizer::O
    hyper_tolerance::Float64
    function Adhoc(model::M, gauge::G, source::S, strategy::T, hyper_optimizer::O, hyper_tolerance) where {M, G, S, T, O}
        _check_solver_gauge(gauge, model)
        Fring._check_strategy(source, strategy)
        Fring._check_adhoc_model(strategy, model)
        return new{M, G, S, T, O}(model, gauge, source, strategy, hyper_optimizer, hyper_tolerance)
    end
end
Adhoc(;
    strategy = MarginalizePhases(), model = Fring.default_adhoc_model(; strategy), gauge = ZeroSumPhase(),
    source = Fring.default_source(strategy), hyper_optimizer = Fring.LBFGSB(m = 20),
    hyper_tolerance = strategy isa MarginalizePhases ? 0.1 : 5.0,
) = Adhoc(model, gauge, source, strategy, hyper_optimizer, hyper_tolerance)

solver_gauge(s::Union{Bandpass, Adhoc}) = s.gauge

# Every component path of `model` without its `:phase`/`:logamp` root, over the
# base tree and each station entry.
function _model_component_names(model::GainModel)
    names = Tuple[]
    for (_, tree) in _antenna_variants(model)
        append!(names, Calibration._leaf_paths(tree.phase), Calibration._leaf_paths(tree.logamp))
    end
    return unique!(names)
end

_check_solver_gauge(gauge::AbstractGauge, model::GainModel) =
    check_gauge_components(gauge, _model_component_names(model))
_check_solver_gauge(gauge, ::GainModel) = throw(
    ArgumentError(
        "`gauge` must be an AbstractGauge, got $(repr(gauge)) of type $(typeof(gauge)): " *
            "`PinAntenna(\"A1\")` or `PinAntenna(2)` (a reference antenna, or a ranked list), " *
            "`ZeroSumPhase()`, or `ByComponent((; component = gauge, …); default = gauge)`.",
    ),
)

# ── Model components ─────────────────────────────────────────────────────────

# Vet a fit's model argument against its solver's declared capability, at
# compile time, before any data is read: no component the solver cannot fit
# (`can_fit`; its θ block would stay at zero and the solution would look
# fitted), then the solver's own whole-tree requirements (`validate_model`).
# Both checks run once per distinct station tree — the base and each
# `antennas` entry's effective pair — with the can_fit error naming the station
# whose entry carries the component. `accepted` finishes that error with the
# component form the solver family does fit. Returns `m`; the runner
# resolves it against the antenna table.
function _vet_model(solver, m::GainModel, accepted, spec = nothing)
    for (antenna, tree) in _antenna_variants(m)
        at = antenna === nothing ? "" : " (antenna $(repr(antenna)) entry)"
        for tc in Calibration._flatten_components(tree)
            # Without a geometry `can_fit` gets `nothing`, so a capability that
            # needs one fails there instead of being answered from a default.
            Fring.can_fit(solver, tc, isnothing(spec) ? nothing : spec.geom) || throw(
                ArgumentError(
                    "$(nameof(typeof(solver))) cannot fit the component " *
                        "$(Calibration.component_label(tc))$at; its parameters would " *
                        "never be solved. " * accepted,
                ),
            )
        end
        Fring.validate_model(solver, tree)
    end
    return m
end

# The distinct station trees a model assigns, as `antenna => (; phase, logamp)`
# pairs (`nothing` for the base).
function _antenna_variants(m::Calibration.GainModel)
    vars = Pair{Any, Any}[nothing => (; phase = m.phase, logamp = m.logamp)]
    for k in keys(m.antennas)
        push!(vars, k => Calibration.antenna_components(m, k))
    end
    return vars
end

solver_model(s::Bandpass, spec) = _vet_model(
    s.smoother, s.model,
    "`JointSmoother` fits components of any term with `Ti = <PerScan, GlobalTime, " *
        "InstrumentScans or TimeBlocks>` — a time segmentation whose segments are whole " *
        "scans — and `prior = <an IIDPrior, or an OUPrior, a CARMAPrior or a " *
        "RandomWalkPrior with an init along Frequency>`. See `JointSmoother`.",
    spec,
)

supports_antenna_heterogeneity(::Bandpass) = true

Fring.can_fit(s::Adhoc, tc, geom) = Fring._fits_adhoc_track(tc, s.strategy)
Fring.validate_model(::Adhoc, model) = Fring._validate_adhoc_model(model)

solver_model(s::Adhoc, spec) = _vet_model(
    s, s.model,
    "`Adhoc` fits a phase and an optional logamp `GainComponent(ConstantTerm(); Ti = PerIntegration(), " *
        "Frequency = GlobalFrequency(), Feed = SharedFeeds() or PerFeed(), prior = " *
        "<an IIDPrior, or an OUPrior, a CARMAPrior or a RandomWalkPrior with an init along Ti, or for `MarginalizePhases` " *
        "a first-order RandomWalkPrior without one>)` — see `default_adhoc_model`.",
    spec,
)

# ── Bandpass: accumulate per scan group, then one joint solve ────────────────

function _group_setup(::Bandpass, ctx::SolveContext)
    layout = ctx.layout
    # The accumulators' labels, shared by every scan group: each stored cross
    # pair and feed pair of the set.
    members = [ms for group in values(ctx.groups) for ms in values(group)]
    antenna_pairs, feeds = Fring._cross_cell_labels(
        map(Fring._member_antenna_pairs, members), map(feed_pairs, members), ctx.geom,
    )
    # `ctx.layout` holds only the bandpass model's components. The two observables are
    # located by name through the layout's component tree: the flat `plans` list
    # carries one entry per station-signature group, so its positions stop naming
    # them as soon as a model differs across stations.
    return (;
        antenna_pairs, feeds, layout, geom = ctx.geom,
        paths = (;
            phase = Fring._bandpass_paths(layout.plantree, :phase),
            logamp = Fring._bandpass_paths(layout.plantree, :logamp),
        ),
    )
end

function _solve_group(s::Bandpass, ctx::SolveContext, setup, group)
    rl, wl = Fring.accumulate_bandpass(
        group, ctx.geom, setup.antenna_pairs, setup.feeds; executor = inner_executor(ctx.exec),
    )
    # `ti` locates this scan on the solve's global time axis, which is how a
    # time-segmented bandpass tells which segment the scan belongs to. A scan
    # lies within one segment of any segmentation coarser than a scan, so its
    # first sample names the segment.
    t0 = minimum(minimum(XRadio.times(ms)) for ms in values(group))
    sources = unique(only(XRadio.sources(ms)) for ms in values(group))
    length(sources) == 1 || throw(
        ArgumentError("a scan group observes several sources: $(join(sources, ", "))")
    )
    return (; rl, wl, ti = Calibration._time_index(ctx.geom, t0), source = String(only(sources)))
end

function solve(s::Bandpass, ctx::SolveContext)
    setup = _group_setup(s, ctx)
    results = each_group(group -> _solve_group(s, ctx, setup, group), ctx)
    isempty(results) && return (; nscans = 0)     # no scans → bandpass stays 0
    report = Fring._solve_bandpass!(
        s.smoother, ctx.θ, results, setup; gauge = ctx.gauge, s.source, s.strategy, executor = inner_executor(ctx.exec),
    )
    # The solve's per-track record travels with the solution's info, so a
    # consumer can tell a measured bandpass track from a placeholder without
    # re-deriving it from the gains (where the two look identical).
    return (;
        nscans = length(results),
        sources = unique(String[r.source for r in results]),
        report...,
    )
end

# ── Adhoc: per-scan per-AP phase solve ──────────────────────────────────

_group_setup(::Adhoc, ctx::SolveContext) = (; ctx.layout, plans = Fring._adhoc_plans(ctx.model, ctx.layout))

_solve_group(s::Adhoc, ctx::SolveContext, setup, group) = Fring.adhoc_scan!(
    ctx.θ, group, ctx.geom, setup, ctx.gauge;
    executor = inner_executor(ctx.exec), s.source, s.strategy, s.hyper_optimizer, s.hyper_tolerance,
)

function solve(s::Adhoc, ctx::SolveContext)
    setup = _group_setup(s, ctx)
    results = each_group(group -> _solve_group(s, ctx, setup, group), ctx)
    isempty(results) && return (; nscans = 0)
    sort!(results; by = r -> only(lookup(r.phase, Ti)))
    priors = DimensionalData.DimStack(map(obs -> cat((r[obs] for r in results)...; dims = Ti), (; phase = :phase, logamp = :logamp)))
    return (; nscans = length(results), priors, _strategy_info(s.strategy, filter(r -> haskey(r, :power), results))...)
end

# What `sol.info` holds of the strategy's report over the scans it solved.
_strategy_info(::AbstractStrategy, results) = (;)
_strategy_info(::MarginalizePhases, results) = isempty(results) ? (;) :
    (; resultant = cat((r.resultant for r in results)...; dims = Ti), power = _cat_scans([r.power for r in results]))

# Per-scan arrays over `(AntennaPair, FeedPair, Ti)` as one over every pair either
# axis holds in any scan, `NaN` where a scan has none.
function _cat_scans(arrays)
    union_of(D) = DimensionalData.Categorical(sort(unique(Iterators.flatten(lookup(A, D) for A in arrays))); order = DimensionalData.Unordered())
    out = fill(NaN, AntennaPair(union_of(AntennaPair)), FeedPair(union_of(FeedPair)), Ti(reduce(vcat, collect.(lookup.(arrays, Ti)))))
    k = 0
    for A in arrays, (j, t) in pairs(lookup(A, Ti))
        k += 1
        for (i, f) in pairs(lookup(A, FeedPair)), (b, p) in pairs(lookup(A, AntennaPair))
            out[AntennaPair(At(p)), FeedPair(At(f)), Ti(k)] = A[AntennaPair(b), FeedPair(i), Ti(j)]
        end
    end
    return out
end
