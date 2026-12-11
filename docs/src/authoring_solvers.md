```@meta
CurrentModule = Gustavo
```

# [Authoring a solver](@id authoring-solvers)

A solver reads the data itself: it declares the gain
model it solves and fits it, reading each scan group through
[`each_group`](@ref) as many times as its solve needs. This page is the solver contract, followed by a
worked example: the shipped per-integration gain solver, [`Adhoc`](@ref).

A solver is an [`AbstractSolver`](@ref): `fit(solver, data)` takes a solver and
data to a [`CalibrationSolution`](@ref). The fringe closure is the one fit that
does not start from data: `fit(::FringeClosure, detections)` takes the detections
a [`FringeSearch`](@ref Gustavo.Fring.FringeSearch) returns, and `FringeClosure`
is not an `AbstractSolver`. Corrections, which
change the data a later fit reads, are functions that modify a Measurement Set
in place and return it, such as [`scale_weights!`](@ref) and
[`calibrate!`](@ref); they are applied to the data before `fit` is called.

## The contract at a glance

An `AbstractSolver` subtype implements [`solve`](@ref) and some of these hooks:

| Hook | Answers | Default |
|:-----|:--------|:--------|
| [`solver_model`](@ref) | what gain model does this solver solve? | no components |
| [`solver_gauge`](@ref) | the gauge that fixes the solver's undetermined station values | `nothing` |
| [`solve`](@ref) | fill θ; return diagnostics | required |
| [`supports_antenna_heterogeneity`](@ref) | can the solver loop over ragged station blocks? | `false` |
| [`can_fit`](@ref) | can the solver fit this component? | `false` |
| [`validate_model`](@ref) | does the whole model meet the solver's requirements? | accepts |

The hooks are `public` in `Gustavo` but not exported, so a solver defined
outside the package extends them qualified, `Gustavo.solve(s::MySolver, ctx) = …`.
The worked example below is Gustavo's own code, written inside the module.

The execution model behind them:

- **A solver reads scan groups, never the whole set.** `each_group(f, ctx)`
  reads each scan group of the data `fit` was given into memory and calls
  `f(group)`, where `group` is a `ProcessingSet` holding one Measurement Set
  per spectral window of the scan.
  `GeometryWindow(ctx.geom, ms)` addresses a Measurement Set in the solve's
  index space. `each_group` returns `f`'s results in group order. A solve that iterates, such as a residual
  re-search, calls `each_group` once per round.
- **A solver carries its own gauge.** The built-in solvers take a `gauge` keyword,
  `ZeroSumPhase()` by default, and `solver_gauge(solver)` returns it. `fit` resolves the station codes
  of the returned gauge against the run's antenna table and hands the result to
  `solve` as `ctx.gauge`. A solver without a `solver_gauge` method has none:
  `ctx.gauge` is `nothing`.
- **Each solver solves its own private θ.** `solver_model(solver, spec)`
  compiles to a per-solver parameter layout; no solver's θ block is shared with
  or visible to another fit's. Gains compose multiplicatively across fits,
  so a solver needing "the same" column as an earlier fit compiles its own
  private copy instead of writing into the other's.
- **`f` may run concurrently across groups.** It returns each scan's
  contribution and `solve` combines the returned vector, so a solver needs no
  locking. Per-scan θ entries are disjoint, so `f` may also write the θ entries
  of its own scan directly.

## Worked example: the adhoc solver

[`Adhoc`](@ref) solves a per-integration station phase and log-amplitude on data the
fringe (and bandpass) solutions have already corrected. A new gain term, if an effect needs one, is authored
separately (see [Authoring a new gain term](@ref authoring-terms)); this solver
uses the ordinary `ConstantTerm`.

### The declaration and its model

The solver carries the `GainModel` it solves and the gauge that sets each
AP's common phase:

```julia
Base.@kwdef struct Adhoc{M <: GainModel, G <: AbstractGauge} <: AbstractSolver
    model::M = Fring.default_adhoc_model()
    gauge::G = ZeroSumPhase()
end
```

`solver_model` returns that model after vetting it against the solver,
before any data is read: every component must pass
[`can_fit`](@ref) for the solver, and the whole tree
must pass [`validate_model`](@ref). A rejected
component throws, naming what the solver accepts, rather than leaving a θ
block at zero:

```julia
Fring.can_fit(::Adhoc, tc, geom) = Fring._fits_adhoc_track(tc)
Fring.validate_model(::Adhoc, model) = Fring._validate_adhoc_model(model)

solver_model(s::Adhoc, spec) = _vet_model(
    s, s.model,
    "`Adhoc` fits a phase and an optional logamp `GainComponent(ConstantTerm(); Ti = PerIntegration(), " *
        "Frequency = GlobalFrequency(), Feed = SharedFeeds() or PerFeed(), prior = " *
        "<an IIDPrior, or an OUPrior, a CARMAPrior or a RandomWalkPrior with an init along Ti>)` " *
        "— see `default_adhoc_model`.",
    spec,
)
```

### The solve

`solve` locates the solver's θ blocks once, then solves each scan group. The
adhoc gains are per scan, so each group writes only its own θ entries and the
per-group function writes θ directly. It fixes the per-scan constant with
`ctx.gauge`, the solver's own gauge. The returned `NamedTuple` is the solver's
diagnostics:

```julia
_group_setup(::Adhoc, ctx::SolveContext) =
    (; ctx.layout, plans = Fring._adhoc_plans(ctx.model, ctx.layout))

_solve_group(s::Adhoc, ctx::SolveContext, setup, group) = Fring.adhoc_scan!(
    ctx.θ, group, ctx.geom, setup, ctx.gauge;
    executor = inner_executor(ctx.exec),
)

function solve(s::Adhoc, ctx::SolveContext)
    setup = _group_setup(s, ctx)
    results = each_group(group -> _solve_group(s, ctx, setup, group), ctx)
    isempty(results) && return (; nscans = 0)
    sort!(results; by = r -> only(lookup(r.phase, Ti)))
    priors = DimensionalData.DimStack(map(obs -> cat((r[obs] for r in results)...; dims = Ti), (; phase = :phase, logamp = :logamp)))
    return (; nscans = length(results), priors)
end
```

`_adhoc_plans` is a **signature router**: a `findfirst` over the compiled
components' types (here, the ones with a `PerIntegration` time segmentation),
never a hardcoded index. It only has to be unambiguous within the solver's own
model, which `can_fit` has already restricted. A solver whose model names the
component it needs can skip routers and reach it through
`ctx.layout.plantree`.

## Diagnostics and logging

The `NamedTuple` `solve` returns **is** the solver logging interface: every key
lands in the solution's diagnostics, `sol.info`. The runner adds `t_pass` and `timing`, a `DimStack` over `Scan` (scan names). A per-scan quantity
is a vector built from `each_group`'s results, which are already in scan-group
order:

```julia
results = each_group(group -> residual_rms(group, ctx.geom), ctx)
return (; residual_rms = results)
```

## Station heterogeneity

By default a solver receives station-uniform models only: the runner rejects a
model whose component signatures differ across stations, naming the differing
component, so an undeclared solver never gets θ blocks it would silently
leave unsolved. A solver that can handle raggedness declares

```julia
supports_antenna_heterogeneity(::MySolver) = true
```

and writes its solve as a loop over
[`antenna_blocks`](@ref Gustavo.Calibration.antenna_blocks)`(layout, θ, :phase, :name)`
— each block is `(; antennas, θ, plan)`: the global station indices it spans,
a shaped view into θ, and the block's own segment tables. A uniform model
yields exactly one block spanning every station, so the loop costs nothing in
the common case. Gauge caution: the blocks of one component share a *single*
physical degeneracy — place the gauge constraint once across the union of the
blocks' stations, not per block.

## Selecting scans

A fit reads every scan of the data it is given; there is no per-fit
selection. To fit a subset of the scans, fit that subset, then
divide its solution out of the full data before the next fit:

    fr = fit(FringeClosure(; gauge), fit(FringeSearch(), data))
    bp = fit(Bandpass(; model, gauge), calibrate(fr, calibrator_scans; flag_bad = false, apply_flags = false))
    corrected = calibrate(fr, data; flag_bad = false, apply_flags = false)
    calibrate!(bp, corrected; flag_bad = false, apply_flags = false)
    ad = fit(Adhoc(; gauge), corrected)
