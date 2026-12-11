# ── Pure forward evaluation ──────────────────────────────────────────────────
#
# `evaluate_gains(layout, θ)` maps a parameter vector to gains. The map is pure:
# no mutation of θ, no global state, allocation only of the output array, and
# type-stable (checked by `@inferred` in the tests), so it can be traced by AD
# or Reactant. The WLS solvers predict visibilities through this same map.
#
# The map recurses the layout's `plantree` (a `NamedTuple` mirroring the model,
# so names are compile-time constants) and, at each component, slices its shaped
# leaf straight out of θ by the plan's `range`/`shape`, then reads the parameter
# block its `(feed, ti, c)` selects — no offset tables, no Dicts, no closures on
# the hot path. `θ` is a plain vector of any real element type.

# Sum a group's (phase or log-amp) component contributions for one
# (ant, feed, ti, c) cell. Recursion over the group's nodes — the concretely
# typed value tuple of the `NamedTuple` — keeps each plan's type known, so
# `term_eval` dispatches statically and the walk unrolls.
@inline _sum_group(ptree::NamedTuple, θ, ant, feed, ti, c) =
    _sum_nodes(values(ptree), θ, ant, feed, ti, c)
@inline _sum_nodes(::Tuple{}, θ, ant, feed, ti, c) = zero(eltype(θ))
@inline function _sum_nodes(nodes::Tuple, θ, ant, feed, ti, c)
    here = _node_value(first(nodes), θ, ant, feed, ti, c)
    return here + _sum_nodes(Base.tail(nodes), θ, ant, feed, ti, c)
end

# A nested group (e.g. `sbd`) recurses; a leaf component evaluates its term.
@inline _node_value(sub::NamedTuple, θ, ant, feed, ti, c) =
    _sum_group(sub, θ, ant, feed, ti, c)

# A station-heterogeneous name routes the station through its own signature
# group's plan — with the group-local antenna index, since each group's leaf
# spans only its own stations. A station in no group carries the component
# not at all: zero contribution, i.e. a unit gain factor.
@inline function _node_value(g::GroupedComponentPlan, θ, ant, feed, ti, c)
    gi = g.group_of[ant]
    gi == 0 && return zero(eltype(θ))
    return _grouped_value(values(g.groups), gi, θ, g.local_of[ant], feed, ti, c)
end

# Recursion over the concretely typed plan tuple, peeling until the station's
# group is first — so each plan's type stays known and `term_eval` dispatches
# statically, as in `_sum_nodes`.
@inline _grouped_value(::Tuple{}, gi, θ, ant, feed, ti, c) = zero(eltype(θ))
@inline function _grouped_value(plans::Tuple, gi, θ, ant, feed, ti, c)
    gi == 1 && return _node_value(first(plans), θ, ant, feed, ti, c)
    return _grouped_value(Base.tail(plans), gi - 1, θ, ant, feed, ti, c)
end
@inline _node_value(plan::ComponentPlan, θ, ant, feed, ti, c) =
    _leaf_value(plan, _component_leaf(plan, θ), ant, feed, ti, c)

# A component's term at one (ant, feed, ti, c) cell from its shaped leaf.
@inline function _leaf_value(plan::ComponentPlan, leaf, ant, feed, ti, c)
    t = plan.term
    @inbounds ts = plan.tseg_id[ti]
    @inbounds fs = plan.fseg_id[c]
    x = _cell_coordinates(t, plan, ti, c)
    @inbounds shapes = param_shapes(t, plan.nchan_seg[fs])
    node = _feed_node(plan.tying, feed)
    node == 0 && return zero(eltype(leaf))
    return term_eval(t, _block_params(shapes, _leaf_block(leaf, node, fs, ts, ant)), x)
end

# The parameter run of one block: the 1-D view over the leaf's `:param` axis at
# `(node, fs, ts, ant)`. The layout reserved exactly `nparams_per_block` entries
# there, so the block is in bounds by construction.
@inline _leaf_block(leaf, node, fs, ts, ant) = @inbounds view(leaf, :, node, fs, ts, ant)

# The coordinates a term declares through `term_axes`, under their names. The
# declaration is a compile-time constant for a concrete term, so the selection
# folds away and each `term_eval` sees concretely-typed scalars.
@inline _cell_coordinates(t::AbstractGainTerm, plan::ComponentPlan, ti, c) =
    NamedTuple{map(DimensionalData.name, term_axes(t))}(_axis_values(term_axes(t), plan, ti, c))

@inline _axis_values(::Tuple{}, plan, ti, c) = ()
@inline function _axis_values(names::Tuple, plan, ti, c)
    v = first(names) === Frequency ? (@inbounds plan.xf[c]) : (@inbounds plan.xt[ti])
    return (v, _axis_values(Base.tail(names), plan, ti, c)...)
end

# Name the parameters of one block: the declared names, in declaration order,
# over the block view (1-based). The block is in bounds by construction — this is
# the one place that knows it, which is why the terms need no bounds assertion.
@inline _block_params(shapes::NamedTuple{names}, block) where {names} =
    NamedTuple{names}(_shaped_params(values(shapes), block, 1))

@inline _shaped_params(::Tuple{}, block, off) = ()
@inline function _shaped_params(shapes::Tuple, block, off)
    p = _shaped_param(first(shapes), block, off)
    return (p, _shaped_params(Base.tail(shapes), block, off + prod(first(shapes)))...)
end

@inline _shaped_param(::Tuple{}, block, off) = @inbounds block[off]
@inline _shaped_param(shape::Tuple{Integer}, block, off) =
    @inbounds view(block, off:(off + shape[1] - 1))

"""
    evaluate_gains(layout::ParameterLayout, θ) -> Array{Complex,4}

Pure forward map θ → complex antenna gains of shape `(nchan, ntime, nant, nfeed)`,
where the last axis is the feed. `gain = exp(Σ logamp) · cis(Σ phase)`.
Element type follows `eltype(θ)` (so AD / Reactant tracing flows through).
"""
function evaluate_gains(lay::ParameterLayout, θ::AbstractVector)
    length(θ) == lay.nθ ||
        throw(DimensionMismatch("evaluate_gains: θ has length $(length(θ)), expected $(lay.nθ)"))
    T = float(eltype(θ))
    gains = Array{Complex{T}}(undef, lay.nchan, lay.ntime, lay.nant, lay.nfeed)
    pp = lay.plantree.phase
    lp = lay.plantree.logamp
    # Spanning `gains`'s own axes is what lets the compiler drop the bounds
    # check on the store; the `@inbounds` is still carrying the plans' grid
    # tables, which `_check_window` and the layout invariants guarantee.
    @inbounds for feed in axes(gains, 4), ant in axes(gains, 3),
            ti in axes(gains, 2), c in axes(gains, 1)
        phase = _sum_group(pp, θ, ant, feed, ti, c)
        logamp = _sum_group(lp, θ, ant, feed, ti, c)
        gains[c, ti, ant, feed] = exp(logamp) * cis(phase)
    end
    return gains
end

# The evaluation loop reads the plans' grid tables at these indices under
# `@inbounds`, so an out-of-range index must be rejected up front — the
# alternative is a silent read of arbitrary memory, not a `BoundsError`.
function _check_window(idx, n::Int, argname::AbstractString, axis::AbstractString)
    isempty(idx) && return nothing
    lo, hi = extrema(idx)
    (1 <= lo && hi <= n) || throw(
        ArgumentError(
            "evaluate_gains: $argname has indices spanning $lo:$hi, outside the " *
                "layout's $axis grid 1:$n"
        )
    )
    return nothing
end

"""
    evaluate_gains(layout::ParameterLayout, θ, chan_idx, ti_idx) -> Array{Complex,4}

Windowed pure forward map: gains of shape `(length(chan_idx), length(ti_idx),
nant, nfeed)` at the given GLOBAL channel and time indices (into `layout`'s geometry).
Use this to evaluate the gains one Measurement Set needs without materializing
the full `(nchan_total, ntime_total, …)` array.
"""
function evaluate_gains(
        lay::ParameterLayout, θ::AbstractVector,
        chan_idx::AbstractVector{<:Integer}, ti_idx::AbstractVector{<:Integer},
    )
    length(θ) == lay.nθ ||
        throw(DimensionMismatch("evaluate_gains: θ has length $(length(θ)), expected $(lay.nθ)"))
    _check_window(chan_idx, lay.nchan, "chan_idx", "channel")
    _check_window(ti_idx, lay.ntime, "ti_idx", "time")
    T = float(eltype(θ))
    gains = Array{Complex{T}}(undef, length(chan_idx), length(ti_idx), lay.nant, lay.nfeed)
    pp = lay.plantree.phase
    lp = lay.plantree.logamp
    @inbounds for feed in axes(gains, 4), ant in axes(gains, 3)
        for (tii, ti) in zip(axes(gains, 2), ti_idx), (ci, c) in zip(axes(gains, 1), chan_idx)
            phase = _sum_group(pp, θ, ant, feed, ti, c)
            logamp = _sum_group(lp, θ, ant, feed, ti, c)
            gains[ci, tii, ant, feed] = exp(logamp) * cis(phase)
        end
    end
    return gains
end

"""
    evaluate_gains(layout::ParameterLayout, θ, solve_geom::DataGeometry, target::DataGeometry;
                   chan_idx = …, ti_idx = …, time_span = nothing)

Forward map onto a FOREIGN grid: gains of shape `(length(chan_idx),
length(ti_idx), nant, nfeed)` for the samples of `target` selected by
`chan_idx`/`ti_idx`, evaluated from a θ laid out over `solve_geom` (the geometry
`layout` was planned on).

Each target sample is placed in the solve segment it belongs to — matched by
scan and spw label, or by the segmentation's own bin formula evaluated with the
solve's parameters — so a solution applies to data sampled differently from the
grid it was fit on: a segmentation coarser than the data has a segment covering
every sample, which is exactly the statement that the gain is constant across
it. A sample with no such segment is an error, naming the segmentation that
could not place it; that is the "coarser is fine, finer is not" contract.

`time_span` is the interval the selected samples integrate over (the time
coordinate's `integration_time`), one number for all of them or one per sample;
where the segmentation bins a coordinate, a sample whose span crosses a bin
boundary is rejected rather than assigned by its center.

Coordinates (a `Delay`'s `f − f0`, a `Polynomial`'s scaled offset) are read
pointwise from the solution's own resolved state, so they stay in the basis θ
was fit in.
"""
function evaluate_gains(
        lay::ParameterLayout, θ::AbstractVector, solve_geom::DataGeometry, target::DataGeometry;
        chan_idx::AbstractVector{<:Integer} = Base.OneTo(nchannels(target)),
        ti_idx::AbstractVector{<:Integer} = Base.OneTo(ntimes(target)),
        time_span = nothing,
    )
    length(θ) == lay.nθ ||
        throw(DimensionMismatch("evaluate_gains: θ has length $(length(θ)), expected $(lay.nθ)"))
    pp = _resolve_tree(lay.plantree.phase, solve_geom, target, chan_idx, ti_idx, time_span)
    lp = _resolve_tree(lay.plantree.logamp, solve_geom, target, chan_idx, ti_idx, time_span)
    T = float(eltype(θ))
    gains = Array{Complex{T}}(undef, length(chan_idx), length(ti_idx), lay.nant, lay.nfeed)
    @inbounds for feed in axes(gains, 4), ant in axes(gains, 3)
        for ti in axes(gains, 2), c in axes(gains, 1)
            phase = _sum_group(pp, θ, ant, feed, ti, c)
            logamp = _sum_group(lp, θ, ant, feed, ti, c)
            gains[c, ti, ant, feed] = exp(logamp) * cis(phase)
        end
    end
    return gains
end

# Rebuild each plan's grid-indexed tables for the target samples asked for. The
# result is a `ComponentPlan` like any other — tables sized to those samples
# rather than to the solve grid, but still holding solve-side segment ids, which
# is what makes the θ leaf and the coordinate state index correctly — so the
# forward map above is the same walk. Nothing is cached: the tables are
# recomputed per call, O(nchan + ntime) lookups.
_resolve_tree(nt::NamedTuple, solve, target, chan_idx, ti_idx, tspan) =
    map(v -> _resolve_node(v, solve, target, chan_idx, ti_idx, tspan), nt)
_resolve_node(nt::NamedTuple, solve, target, chan_idx, ti_idx, tspan) =
    _resolve_tree(nt, solve, target, chan_idx, ti_idx, tspan)
_resolve_node(g::GroupedComponentPlan, solve, target, chan_idx, ti_idx, tspan) =
    GroupedComponentPlan(
    map(p -> _resolve_node(p, solve, target, chan_idx, ti_idx, tspan), g.groups),
    g.antennas, g.group_of, g.local_of,
)

function _resolve_node(plan::ComponentPlan, solve, target, chan_idx, ti_idx, tspan)
    t = plan.term
    ax = term_axes(t)
    fseg = freq_segment_ids(plan.fseg, solve, target; chan_idx)
    tseg = time_segment_ids(plan.tseg, solve, target; ti_idx, time_span = tspan)
    xf = Frequency in ax ?
        [freq_coordinate(t, target.channel_freqs[c], plan.fstate, fseg[k]) for (k, c) in enumerate(chan_idx)] :
        zeros(Float64, length(chan_idx))
    xt = Ti in ax ?
        [time_coordinate(t, target.times[i], plan.tstate, tseg[k]) for (k, i) in enumerate(ti_idx)] :
        zeros(Float64, length(ti_idx))
    return ComponentPlan(
        t, plan.tseg, plan.fseg, tseg, fseg, xf, xt, plan.nchan_seg, plan.tying,
        plan.range, plan.shape, plan.fstate, plan.tstate, plan.priors, plan.path,
    )
end
