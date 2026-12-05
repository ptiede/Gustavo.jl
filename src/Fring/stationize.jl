# ── Per-feed stationization with closure ─────────────────────────────────────
#
# Weighted least squares turning per-baseline fringe detections into
# per-(station, feed) delays and rates. The incidence, the use of every
# correlation product, the row weights and the gauge are derived in
# `docs/src/fringe_fitting.md`.
#
# The per-antenna response is taken as diagonal, so leakage goes to the
# residuals, and there is no parallactic-angle term. Modeling either means
# adding a component; neither is checked for here.

# ── Robust losses ───────────────────────────────────────────────────────────
#
# A robust loss ρ downweights the station solves' inconsistent rows on
# the normalized squared residual u = (z/f)², where z = resid·√w and f is the
# loss scale. Because `w` is the noise model's inverse variance (`_row_weight`),
# z is already in units of predicted σ and u is dimensionless. The scale must
# not be re-estimated from the residuals themselves: that makes the effective
# threshold independent of how many rows are in the system, whereas a fitted
# scale shrinks with the degrees of freedom, tightening a nominal cut on
# exactly the weak scans that can least afford it.
#
# Each loss supplies `robust_weight(loss, u) = ρ′(u)`, the IRLS multiplier on a
# row's weight.

"""
    AbstractRobustLoss

Robust loss family for the station solves — how strongly a row inconsistent
with the closing solution is downweighted. Members: [`LeastSquares`](@ref),
[`SoftL1`](@ref), [`Huber`](@ref), [`Cauchy`](@ref). Selected through
[`Stationization`](@ref)'s `loss` field, scaled by its `loss_scale`.
"""
abstract type AbstractRobustLoss end

"""
    LeastSquares()

No robust downweighting: every row keeps its full noise-model weight, and
the solve is plain weighted least squares. The default.
"""
struct LeastSquares <: AbstractRobustLoss end

"""
    SoftL1()

Smooth L1: `ρ(u) = 2(√(1+u) − 1)`. Quadratic for `u ≪ 1` and linear far out, so
a grossly inconsistent row contributes a bounded gradient instead of dominating
the fit.
"""
struct SoftL1 <: AbstractRobustLoss end

"""
    Huber()

`ρ(u) = u` for `u ≤ 1`, `2√u − 1` beyond: full weight inside the scale, L1
outside. Sharper than [`SoftL1`](@ref) at the transition.
"""
struct Huber <: AbstractRobustLoss end

"""
    Cauchy()

`ρ(u) = ln(1 + u)`. Redescending — weight falls off as `1/u`, so a far outlier
is suppressed much harder than under [`SoftL1`](@ref) or [`Huber`](@ref), at
the cost of a loss that is no longer convex in the residual.
"""
struct Cauchy <: AbstractRobustLoss end

"""
    OutlierMixture(; peak_height = false, snr_max = nothing)

Each detection is either explained by the station values, with its noise
model's variance plus a floor `s_c²`, or not, at probability `π_c`, with a
value spread evenly over the delay or rate window its search covered, or the
turn for a phase. The class `c` is the row's observable and whether the
detection relates the same feed index on its two stations or different ones.
`s_c` and `π_c` are estimated by EM along with the station values, starting
from the [`SoftL1`](@ref) solution; no detection leaves the system. The floor
enters only the probability of being explained: the station values weight a
detection by that probability over its noise variance, so explained detections
keep their relative weights as under [`LeastSquares`](@ref).
An accepted detection (`pfa ≤ pfa_max`) more likely unexplained than not is
reported.

With `peak_height = true`, a row's likelihood also reads its detection's peak
SNR `s` and the number `N` of independent cells its own search covered (the
stack's `search_cells`), and an unexplained row is either noise or a fault:

    (1 − π_n)·p₁(s)·[(1 − π_b)·N(y; aᵀx, σ² + s_c²) + π_b/W] + π_n·p₀(s)/W

with `W` the width of its search window. `p₀(s) = N s e^{−s²/2} (1 − e^{−s²/2})^{N−1}`
is the density of the largest of `N` noise cells, whose upper tail is
`fringe_pfa(s, N)`: the false-alarm probability of the one search, not the
family-wise `pfa` that `pfa_max` gates. `p₁(s) = ∫ Rice(s; ρ, 1) p(ρ) dρ`, with `p(ρ)`
log-uniform on `[1, snr_max]`, is that of a peak with signal. `snr_max`
defaults to the largest detection SNR in the system. `π_n` and `π_b` are
estimated per class. The EM takes every row at its noise variance, `σ²`
unscaled by `weak_sys_scale` for detections above `pfa_max`, which still join
no fringe group. A row is explained when its probability of being explained
exceeds ½; one more likely a fault than not is reported and listed in the
solution's `info.faults`, and noise rows are not.
"""
Base.@kwdef struct OutlierMixture{S <: Union{Nothing, Real}} <: AbstractRobustLoss
    peak_height::Bool = false
    snr_max::S = nothing
end

# ρ′(u): the IRLS weight multiplier at normalized squared residual `u ≥ 0`.
robust_weight(::LeastSquares, u::Real) = one(u)
robust_weight(::SoftL1, u::Real) = inv(sqrt(1 + u))
robust_weight(::Huber, u::Real) = u <= 1 ? one(u) : inv(sqrt(u))
robust_weight(::Cauchy, u::Real) = inv(1 + u)

"""
    Stationization(; eltype = Float64, pfa_max, weak_sys_scale, loss, loss_scale,
                     irls_iters, systematic_delay, systematic_delay_rate, systematic_phase,
                     max_em_iterations, em_tolerance)
    Stationization{T}(; kw...)

Options for [`solve_antenna_systems!`](@ref).

`eltype` (or `T`) is the floating-point type the station systems are built and
solved in, whatever the detections' own type. The default `Float64` is
deliberate: weak rows sit ~1e-5 below accepted ones in `√w`, near `Float32`'s
rank tolerance.

`pfa_max` is the solve's one detection threshold, read against each
detection's family-wise false-alarm probability (see [`Detection`](@ref)).
It governs connectivity alone: a detection at or below it joins its two
stations into one fringe group, and a (station, scan) is calibrated only
when such a detection reaches it. A detection above it still contributes its
row — with every systematic floor multiplied by `weak_sys_scale` — but never
joins stations into a group, so a marginal baseline is measured at the
fringe location the accepted detections fixed without being able to invent
one.

Every correlation product contributes a row to each system the model has;
which parameters a row touches is set by the model's feed tying.

`loss`/`loss_scale`/`irls_iters` control robust downweighting. The default
`loss = LeastSquares()` does none. Under any other loss, after each solve, each row's weight is rescaled by
`robust_weight(loss, (z/loss_scale)^2)` at its noise-normalized residual
`z = resid·√w`, and the system re-solved, up to `irls_iters` times. A false
fringe is closure-inconsistent, lands far out in `z`, and is suppressed.
Weights come from the noise model rather than the residual spread, so
`loss_scale` cuts at the same effective threshold whatever the system size.

`systematic_delay` (seconds), `systematic_delay_rate` (seconds per second) and
`systematic_phase` (radians) are floors added in quadrature to a row's CRB
uncertainty: `w = 1/(σ_CRB² + systematic²)`. A rate row's floor is
`systematic_delay_rate` times its scan's mean frequency (`freq_mean`), since a
non-dispersive delay rate τ̇ moves the fringe rate by `ν·τ̇`. All default to 0. A floor above the
CRB σ of a scan's rows gives them equal weight, and the robust loss can then
no longer tell which side of an inconsistent closure is wrong: it splits the
misfit among the closure's rows instead of leaving it on the weakest.
`weak_sys_scale` multiplies the total σ of an above-threshold row, floor
included, except in the EM of an `OutlierMixture(; peak_height = true)`.

A model whose priors along time give hyperparameters as densities, or the
[`OutlierMixture`](@ref) loss, makes the solve an EM over those parameters,
which stops once a cycle moves no log hyperparameter or outlier fraction, nor
any floor's square relative to its detections' median noise variance, by more
than `em_tolerance`, and warns after `max_em_iterations`.
"""
struct Stationization{T <: AbstractFloat, L <: AbstractRobustLoss}
    pfa_max::T
    weak_sys_scale::T
    loss::L
    loss_scale::T
    irls_iters::Int
    systematic_delay::T
    systematic_delay_rate::T
    systematic_phase::T
    max_em_iterations::Int
    em_tolerance::T
end

Stationization(; eltype::Type{<:AbstractFloat} = Float64, kw...) = Stationization{eltype}(; kw...)

function Stationization{T}(;
        pfa_max = 1.0e-4, weak_sys_scale = 1.0e3,
        loss = LeastSquares(), loss_scale = 8.0, irls_iters = 20,
        systematic_delay = 0.0, systematic_delay_rate = 0.0, systematic_phase = 0.0,
        max_em_iterations = 200, em_tolerance = 1.0e-3,
    ) where {T}
    return Stationization{T, typeof(loss)}(
        pfa_max, weak_sys_scale, loss, loss_scale, irls_iters, systematic_delay, systematic_delay_rate,
        systematic_phase, max_em_iterations, em_tolerance,
    )
end

# IRLS weight update. `w` (mutated) is the effective weight vector fed to the
# solver, `w0` the untouched noise-model weights that define the σ scale.
# Returns whether any weight moved enough to be worth another solve.
function _irls_weights!(w, w0, loss::AbstractRobustLoss, scale::Real, resid)
    changed = false
    f2 = scale^2
    for i in eachindex(w, w0, resid)
        u = resid[i]^2 * w0[i] / f2
        wi = w0[i] * robust_weight(loss, u)
        abs(wi - w[i]) > 1.0e-12 * w0[i] && (changed = true)
        w[i] = wi
    end
    return changed
end

# ── Row weights: the noise model, in each observable's own units ────────────
#
# Every row's weight is `1/σ²` with σ the CRB uncertainty of that measurement,
# derived in `docs/src/fringe_fitting.md`, plus a systematic floor in
# quadrature. The delay and rate σ carry the array's frequency and time extent.
#
# The spreads matter only for the robust loss. A weighted least-squares solution
# is invariant under scaling every weight in a system by a common constant, and
# σ_ν/σ_t are common to all rows of one scan, so getting them wrong cannot move
# the fit. What they fix is the meaning of `z = resid·√w`: with a true inverse
# variance, z is in units of σ and `loss_scale` is the same dimensionless number
# for both observables.

# RMS spread of a coordinate about its mean — the CRB lever arm. For channels
# uniformly filling a band of width B this is B/√12, HOPS's `√12` factor; taking
# the actual spread instead generalizes correctly to sparse or unevenly spaced
# bands (VGOS), where assuming contiguity overstates the lever arm.
function _rms_spread(xs)
    n = length(xs)
    n > 1 || return 0.0
    μ = sum(xs) / n
    return sqrt(sum(x -> (x - μ)^2, xs) / n)
end

# Statistical σ of one observable, from the CRB.
_sigma_stat(kind::Symbol, snr::Real, σ_ν::Real, σ_t::Real) =
    kind === :delay ? inv(2π * σ_ν * snr) : kind === :rate ? inv(2π * σ_t * snr) : inv(snr)

# Inverse-variance weight: statistical σ with a systematic floor in quadrature,
# the whole σ then inflated by `scale` (1 for an accepted detection, and
# `weak_sys_scale` for one above `pfa_max` — see `Stationization`).
_row_weight(σ_stat::Real, σ_sys::Real, scale::Real = 1.0) =
    inv(scale^2 * (σ_stat^2 + σ_sys^2))

# The scan geometry a delay/rate weight needs, or an error naming what is
# missing. A robust loss cannot normalize a delay residual without knowing the
# band it was measured over: the residual is in seconds and the threshold is in
# σ. Rather than silently leaving those rows at full weight — which reads as
# "robust" while downweighting nothing — refuse the combination outright.
function _require_spread(spread, kind::Symbol, loss::AbstractRobustLoss)
    (!isnothing(spread) && spread > 0) && return float(spread)
    loss isa LeastSquares && return 1.0     # unused: a common factor cancels
    what = kind === :delay ? ("freq_rms", "RMS frequency spread (Hz)") :
        ("time_rms", "RMS time spread (s)")
    throw(
        ArgumentError(
            "a $(nameof(typeof(loss))) loss on the $kind system needs the scan's " *
                "$(what[2]) to express residuals in units of σ, but `$(what[1])` is " *
                "$(isnothing(spread) ? "missing" : "$spread"). Supply it (see " *
                "`detection_stack`/`solve_antenna_systems!`), or set " *
                "`Stationization(loss = LeastSquares())` to weight rows by the " *
                "noise model alone.",
        ),
    )
end

# A rate row's systematic floor (Hz): the delay-rate floor at the scan's mean
# frequency.
function _rate_floor(delay_rate, freq_mean)
    iszero(delay_rate) && return zero(delay_rate)
    (!isnothing(freq_mean) && freq_mean > 0) || throw(
        ArgumentError(
            "`Stationization(; systematic_delay_rate = $delay_rate)` needs the scan's mean " *
                "frequency to give a rate row its floor, but `freq_mean` is " *
                "$(isnothing(freq_mean) ? "missing" : "$freq_mean"). Supply it (see " *
                "`detection_stack`), or set `systematic_delay_rate = 0`.",
        ),
    )
    return delay_rate * freq_mean
end

# The frequency segment of `plan` a detection's channels `chans` fall in.
# `nothing` means a search across the whole band, which only a component
# unsplit in frequency can take.
function _stack_segment(plan::ComponentPlan, chans)
    if isnothing(chans)
        plan.shape.Frequency == 1 && return 1
        throw(
            ArgumentError(
                "the component $(join(plan.path, '.')) is split in frequency, but a detection " *
                    "stack records no `channels` to place it in a segment",
            ),
        )
    end
    segs = unique(plan.fseg_id[c] for c in chans)
    length(segs) == 1 || throw(
        ArgumentError(
            "a detection's channels span $(length(segs)) frequency segments of the component " *
                "$(join(plan.path, '.')), which takes one value per segment; search each " *
                "segment on its own, e.g. grouping the data by scan and spectral window",
        ),
    )
    return only(segs)
end


# Move each phase row by whole turns to within half a turn of the value the
# station and source phases predict. Row `i` observes
# `Σ x[A[i]] − Σ x[B[i]] + x[extra[i]]`, from the detection stack `stack[i]`.
# The phases start from the accepted rows: each source phase from its row in
# the heaviest stack that has one, so every baseline of a scan takes the same
# reference, then the station phases along a maximum-weight spanning tree of
# the rows relating one station node to another. Averaging unit phasors node by
# node, weighted by `w`, then refines them until no phase moves by more than
# `tol`.
function _unwrap_phase_rows!(val, A, B, extra, w, accept, stack, nnodes; sweeps = 500, tol = 1.0e-9)
    x = zeros(nnodes)
    used = [i for i in eachindex(val, A, B, extra, w, accept, stack) if accept[i]]
    stack_weight = Dict{Int, Float64}()
    for i in used
        stack_weight[stack[i]] = get(stack_weight, stack[i], 0.0) + w[i]
    end
    reference = Dict{Int, Int}()
    for i in used
        extra[i] == 0 && continue
        r = get(reference, extra[i], 0)
        (r == 0 || (stack_weight[stack[i]], w[i]) > (stack_weight[stack[r]], w[r])) && (reference[extra[i]] = i)
    end
    for (n, i) in reference
        x[n] = val[i]
    end
    # A union–find over station nodes holding each node's phase relative to
    # its root, joined along the heaviest rows first.
    root = collect(1:nnodes)
    offset = zeros(nnodes)
    path = Int[]
    function find(n)
        empty!(path)
        while root[n] != n
            push!(path, n)
            n = root[n]
        end
        total = 0.0
        for m in Iterators.reverse(path)
            total += offset[m]
            root[m], offset[m] = n, total
        end
        return n, isempty(path) ? 0.0 : offset[first(path)]
    end
    for i in sort(used; by = i -> -w[i])
        (length(A[i]) == 1 && length(B[i]) == 1) || continue
        ra, oa = find(only(A[i]))
        rb, ob = find(only(B[i]))
        ra == rb && continue
        target = val[i] - (extra[i] == 0 ? 0.0 : x[extra[i]])
        root[rb], offset[rb] = ra, oa - ob - target
    end
    for n in eachindex(x)
        haskey(reference, n) && continue
        r, o = find(n)
        r == n || (x[n] = o)
    end

    touching = [Tuple{Int, Int}[] for _ in 1:nnodes]
    for i in used
        foreach(n -> push!(touching[n], (i, 1)), A[i])
        foreach(n -> push!(touching[n], (i, -1)), B[i])
        extra[i] == 0 || push!(touching[extra[i]], (i, 1))
    end
    predicted(i) = sum(n -> x[n], A[i]; init = 0.0) - sum(n -> x[n], B[i]; init = 0.0) + (extra[i] == 0 ? 0.0 : x[extra[i]])
    for _ in 1:sweeps
        change = 0.0
        for n in eachindex(touching, x)
            isempty(touching[n]) && continue
            z = sum(((i, σ),) -> w[i] * cis(σ * (val[i] - predicted(i)) + x[n]), touching[n])
            iszero(z) && continue
            step = rem2pi(angle(z) - x[n], RoundNearest)
            x[n] += step
            change = max(change, abs(step))
        end
        change < tol && break
    end
    for i in eachindex(val)
        p = predicted(i)
        val[i] = p + rem2pi(val[i] - p, RoundNearest)
    end
    return val
end

# ── Generic, model-driven station solve ─────────────────────────────────────
#
# `solve_antenna_systems!` has no node space of its own: the unknowns are the θ
# columns the model declares. For each stage-B component,
# `_block_index(plan, _feed_node(tying, feed), fseg, tseg_id[ti], ant)` is the θ
# entry a (station, feed, frequency segment, time) observation maps to. The plan's segmentation
# encodes the time basis — `PerScan` gives a distinct column per scan,
# `GlobalTime` one column shared across the track — and its tying the feed fold.
# So the same engine solves a per-scan model, whose columns are disjoint per
# scan and therefore block-diagonal, and a model with a track-global inter-feed
# offset, whose shared column couples scans. The model is the extension point;
# this solver only reads the θ columns each component declares.
#
# Every correlation product's detection becomes a row of each observable the
# model has, whatever feeds it relates: the tying alone decides what a row
# touches. Under `default_fringe_model` the rows relating different feeds are
# what constrain `rel_delay`'s common mode.
#
# `scans` is a vector of `AntennaPair × FeedPair` Detection `DimStack`s, the shape
# `search_scan` returns, read by label: each antenna pair names its stations,
# which `antennas` numbers, and a representative global time index `:ti` in
# metadata selects the `tseg_id`. θ entries are accumulated into
# with `+=`, so `rounds > 1` — search on the residual — adds each round's
# increment to the last.

"""
    detection_stack(D::AbstractMatrix{<:Detection}, antenna_pairs, feeds;
                    ti, freq_mean, freq_rms, time_rms) -> DimStack

Package a plain `[antenna pair, feed pair]` detection matrix as the
`AntennaPair × FeedPair` DimStack shape `search_scan` returns, labeled by the
antenna-name pairs `antenna_pairs` and the feed-index pairs `feeds` (see
[`feed_pairs`](@ref)), carrying `ti` (the representative global time index),
the scan's mean frequency `freq_mean` (Hz) and its RMS frequency and time
spreads in metadata — so a scan built directly (the refine stage, or a
direct `solve_antenna_systems!` call) has the same shape as
one that came from the search, and every consumer reads pairs/feeds/ti off the
stack uniformly.
"""
function detection_stack(
        D::AbstractMatrix{<:Detection}, antenna_pairs, feeds;
        ti::Integer,
        freq_mean::Union{Nothing, Real} = nothing,
        freq_rms::Union{Nothing, Real} = nothing,
        time_rms::Union{Nothing, Real} = nothing,
    )
    gdims = (_antenna_pair_dim(collect(antenna_pairs)), FeedPair(collect(feeds)))
    layers = (;
        delay = DimArray(getfield.(D, :delay), gdims),
        rate = DimArray(getfield.(D, :rate), gdims),
        phase = DimArray(getfield.(D, :phase), gdims),
        amp = DimArray(getfield.(D, :amp), gdims),
        snr = DimArray(getfield.(D, :snr), gdims),
        pfa = DimArray(getfield.(D, :pfa), gdims),
        valid = DimArray(getfield.(D, :valid), gdims),
    )
    return DimensionalData.DimStack(
        layers; metadata = _scan_meta(ti, freq_mean, freq_rms, time_rms),
    )
end

# A detection stack's scan-level provenance: the representative global time
# index, the mean frequency and RMS frequency/time spreads the weights need,
# the searched windows, and, for phase rows, the frequency `f0` and epoch the
# phases are referenced to and the searched `channels`, as positions in the
# solve geometry. `windows` is `nothing`, or the per-window readout's windows,
# each with `channels` in the solve geometry, `f0` and `freq_rms`.
# `search_cells` is the trial count of one cell's search.
_scan_meta(ti, freq_mean, freq_rms, time_rms, delay_window = nothing, rate_window = nothing; channels = nothing, f0 = nothing, epoch = nothing, windows = nothing, search_cells = nothing) =
    (; ti = Int(ti), freq_mean, freq_rms, time_rms, delay_window, rate_window, channels, f0, epoch, windows, search_cells)

# Attach a representative global time index to an existing detection stack (the
# search's own `search_scan` return, which carries no `:ti` — the caller knows
# which window it searched).
_with_ti(
    stack::AbstractDimStack, ti::Integer; freq_mean::Union{Nothing, Real} = nothing,
    freq_rms::Union{Nothing, Real} = nothing, time_rms::Union{Nothing, Real} = nothing,
    delay_window = nothing, rate_window = nothing, channels = nothing, f0 = nothing, epoch = nothing, windows = nothing,
    search_cells = nothing,
) = DimensionalData.rebuild(stack; metadata = _scan_meta(ti, freq_mean, freq_rms, time_rms, delay_window, rate_window; channels, f0, epoch, windows, search_cells))

_scan_pairs(sc::AbstractDimStack) = collect(DimensionalData.lookup(sc, AntennaPair))
_scan_feeds(sc::AbstractDimStack) = collect(DimensionalData.lookup(sc, FeedPair))

_antenna_index(index, name) = get(index, name) do
    throw(ArgumentError("detection antenna `$name` is not among the antennas " * join(keys(index), ", ")))
end
_scan_ti(sc::AbstractDimStack) = DimensionalData.metadata(sc).ti

"""
    solve_antenna_systems!(θ, scans, components, antennas; gauge, opts, times, scan_of_time)
        -> (ncomp, covered, unlinked, fits, unsettled)

Solve the per-(station, feed) values of `components`, a vector of
`(plan::ComponentPlan, kind)` with `kind ∈ (:delay, :rate, :phase)`, from the
detection stacks `scans`, and add them to `θ`. Every detection's delay, rate
and phase enter one weighted least-squares system, each component in every row
it moves; the directions the rows leave free are set by `gauge`. See
"Fringe closure" in `docs/src/fringe_fitting.md`.

Returns the number of free directions the accepted delay detections leave
(`ncomp`), the station feeds the accepted detections constrain (`covered`),
the `(row type, stack)` pairs whose feeds no accepted detection links
(`unlinked`), the EM's fits per row type (`fits`), and the stacks whose phase
rows still moved by a turn after the last solve (`unsettled`).
"""
function solve_antenna_systems!(
        θ::AbstractVector, scans, components, antennas;
        gauge::AbstractGauge, opts::Stationization{T} = Stationization(), times = nothing,
        scan_of_time = nothing,
    ) where {T}
    # θ columns are numbered from 1 (`_block_index`).
    Base.require_one_based_indexing(θ)
    index = Dict(n => i for (i, n) in pairs(antennas))
    ncomp = 0
    touched = Set{Tuple{Int, Int, Int}}()
    determined = Set{Tuple{Int, Int, Int}}()
    tied = Set{Tuple{Int, Int, Int}}()
    unconstrained = Set{Int}()
    unlinked = Set{Tuple{Symbol, Int}}()
    unsettled = Set{Int}()
    fits = Dict{Symbol, Any}()
    parts = _independent_parts(scans, [c[1] for c in components], opts, scan_of_time)
    for part in parts
        r = _solve_joint!(θ, scans[part], components, index, gauge, opts, times; scan_of_time)
        if !isnothing(r.fits)
            length(parts) == 1 || error("a system split into parts ran an EM; it must be solved as one part")
            merge!(fits, r.fits)
        end
        ncomp += r.ncomp
        for (all, some) in ((touched, r.covered.touched), (determined, r.covered.determined), (tied, r.covered.tied))
            union!(all, ((st, f, part[si]) for (st, f, si) in some))
        end
        union!(unconstrained, setdiff(keys(r.solved), r.constrained))
        union!(unlinked, ((t, part[si]) for (t, si) in r.unlinked))
        union!(unsettled, (part[si] for si in r.unsettled))
    end
    covered = union(touched, intersect(determined, tied))
    for col in unconstrained
        θ[col] = zero(eltype(θ))
    end
    return ncomp, Set{Tuple{eltype(antennas), Int, Int}}((antennas[a], f, si) for (a, f, si) in covered), unlinked, fits, unsettled
end

# The stacks of `scans` grouped so that no group shares a column of `plans`, or
# a source phase, with another: by the time segments the plans give each stack
# and its scan, or all together where a prior along `Ti` or an
# `OutlierMixture` ties segments.
function _independent_parts(scans, plans, opts::Stationization, scan_of_time)
    together = opts.loss isa OutlierMixture ||
        any(plan -> any(p -> !isnothing(_prior_along(p, :Ti)), plan.priors), plans)
    together && return [collect(eachindex(scans))]
    group = collect(eachindex(scans))
    root(k) = group[k] == k ? k : (group[k] = root(group[k]))
    first_stack = Dict{Tuple{Int, Int}, Int}()
    for (k, sc) in pairs(scans)
        ti = _scan_ti(sc)
        scan = isnothing(scan_of_time) ? ti : scan_of_time[ti]
        for key in ((0, scan), ((j, plan.tseg_id[ti]) for (j, plan) in pairs(plans))...)
            group[root(k)] = root(get!(first_stack, key, k))
        end
    end
    parts = OrderedDict{Int, Vector{Int}}()
    foreach(k -> push!(get!(parts, root(k), Int[]), k), eachindex(scans))
    return collect(values(parts))
end

const _ROW_TYPES = (:delay, :rate, :phase)

# The coefficient a component of `kind` has in a row of type `row`, at the
# detection's reference frequency `f0` and epoch: one in its own observable's
# rows, the phase its delay or rate gives in a phase row, and zero elsewhere.
function _row_coefficient(row::Symbol, kind::Symbol, plan, fs, ts, f0, epoch)
    row === kind && return 1.0
    (row === :phase && kind in (:delay, :rate)) || return 0.0
    (isnothing(f0) || isnothing(epoch)) && throw(
        ArgumentError(
            "a phase row needs the frequency `f0` and epoch `epoch` its detection's phase " *
                "is referenced to, which this detection stack's metadata does not record",
        ),
    )
    return kind === :delay ? 2π * Calibration.freq_coordinate(plan.term, f0, plan.fstate, fs) :
        2π * Calibration.time_coordinate(plan.term, epoch, plan.tstate, ts)
end

# Solve one group of stacks, accumulating into θ. Returns the free-direction
# count of the accepted delay rows (`ncomp`), the coverage sets, `solved` (each
# θ column touched → the value just added), `constrained` (the columns an
# accepted row touches or a prior ties), the unlinked `(row type, stack)`
# pairs, the EM fits, and the stacks whose phase rows did not settle.
function _solve_joint!(
        θ::AbstractVector, scans, components, index, gauge::AbstractGauge, opts::Stationization{T},
        times; scan_of_time = nothing,
    ) where {T}
    plans = [c[1] for c in components]
    kinds = [c[2] for c in components]
    kind_of = Dict(plan.path => kind for (plan, kind) in components)
    types = [t for t in _ROW_TYPES if t in kinds]

    colnode = Dict{Int, Int}()               # θ column → local node id
    node_col = Int[]                         # local node → θ column, 0 for a latent node
    node_feed = Int[]                        # exclusive feed, or 0 if a column is shared by several feeds
    node_antenna = Int[]                     # station, or 0 for a source phase
    node_scan = Int[]                        # stack, or 0 if a column spans stacks
    node_path = Tuple{Vararg{Symbol}}[]      # the owning component's path
    node_kind = Symbol[]                     # the owning component's kind, or :source
    function newnode(col, st, fd, sidx, path, kind)
        push!(node_col, col); push!(node_feed, fd); push!(node_antenna, st); push!(node_scan, sidx)
        push!(node_path, path); push!(node_kind, kind)
        return length(node_col)
    end
    function getnode(col, st, fd, sidx, path)
        n = get(colnode, col, 0)
        n == 0 && return colnode[col] = newnode(col, st, fd, sidx, path, kind_of[path])
        node_feed[n] == fd || (node_feed[n] = 0)
        node_scan[n] == sidx || (node_scan[n] = 0)
        return n
    end
    # A state of a prior's chain beyond the column's own value: no θ column.
    latentnode(st, fd, sidx, path) = newnode(0, st, fd, sidx, path, kind_of[path])
    sources = Dict{NTuple{5, Int}, Int}()
    scan_of(ti) = isnothing(scan_of_time) ? ti : scan_of_time[ti]
    sourcenode(ti, a, b, fa, fb, sidx) =
        get!(() -> newnode(0, 0, 0, sidx, (:source,), :source), sources, (scan_of(ti), a, b, fa, fb))
    # Per station node: its (component, feed node, frequency segment, time
    # segment), for the gauge rules.
    node_group = Dict{Int, Tuple{Tuple{Vararg{Symbol}}, Int, Int, Int}}()

    # Row `i` observes `Σ cA·x[A] − Σ cB·x[B] + x[extra]`, `extra` a phase row's
    # source phase or 0.
    rowA = Vector{Int}[]; rowB = Vector{Int}[]; coefA = Vector{T}[]; coefB = Vector{T}[]
    rextra = Int[]; rval = T[]; rw = T[]; rscan = Int[]; rtype = Symbol[]
    rsta_a = Int[]; rsta_b = Int[]; rfeed_a = Int[]; rfeed_b = Int[]
    # Per row: whether its detection is real (`pfa <= pfa_max`). Only these
    # connect stations into a fringe group; the rest constrain and no more.
    raccept = Bool[]
    # Per row: its detection's peak SNR and the trial count of its search, and
    # its weight unscaled by `weak_sys_scale`.
    rsnr = T[]; rcells = T[]; rw_unit = T[]
    peak = opts.loss isa OutlierMixture && opts.loss.peak_height
    # Per phase row read out per window: the delay part of the joint
    # detection's prediction, which its turns start from; NaN for other rows.
    rjoint = T[]
    for (sidx, sc) in enumerate(scans)
        meta = DimensionalData.metadata(sc)
        bl_pairs = map(((a, b),) -> (_antenna_index(index, a), _antenna_index(index, b)), _scan_pairs(sc))
        feeds = _scan_feeds(sc)
        ti = _scan_ti(sc)
        tsegs = [plan.tseg_id[ti] for plan in plans]
        epoch = get(meta, :epoch, nothing)
        obs = _stack_observations(sc, types, opts.loss)
        σt = :rate in types ? T(_require_spread(meta.time_rms, :rate, opts.loss)) : one(T)
        floor = (;
            delay = T(opts.systematic_delay), phase = T(opts.systematic_phase),
            rate = :rate in types ? T(_rate_floor(opts.systematic_delay_rate, meta.freq_mean)) : zero(T),
        )
        joint_layers = _joint_layers(sc)
        cells = peak ? T(_trial_count(meta)) : T(NaN)
        for o in obs
            # A plan's segment only where one of the observation's rows moves it.
            moved = [any(t -> _row_moves(t, kinds[j]), o.types) for j in eachindex(plans)]
            fsegs = [moved[j] ? _stack_segment(plans[j], o.channels) : 0 for j in eachindex(plans)]
            coef = [T[moved[j] ? _row_coefficient(t, kinds[j], plans[j], fsegs[j], tsegs[j], o.f0, epoch) : zero(T) for j in eachindex(plans)] for t in o.types]
            σν = T(o.freq_rms)
            for bi in eachindex(bl_pairs), p in eachindex(feeds)
                det = joint_layers[AntennaPair(bi), FeedPair(p)]
                det.valid || continue                   # no data in this cell, no measurement
                a, b = bl_pairs[bi]
                a == b && continue
                fa, fb = feeds[p]
                accept = det.pfa <= opts.pfa_max
                for (k, t) in pairs(o.types)
                    val, snr = _observed(sc, o, det, t, bi, p)
                    isnan(val) && continue              # the window holds no data
                    nsA = Int[]; nsB = Int[]; cA = T[]; cB = T[]
                    for j in eachindex(plans)
                        c = coef[k][j]
                        iszero(c) && continue
                        plan, fs, ts = plans[j], fsegs[j], tsegs[j]
                        for (st, fd, ns, cs) in ((a, fa, nsA, cA), (b, fb, nsB, cB))
                            nd = _feed_node(plan.tying, fd)
                            col = nd == 0 ? 0 : _block_index(plan, nd, fs, ts, st)
                            col == 0 && continue
                            n = getnode(col, st, fd, sidx, plan.path)
                            push!(ns, n); push!(cs, c)
                            node_group[n] = (plan.path, nd, fs, ts)
                        end
                    end
                    (isempty(nsA) || isempty(nsB)) && continue
                    joint = T(NaN)
                    if t === :phase && o.window != 0
                        joint = T(2π * det.delay * (o.f0 - meta.f0))
                        val = det.phase + joint + rem2pi(val - det.phase - joint, RoundNearest)
                    end
                    push!(rowA, nsA); push!(rowB, nsB); push!(coefA, cA); push!(coefB, cB)
                    push!(rextra, t === :phase ? sourcenode(ti, a, b, fa, fb, sidx) : 0)
                    push!(rval, val); push!(rjoint, joint)
                    σ = _sigma_stat(t, snr, σν, σt)
                    push!(rw, _row_weight(σ, floor[t], accept ? one(T) : T(opts.weak_sys_scale)))
                    push!(rw_unit, _row_weight(σ, floor[t]))
                    push!(rsnr, det.snr); push!(rcells, cells)
                    push!(raccept, accept); push!(rscan, sidx); push!(rtype, t)
                    push!(rsta_a, a); push!(rsta_b, b); push!(rfeed_a, fa); push!(rfeed_b, fb)
                end
            end
        end
    end
    none = Set{Tuple{Int, Int, Int}}()
    isempty(rowA) && return (;
        ncomp = 0, covered = (; touched = none, determined = copy(none), tied = copy(none)), solved = Dict{Int, T}(),
        constrained = Set{Int}(), unlinked = Set{Tuple{Symbol, Int}}(), fits = nothing, unsettled = Set{Int}(),
    )
    chains = _prior_chains!(getnode, latentnode, colnode, node_feed, plans, scans, times)
    priors = Any[_hyper_start(ch.spec) for ch in chains]
    nnodes = length(node_col)
    rows = (;
        A = rowA, B = rowB, cA = coefA, cB = coefB, extra = rextra, val = rval, accept = raccept, type = rtype,
        sta_a = rsta_a, feed_a = rfeed_a, sta_b = rsta_b, feed_b = rfeed_b, scan = rscan,
        prior = _prior_block(chains, priors, nnodes, T),
    )
    nodes = (; feed = node_feed, antenna = node_antenna, scan = node_scan, component = node_path, kind = node_kind)
    As = _incidence(rows, nnodes, T)
    scale = _node_scale(As, rows.prior.M)
    frees = Dict{BitVector, Any}()
    free_for(keep) = get!(() -> _free_directions(As, rows.prior.M, keep, scale), frees, keep)

    # Robust solve over the rows `keep` selects: IRLS over `opts.loss`,
    # rescaling each row's noise-model weight by the loss's derivative at that
    # row's normalized residual (see `Stationization`). No row leaves the
    # system, so which stations are solvable is fixed before the first solve.
    # An `OutlierMixture` starts from the `SoftL1` solution.
    loss = opts.loss isa OutlierMixture ? SoftL1() : opts.loss
    w = copy(rw)
    function robust!(keep)
        w0 = ifelse.(keep, rw, zero(T))
        w .= w0
        basic = free_for(keep).basic
        x = first(_pinned_solve(As, w, rows, basic))
        resid = rows.val .- As * x
        loss isa LeastSquares && return x, resid
        for _ in 1:max(opts.irls_iters, 0)
            _irls_weights!(w, w0, loss, opts.loss_scale, resid) || break
            x = first(_pinned_solve(As, w, rows, basic))
            resid = rows.val .- As * x
        end
        return x, resid
    end

    phase_rows = findall(==(:phase), rtype)
    every = trues(length(rval))
    if !isempty(phase_rows)
        others = rtype .!== :phase
        start = any(others) ? first(robust!(BitVector(others))) : zeros(T, nnodes)
        isphase(n) = node_kind[n] === :phase
        ref = [isnan(rjoint[i]) ? _side_value(rows, i, start, !isphase) : rjoint[i] for i in phase_rows]
        v = rval[phase_rows] .- ref
        _unwrap_phase_rows!(
            v, [filter(isphase, rowA[i]) for i in phase_rows], [filter(isphase, rowB[i]) for i in phase_rows],
            rextra[phase_rows], rw[phase_rows], raccept[phase_rows], rscan[phase_rows], nnodes,
        )
        rval[phase_rows] .= v .+ ref
    end
    local x, resid
    unsettled = Set{Int}()
    for pass in 1:_MAX_UNWRAP_SOLVES
        x, resid = robust!(every)
        moved = [i for i in phase_rows if abs(resid[i]) > π]
        isempty(moved) && break
        if pass == _MAX_UNWRAP_SOLVES
            union!(unsettled, rscan[moved])
            break
        end
        for i in moved
            rval[i] -= 2π * round(resid[i] / 2π)
        end
    end

    fits = nothing
    informative = raccept
    explained = every
    if opts.loss isa OutlierMixture || any(ch -> _hyper_count(ch.spec) > 0, chains)
        width = [_search_width(scans[rscan[i]], rtype[i]) for i in eachindex(rscan, rtype)]
        em = _closure_em!(rows, As, rw, w, free_for, chains, priors, width, opts; peaks = (; snr = rsnr, cells = rcells, weight = rw_unit))
        x, resid, explained = em.x, em.resid, em.explained
        # A detection the mixture leaves unexplained still measures its
        # stations, but sets no value.
        informative = em.rows.accept
        rows = merge(em.rows, (; accept = raccept))
        fits = _type_fits(em, types, chains, kind_of)
    end
    seen = falses(nnodes)
    weight = zeros(T, nnodes)
    for i in eachindex(informative)
        informative[i] || continue
        for n in Iterators.flatten((rowA[i], rowB[i]))
            seen[n] = true
            weight[n] += rw[i]
        end
    end
    base = [node_col[n] == 0 ? zero(T) : T(θ[node_col[n]]) for n in eachindex(node_col)]
    sides = _phase_sides(rows, phase_rows, node_kind)
    measured = BitVector(informative)
    rules = _gauge_rules(gauge, plans, rows, measured, nodes, node_group, seen, weight, sides, base)
    names = Dict(i => n for (n, i) in index)
    describe(n) = _describe_node(n, nodes, names, scans, scan_of_time)
    x = _apply_gauge_rules(x, base, free_for(_held_rows(rows, measured)).N, scale, rules, describe)

    solved = Dict{Int, T}()
    for n in eachindex(node_col)
        node_col[n] == 0 && continue
        θ[node_col[n]] += x[n]
        solved[node_col[n]] = x[n]
    end
    accepted = Set{Int}(
        node_col[n] for i in eachindex(rowA, rowB, informative) if informative[i]
            for n in Iterators.flatten((rowA[i], rowB[i]))
    )
    chained = Set{Int}(node_col[first(ch.states[k])] for ch in chains for k in eachindex(ch.states))
    covered = nothing
    for t in types
        sel = rows.type .=== t
        any(sel) || continue
        c = _covered_antenna_feeds(_select_rows(rows, sel), node_col, accepted, chained)
        covered = isnothing(covered) ? c :
            (; touched = intersect(covered.touched, c.touched), determined = intersect(covered.determined, c.determined), tied = union(covered.tied, c.tied))
    end
    keep = BitVector(informative)
    return (;
        ncomp = _free_count(As, rows, keep .& (rows.type .=== :delay), scale), covered, solved,
        constrained = union(accepted, chained), unlinked = _unlinked_scans(As, rows, keep, scale), fits, unsettled,
    )
end

const _MAX_UNWRAP_SOLVES = 10

# Whether a component of `kind` can enter a row of type `row`.
_row_moves(row::Symbol, kind::Symbol) = row === kind || (row === :phase && kind in (:delay, :rate))

# A stack's joint-detection layers, with or without per-window layers beside them.
_joint_layers(sc) = sc[(:delay, :rate, :phase, :amp, :snr, :pfa, :valid)]

# What a detection stack measures, as row sets that share channels, a
# reference frequency `f0` and a frequency spread: the joint detection's rows,
# or with a per-window readout the joint rate and, per window (`window`), its
# delay and phase; `window` is 0 for the joint rows.
function _stack_observations(sc, types, loss)
    meta = DimensionalData.metadata(sc)
    spread(rms, ts) = :delay in ts ? _require_spread(rms, :delay, loss) : 1.0
    windows = get(meta, :windows, nothing)
    if isnothing(windows)
        return [(; types, channels = get(meta, :channels, nothing), f0 = get(meta, :f0, nothing), freq_rms = spread(meta.freq_rms, types), window = 0)]
    end
    joint = filter(==(:rate), types)
    each = filter(in((:delay, :phase)), types)
    obs = [(; types = joint, channels = get(meta, :channels, nothing), f0 = get(meta, :f0, nothing), freq_rms = 1.0, window = 0)]
    for (w, win) in pairs(windows)
        push!(obs, (; types = each, win.channels, win.f0, freq_rms = spread(win.freq_rms, each), window = w))
    end
    return obs
end

# The value and SNR of observation `o`'s row of type `t` in cell `(bi, p)`.
function _observed(sc, o, det, t, bi, p)
    o.window == 0 && return getfield(det, t), det.snr
    cell = (AntennaPair(bi), FeedPair(p), SpectralWindow(o.window))
    layer = t === :delay ? sc.window_delay : sc.window_phase
    return layer[cell...], sc.window_snr[cell...]
end

# The value side A minus side B of row `i` gives over the nodes `use` selects.
function _side_value(rows, i, x, use)
    v = zero(eltype(x))
    for (n, c) in zip(rows.A[i], rows.cA[i])
        use(n) && (v += c * x[n])
    end
    for (n, c) in zip(rows.B[i], rows.cB[i])
        use(n) && (v -= c * x[n])
    end
    return v
end

# The EM's fits split by row type: each type's chains and their priors, its
# row classes' mixture parameters, and its unexplained rows.
function _type_fits(em, types, chains, kind_of)
    out = Dict{Symbol, Any}()
    for (k, t) in pairs(_ROW_TYPES)
        t in types || continue
        idx = [i for (i, ch) in pairs(chains) if kind_of[ch.plan.path] === t]
        out[t] = (;
            priors = em.priors[idx], chains = [(; ch.plan.path, ch.antenna, ch.node) for ch in chains[idx]],
            mixture = isnothing(em.mixture) ? nothing : map(v -> v[(2k - 1):(2k)], em.mixture),
            outliers = [r for r in em.outliers if r.type === t], em.converged, em.iterations,
        )
    end
    return out
end

# The chains a prior along time runs over in the station system, one per (station,
# feed node) of each component whose prior runs along `Ti`: over the
# component's time segments in time order, each segment's state is its column's
# node followed by the prior's further states, `latentnode`s. A chain is built
# where the station's feed node has a column some detection touches; the
# columns of segments no detection touches join it and take the prior's
# interpolation. Each chain holds its resolved prior `spec`, the coordinates
# `u` and unit `h` its model runs on, and its states.
function _prior_chains!(getnode, latentnode, colnode, node_feed, plans, scans, times)
    chains = NamedTuple[]
    for plan in plans
        any(p -> !isnothing(_prior_along(p, :Ti)), plan.priors) || continue
        epochs = [_segment_time(plan, times, k) for k in 1:plan.shape.Ti]
        order = sortperm(epochs)
        scan_of = Dict(plan.tseg_id[_scan_ti(sc)] => sidx for (sidx, sc) in pairs(scans))
        for a in eachindex(plan.priors), n in 1:plan.shape.node, fs in 1:plan.shape.Frequency
            spec = _prior_along(plan.priors[a], :Ti)
            isnothing(spec) && continue
            cols = [_block_index(plan, n, fs, k, a) for k in order]
            present = findfirst(c -> haskey(colnode, c), cols)
            isnothing(present) && continue
            fd = node_feed[colnode[cols[present]]]
            u, h = _piece_coordinates(spec, epochs[order])
            states = map(eachindex(cols, order)) do k
                sidx = get(scan_of, order[k], 0)
                [getnode(cols[k], a, fd, sidx, plan.path); [latentnode(a, fd, sidx, plan.path) for _ in 2:_statedim(spec)]]
            end
            push!(chains, (; plan, antenna = a, node = n, spec, u, h, states, dim = Val(_statedim(spec))))
        end
    end
    return chains
end

# The prior rows of `chains` under the resolved `priors`, one per chain, as a
# sparse matrix over `nnodes` nodes with right-hand sides: each prior's whitened
# transitions `L⁻¹(s′ − A s)` and, for a proper start, its whitened first
# state, so that with unit weights their squared sum is the prior's energy.
function _prior_block(chains, priors, nnodes::Integer, ::Type{T}) where {T}
    rows = Vector{Tuple{Int, T}}[]
    rhs = T[]
    for (ch, prior) in zip(chains, priors)
        _with_piece_models(prior, ch.dim, T) do model_of
            model = model_of(ch.h)
            start = initial(model, T)
            if !isnothing(start)
                μ0, P0 = start
                W = inv(cholesky(Symmetric(Matrix(P0))).L)
                _push_prior_rows!(rows, rhs, W, ch.states[1], W * μ0)
            end
            for k in 2:length(ch.states)
                A, Q = transition(model, ch.u[k] - ch.u[k - 1], T)
                W = inv(cholesky(Symmetric(Matrix(Q))).L)
                _push_prior_rows!(rows, rhs, hcat(W, -W * A), [ch.states[k]; ch.states[k - 1]], zeros(T, size(W, 1)))
            end
        end
    end
    I = [r for (r, entries) in pairs(rows) for _ in entries]
    J = [n for entries in rows for (n, _) in entries]
    V = T[v for entries in rows for (_, v) in entries]
    return (; M = sparse(I, J, V, length(rows), nnodes), rhs)
end

# The rows `W * s = b` over the nodes `s`.
function _push_prior_rows!(rows, rhs, W, nodes, b)
    for i in axes(W, 1)
        push!(rows, [(nodes[j], W[i, j]) for j in axes(W, 2)])
        push!(rhs, b[i])
    end
    return rows
end

# The resolved prior `spec` with every hyperparameter it gives as a density at
# that density's median.
_hyper_start(spec) = _hyper_count(spec) == 0 ? spec :
    _with_log_hypers(spec, [log(median(h)) for h in _hyper_order(spec) if !is_fixed_hyper(h)])
_hyper_order(p::RandomWalkPrior) = (p.σ,)
_hyper_order(p::OUPrior) = (p.scale, p.σ)
_hyper_order(p::CARMAPrior) = _hyper_specs(p)

# The width of the window a scan's search covered in `kind`'s observable.
_search_width(sc, kind) = kind === :phase ? 2π :
    (w = getproperty(DimensionalData.metadata(sc), kind === :delay ? :delay_window : :rate_window); w[2] - w[1])

# Each row's class: by its type, in the order of `_ROW_TYPES`, then whether it
# relates the same feed index on its two stations (odd) or different ones.
_row_classes(rows) = [
    2 * (findfirst(==(t), _ROW_TYPES) - 1) + (fa == fb ? 1 : 2)
        for (t, fa, fb) in zip(rows.type, rows.feed_a, rows.feed_b)
]

"""
    _closure_em!(rows, As, rw, w, free_for, chains, priors, width, opts; peaks)

EM over the station values `x` and the parameters of its noise and prior
models, from the weights `w` of the starting solve. Under
[`OutlierMixture`](@ref), a row's inlier variance is `f = σ² + s_c²`: its
noise variance `σ² = 1/rw` and its class's floor `s_c²`. Each cycle's E-step
gives each row's probability `γ` of being unexplained, from its residual `e`
against `x`: `π_c/W` (`W` its search's `width`) against `(1 − π_c)·N(e; 0, f)`;
then the station values `x̂` and their covariance `Σ`, with each row weighted
by `(1 − γ)/σ²`, so the floor sets which rows are explained and not how much
an explained row counts. The M-step sets `π_c` to the mean `γ` of its class and `s_c²` to
the mean over the class, weighted by `1 − γ`, of the floor's posterior second
moment, `s²(f − s²)/f + (s²/f)²(e² + v)` with `e` against `x̂` and `v` the
variance of the row's fitted value (Henderson's variance-component step); and
each chain whose prior gives hyperparameters as densities to the maximum of its
expected log prior plus hyperprior (`_m_step`). A row more likely unexplained
than not no longer joins stations into a fringe group, as a detection above
`pfa_max` does not; other losses keep reweighting as their IRLS does.

With `peak_height`, `peaks` holds each row's peak `snr`, trial count `cells`
and unscaled noise `weight`, `σ² = 1/weight`. The E-step splits `γ` into a
noise responsibility, `∝ π_n p₀(s)/W`, and a fault responsibility,
`∝ (1 − π_n) p₁(s) π_b/W`, against the explained one,
`∝ (1 − π_n) p₁(s) (1 − π_b) N(e; 0, f)`; the M-step sets `π_n` to the class's
mean noise responsibility and `π_b` to its fault responsibility's share of
the signal ones, and `π_c` reports `π_n + (1 − π_n) π_b`.
"""
function _closure_em!(rows, As, rw, w, free_for, chains, priors, width, opts::Stationization{T}; peaks = nothing) where {T}
    mixture = opts.loss isa OutlierMixture
    peak = mixture && opts.loss.peak_height
    loss = mixture ? SoftL1() : opts.loss
    nnodes = size(As, 2)
    class = _row_classes(rows)
    nclass = 2 * length(_ROW_TYPES)
    σ2 = inv.(peak ? peaks.weight : rw)
    present = [any(==(c), class) for c in 1:nclass]
    s2 = [present[c] ? median(σ2[class .== c]) : zero(T) for c in 1:nclass]
    frac = [present[c] ? T(0.05) : zero(T) for c in 1:nclass]
    noise_frac = copy(frac)
    fault_frac = copy(frac)
    density = peak ? _peak_log_densities(peaks.snr, peaks.cells, opts.loss.snr_max) : nothing
    estimated = [i for i in eachindex(chains) if _hyper_count(chains[i].spec) > 0]
    # The free directions are those of the rows the station values explain:
    # the others carry no information, so a station's value only they
    # measure is left free like any other.
    solve(rs, explained, wts) = _pinned_solve(As, wts, rs, free_for(explained).basic)

    x0, _, _ = solve(rows, trues(length(rw)), w)

    # One EM cycle from station values `x`, updating the parameters in place:
    # the next station values, the largest parameter change, and the E-step and
    # solve it made.
    function cycle(x)
        local prior, resid, γ, change
        prior = _prior_block(chains, priors, nnodes, T)
        resid = rows.val .- As * x
        γ = zeros(T, length(rw))
        kept = ones(T, length(rw))
        noise = zeros(T, length(rw))
        fault = zeros(T, length(rw))
        f = σ2 .+ s2[class]
        wts = copy(w)
        if peak
            for r in eachindex(resid, γ, kept, noise, fault)
                c = class[r]
                logW = log(T(width[r]))
                signal = log1p(-noise_frac[c]) + density.signal[r]
                ls = (
                    signal + log1p(-fault_frac[c]) - (resid[r]^2 / f[r] + log(2T(π) * f[r])) / 2,
                    signal + log(fault_frac[c]) - logW,
                    log(noise_frac[c]) + density.noise[r] - logW,
                )
                m = maximum(ls)
                p = map(l -> exp(l - m), ls)
                total = sum(p)
                kept[r], fault[r], noise[r] = p ./ total
                γ[r] = (p[2] + p[3]) / total
            end
            wts .= kept ./ σ2
        elseif mixture
            for r in eachindex(resid, γ, kept)
                c = class[r]
                inlier = log1p(-frac[c]) - (resid[r]^2 / f[r] + log(2T(π) * f[r])) / 2
                outlier = log(frac[c]) - log(T(width[r]))
                γ[r] = inv(1 + exp(inlier - outlier))
                kept[r] = inv(1 + exp(outlier - inlier))
            end
            wts .= kept ./ σ2
        elseif !(loss isa LeastSquares)
            _irls_weights!(wts, rw, loss, opts.loss_scale, resid)
        end
        explained = BitVector(γ .<= 1 / 2)
        rs = merge(rows, (; prior, accept = rows.accept .& explained))
        x1, F, Z = solve(rs, explained, wts)
        resid1 = rows.val .- As * x1
        cov = _covariance(F, Z)
        v = mixture ? _fit_variances(cov, As) : nothing
        Σ = isempty(estimated) ? nothing : _node_covariance(cov, chains[estimated], nnodes)
        change = zero(T)
        if mixture
            # A floor's posterior second moment, averaged over its class's rows
            # weighted by their probability of being explained. Rows all
            # unexplained say nothing about the floor, which keeps its value.
            function second_moment(s2j, members)
                total = sum(kept[r] for r in members)
                iszero(total) && return s2j
                return sum(kept[r] * (s2j * (f[r] - s2j) / f[r] + (s2j / f[r])^2 * (resid1[r]^2 + v[r])) for r in members) / total
            end
            # Each change is against its rows' variance, the relative change in
            # their weights, as a variance tending to zero moves its logarithm
            # without bound.
            for c in 1:nclass
                present[c] || continue
                members = findall(==(c), class)
                s21 = second_moment(s2[c], members)
                change = max(change, abs(s21 - s2[c]) / median(f[members]))
                s2[c] = s21
                if peak
                    # A class with no signal rows leaves its fault fraction as it is.
                    n1 = sum(noise[members]) / length(members)
                    signal = sum(fault[members]) + sum(kept[members])
                    b1 = iszero(signal) ? fault_frac[c] : sum(fault[members]) / signal
                    change = max(change, abs(n1 - noise_frac[c]), abs(b1 - fault_frac[c]))
                    noise_frac[c], fault_frac[c] = n1, b1
                    frac[c] = n1 + (1 - n1) * b1
                else
                    π1 = sum(γ[members]) / length(members)
                    change = max(change, abs(π1 - frac[c]))
                    frac[c] = π1
                end
            end
        end
        for i in estimated
            ch = chains[i]
            priors[i], δ = _m_step(ch.spec, priors[i], [ch], [_state_moments(ch, x1, Σ)])
            change = max(change, δ)
        end
        return x1, change, (; γ, kept, noise, fault, explained, wts, rows = rs)
    end

    x, change, last = cycle(x0)
    iterations = 1
    while !(change < opts.em_tolerance) && iterations < opts.max_em_iterations
        x, change, last = cycle(x)
        iterations += 1
    end
    converged = change < opts.em_tolerance
    prior = _prior_block(chains, priors, nnodes, T)
    final = merge(last.rows, (; prior))
    x = first(_pinned_solve(As, last.wts, final, free_for(last.explained).basic))
    resid = final.val .- As * x
    record(r, probability) = (;
        type = final.type[r], sta_a = final.sta_a[r], feed_a = final.feed_a[r], sta_b = final.sta_b[r],
        feed_b = final.feed_b[r], scan = final.scan[r], residual = resid[r], probability, accepted = rows.accept[r],
    )
    outliers = if peak
        [
            (; record(r, last.fault[r])..., noise = last.noise[r], explained = last.kept[r], snr = peaks.snr[r])
                for r in eachindex(last.fault) if last.fault[r] > 1 / 2
        ]
    else
        [record(r, last.γ[r]) for r in eachindex(last.γ) if last.γ[r] > 1 / 2]
    end
    return (;
        x, resid, rows = final, last.explained, priors, converged, iterations, outliers,
        mixture = !mixture ? nothing : peak ?
            (; floor = sqrt.(s2), outlier_fraction = frac, noise_fraction = noise_frac, fault_fraction = fault_frac) :
            (; floor = sqrt.(s2), outlier_fraction = frac),
    )
end

# ── Peak-height densities ────────────────────────────────────────────────────

# The trial count of the search behind each of a stack's detections.
function _trial_count(meta)
    n = get(meta, :search_cells, nothing)
    isnothing(n) && throw(
        ArgumentError(
            "`OutlierMixture(; peak_height = true)` needs the trial count of each detection's own " *
                "search, but a detection stack's metadata records no `search_cells`; close the " *
                "stacks `fit(::FringeSearch, ps)` returns",
        ),
    )
    return n
end

# Each row's log p₀ and log p₁ at its peak SNR, with p₁'s prior on ρ running
# to `snr_max`, or to the largest SNR when that is `nothing`.
function _peak_log_densities(snr, cells, snr_max)
    largest = maximum(snr)
    ρmax = something(snr_max, largest)
    ρmax >= largest || throw(
        ArgumentError(
            "`OutlierMixture(; snr_max = $snr_max)` is below the largest detection SNR in the system, $largest",
        ),
    )
    signal = Dict{eltype(snr), Float64}()
    return (;
        noise = map(_log_noise_peak_density, snr, cells),
        signal = [get!(() -> _log_signal_peak_density(s, ρmax), signal, s) for s in snr],
    )
end

function _check_peak_snr(s)
    (isfinite(s) && s > 0) || throw(ArgumentError("a detection's peak SNR must be positive and finite, got $s"))
    return nothing
end

# log p₀(s): the density of the largest of `ncells` independent noise cells'
# SNRs, each Rayleigh, whose upper tail is `fringe_pfa(s, ncells)`.
function _log_noise_peak_density(s, ncells)
    _check_peak_snr(s)
    (isfinite(ncells) && ncells >= 1) ||
        throw(ArgumentError("a noise peak's density needs a trial count of at least 1, got $ncells"))
    x = float(s)^2 / 2
    return log(ncells) + log(s) - x + (ncells - 1) * log(-expm1(-x))
end

# Gauss–Legendre nodes and weights on [−1, 1] (Golub–Welsch).
function _gauss_legendre(n)
    F = eigen(SymTridiagonal(zeros(n), [k / sqrt(4k^2 - 1) for k in 1:(n - 1)]))
    return F.values, 2 .* F.vectors[1, :] .^ 2
end

const _GAUSS_LEGENDRE = _gauss_legendre(8)

# log p₁(s): the density of a peak's SNR `s` given signal of SNR ρ,
# Rice(s; ρ, 1), averaged over ρ log-uniform on [1, ρmax]. The Rice density
# is negligible for |ρ − s| > 12, so the integral runs over the rest of
# [1, ρmax], in pieces at most 1 wide.
function _log_signal_peak_density(s, ρmax)
    _check_peak_snr(s)
    (isfinite(ρmax) && ρmax > 1) ||
        throw(ArgumentError("a signal peak's SNR prior needs an upper bound above 1, got $ρmax"))
    lo, hi = max(1.0, s - 12), min(float(ρmax), s + 12)
    lo < hi || return -Inf
    nodes, weights = _GAUSS_LEGENDRE
    npiece = ceil(Int, hi - lo)
    h = (hi - lo) / npiece
    m, acc = -Inf, 0.0
    for k in 0:(npiece - 1), j in eachindex(nodes, weights)
        ρ = lo + h * (k + (nodes[j] + 1) / 2)
        t = log(weights[j] * h / 2) + logpdf(Rician(ρ, 1.0), s) - log(ρ)
        if t > m
            acc, m = acc * exp(m - t) + 1, t
        else
            acc += exp(t - m)
        end
    end
    return m + log(acc) - log(log(ρmax))
end

# The detection rows `keep` selects, with every prior row.
_select_rows(rows, keep) = merge(
    map(v -> v[keep], Base.structdiff(rows, NamedTuple{(:prior,)})),
    (; rows.prior),
)

# A chain's state moments under the posterior mean `x` and covariance `Σ`: its
# first state's mean and second moment, and the second moment of each
# consecutive pair `(s_k, s_{k−1})`, as `_m_step` reads them.
function _state_moments(ch, x, Σ)
    D = length(first(ch.states))
    second(idx) = x[idx] * x[idx]' + Σ[idx, idx]
    s1 = ch.states[1]
    return (;
        start = (SVector{D}(x[s1]), SMatrix{D, D}(second(s1))),
        pairs = [SMatrix{2D, 2D}(second([ch.states[k]; ch.states[k - 1]])) for k in 2:length(ch.states)],
    )
end

# The mean of the `times` in a component's time segment `k`.
function _segment_time(plan, times, k)
    ts = [times[i] for i in eachindex(plan.tseg_id, times) if plan.tseg_id[i] == k]
    return sum(ts) / length(ts)
end


# The (station, feed, scan) triples this system calibrates, as three sets:
# `touched`, those carrying at least one accepted detection on that feed;
# `determined`, those whose value sums only columns an accepted detection
# touches or a prior along time ties to its neighbors (`chained`); and `tied`,
# those whose value sums a chained column.
#
# Acceptance must be read from `raccept`, not from the rows: every measured cell
# contributes a row, so reading coverage off the rows alone would call a station
# calibrated on the strength of a noise peak, which sits at an arbitrary delay
# and fixes nothing. Only a detection at or below `pfa_max` joins stations into
# a fringe group.
#
# Coverage does not depend on the reference antenna, and so is invariant to the
# gauge pin: a correction enters the data only as the difference `g_a − g_b`
# along a baseline, and a baseline exists only within a connected component, so
# a component's gauge cancels wherever it is applied. Requiring reference
# connectivity instead would discard every station of a scan the reference sits
# out, including scans whose own closure is well determined.
#
# `pfa_max` decides which rows are real detections and therefore what the graph
# looks like; the robust loss then arbitrates inconsistency among those rows
# without removing any. A station with no accepted detection is uncalibrated
# however the surviving rows are weighted.
function _covered_antenna_feeds(rows, node_col, accepted, chained)
    touched = Set{Tuple{Int, Int, Int}}()
    determined = Set{Tuple{Int, Int, Int}}()
    tied = Set{Tuple{Int, Int, Int}}()
    for i in eachindex(rows.A, rows.B, rows.accept)
        sides = ((rows.sta_a[i], rows.feed_a[i], rows.A[i]), (rows.sta_b[i], rows.feed_b[i], rows.B[i]))
        for (st, f, nodes) in sides
            key = (st, f, rows.scan[i])
            cols = [node_col[n] for n in nodes]
            rows.accept[i] && push!(touched, key)
            all(c -> c in accepted || c in chained, cols) && push!(determined, key)
            any(in(chained), cols) && push!(tied, key)
        end
    end
    return (; touched, determined, tied)
end

# The weighted least-squares solution with every unknown outside `basic` held
# at zero, its Cholesky factor and the basis `Z` of the unknowns it solves.
function _pinned_solve(As, w, rows, basic)
    T = eltype(As)
    n = size(As, 2)
    Z = sparse(basic, eachindex(basic), one(T), n, length(basic))
    x, F = _gauge_solve(As, w, rows, (; Z, x0 = zeros(T, n)))
    return x, F, Z
end
# The station values from the normal equations of the detection rows (sparse
# incidence `As`, weights `w`) and prior rows on the gauge's feasible set
# `x0 + Z·y`, and the Cholesky factor `F` of the reduced normal matrix
# `Z'HZ`, from which `_covariance` reads the posterior covariance.
#
# `H` is one product over the stacked rows, so its pattern holds every pair of
# unknowns a row couples even where the row's weight is zero: a sparse sum
# drops the entries that come out zero, and `_covariance` reads the inverse
# only on the pattern.
function _gauge_solve(As, w, rows, basis)
    (; Z, x0) = basis
    M = rows.prior.M
    H = transpose([As; M]) * Diagonal([w; ones(eltype(w), size(M, 1))]) * [As; M]
    g = transpose(As) * (w .* rows.val) + transpose(M) * rows.prior.rhs
    K = Symmetric(transpose(Z) * H * Z)
    F = cholesky(K; check = false)
    _determines(F, diag(K)) || throw(ArgumentError("the system does not determine every unknown"))
    return x0 + Z * (F \ (transpose(Z) * (g - H * x0))), F
end

# Whether every pivot of the Cholesky factor `F` of a matrix with diagonal `k`
# stands above the rounding of its own diagonal entry: a direction the rows
# leave free shows up as a failed or rounding-sized pivot. The test is per
# unknown because row weights span many orders of magnitude, so an unknown only
# weak rows reach has a small pivot without being undetermined.
function _determines(F, k)
    issuccess(F) || return false
    d = diag(F)
    return all(d[i]^2 > length(d) * eps(eltype(d)) * k[F.p[i]] for i in eachindex(d))
end

# Overwrite the lower-triangular Cholesky factor `L` with the entries of
# `(LL')⁻¹` on its pattern, which a factor's pattern closes under (Takahashi,
# Fagan & Chen 1973): `Σᵢⱼ = −Σₖ LₖⱼΣᵢₖ/Lⱼⱼ` for `i > j` and
# `Σⱼⱼ = (1/Lⱼⱼ − Σₖ LₖⱼΣₖⱼ)/Lⱼⱼ`, over the `k > j` of column `j`. Column `j`
# reads only its own `L` entries and the `Σ` of later columns.
function _selected_inverse!(L::SparseMatrixCSC)
    rv, v = rowvals(L), nonzeros(L)
    for j in reverse(axes(L, 2))
        r = nzrange(L, j)
        d = v[first(r)]
        off = r[2:end]
        l = v[off]
        for p in off
            v[p] = -sum(l[k] * _lower_entry(L, rv[p], rv[q]) for (k, q) in pairs(off)) / d
        end
        v[first(r)] = (inv(d) - sum((l[k] * v[q] for (k, q) in pairs(off)); init = zero(d))) / d
    end
    return L
end

# Entry `(i, k)` of the symmetric matrix whose lower triangle `S` stores.
function _lower_entry(S, i, k)
    j, m = minmax(i, k)
    r = nzrange(S, j)
    p = searchsortedfirst(view(rowvals(S), r), m)
    (p <= length(r) && rowvals(S)[r[p]] == m) ||
        error("entry ($m, $j) is outside the stored pattern of the factor")
    return nonzeros(S)[r[p]]
end

# The posterior covariance `Z (Z'HZ)⁻¹ Z'` of the station values from the
# factor `F` of `Z'HZ`, as a function of two unknowns. It reads `(Z'HZ)⁻¹` on
# the factor's pattern, which holds every pair of unknowns sharing a row or a
# prior row.
function _covariance(F, Z)
    Σ = _selected_inverse!(sparse(F.L))
    ip = invperm(F.p)
    Zt = sparse(transpose(Z))
    return function (i, j)
        ri, rj = nzrange(Zt, i), nzrange(Zt, j)
        return sum(
            (nonzeros(Zt)[p] * nonzeros(Zt)[q] * _lower_entry(Σ, ip[rowvals(Zt)[p]], ip[rowvals(Zt)[q]]) for p in ri for q in rj);
            init = zero(eltype(Zt)),
        )
    end
end

# Each row's fitted-value variance `aᵣ'Σaᵣ`.
function _fit_variances(cov, As)
    At = sparse(transpose(As))
    return map(axes(At, 2)) do r
        rng = nzrange(At, r)
        sum(nonzeros(At)[p] * nonzeros(At)[q] * cov(rowvals(At)[p], rowvals(At)[q]) for p in rng for q in rng)
    end
end

# The posterior covariance between consecutive states of each of `chains`, in
# an `nnodes × nnodes` sparse matrix holding only those entries.
function _node_covariance(cov, chains, nnodes)
    I, J = Int[], Int[]
    for ch in chains, k in eachindex(ch.states)
        idx = k == 1 ? ch.states[1] : [ch.states[k]; ch.states[k - 1]]
        append!(I, repeat(idx, outer = length(idx)))
        append!(J, repeat(idx, inner = length(idx)))
    end
    return sparse(I, J, [cov(i, j) for (i, j) in zip(I, J)], nnodes, nnodes, (a, b) -> a)
end

# Row `i` observes `Σ cA·x[A] − Σ cB·x[B] + x[extra]`, the last term absent
# where `rows.extra[i]` is 0.
function _incidence(rows, nnodes::Integer, ::Type{T}) where {T}
    I, J, V = Int[], Int[], T[]
    for i in eachindex(rows.A, rows.B, rows.cA, rows.cB, rows.extra)
        for (n, c) in zip(rows.A[i], rows.cA[i])
            push!(I, i); push!(J, n); push!(V, c)
        end
        for (n, c) in zip(rows.B[i], rows.cB[i])
            push!(I, i); push!(J, n); push!(V, -c)
        end
        rows.extra[i] == 0 || (push!(I, i); push!(J, rows.extra[i]); push!(V, one(T)))
    end
    return dropzeros!(sparse(I, J, V, length(rows.A), nnodes))
end

_row_maxima(M) = vec(maximum(abs, M; dims = 2, init = zero(eltype(M))))

# The rows the gauge leaves unchanged: those `measured` selects and those
# touching an unknown no such row touches. A detection outside `measured`
# therefore never joins two groups, while a station only it reaches moves with
# its group.
function _held_rows(rows, measured)
    unknowns(i) = Iterators.flatten((rows.A[i], rows.B[i], rows.extra[i] == 0 ? () : (rows.extra[i],)))
    touched = Set(n for i in eachindex(rows.A, measured) if measured[i] for n in unknowns(i))
    return BitVector([measured[i] || any(n -> n ∉ touched, unknowns(i)) for i in eachindex(rows.A, measured)])
end

# Each unknown's unit for the free directions: the inverse of its largest
# coefficient in the detection rows `As`, or in the prior rows `M` for an
# unknown no detection row touches. A delay's unit is then the delay that moves
# a phase row by a radian, so the units are comparable across components.
function _node_scale(As, M)
    T = eltype(As)
    big = vec(maximum(abs, As; dims = 1, init = zero(T)))
    prior = vec(maximum(abs, M; dims = 1, init = zero(T)))
    return [b > 0 ? inv(b) : p > 0 ? inv(p) : one(T) for (b, p) in zip(big, prior)]
end

# The rows `keep` selects of `As` and the prior rows `M`, each unknown in its
# unit `scale` and each row scaled to unit size, so the structure, not the
# weights, sets what is free.
function _unit_system(As, M, keep, scale)
    X = vcat(As[keep, :], M) * Diagonal(scale)
    big = _row_maxima(X)
    nonzero = findall(>(0), big)
    return SparseMatrixCSC{Float64, Int}(Diagonal(inv.(big[nonzero])) * X[nonzero, :])
end

# The directions the rows `keep` selects and the prior rows leave free, from a
# rank-revealing sparse QR in the units `scale`: `basic`, unknowns forming a
# full-rank system, and `N`, a sparse basis of the free directions in those
# units, one per other unknown.
function _free_directions(As, M, keep, scale)
    X = _unit_system(As, M, keep, scale)
    n = size(X, 2)
    F = qr(X)
    r = rank(F)
    basic, dead = F.pcol[1:r], F.pcol[(r + 1):n]
    T = eltype(As)
    isempty(dead) && return (; basic, N = spzeros(T, n, 0))
    R = sparse(F.R)
    U = UpperTriangular(R[1:r, 1:r])
    R12 = R[1:r, (r + 1):n]
    I, J, V = Int[], Int[], T[]
    for cols in Iterators.partition(eachindex(dead), 256)
        Y = U \ Matrix(R12[:, cols])
        drop = 1.0e-12 * max(1.0, maximum(abs, Y; init = 0.0))
        for (jj, j) in enumerate(cols)
            push!(I, dead[j]); push!(J, j); push!(V, one(T))
            for i in 1:r
                abs(Y[i, jj]) > drop && (push!(I, basic[i]); push!(J, j); push!(V, -Y[i, jj]))
            end
        end
    end
    N = sparse(I, J, V, n, length(dead))
    leak = maximum(abs, X * N; init = 0.0)
    leak <= sqrt(eps(T)) * max(1.0, maximum(abs, N; init = 0.0)) || error(
        "the free directions of a station system could not be resolved: the rank-revealing QR " *
            "left directions that move the rows by $leak",
    )
    return (; basic, N)
end

# How many directions the rows `keep` selects leave free among the unknowns
# they touch.
function _free_count(As, rows, keep, scale)
    any(keep) || return 0
    X = _unit_system(As, spzeros(eltype(As), 0, size(As, 2)), keep, scale)
    used = findall(>(0), vec(maximum(abs, X; dims = 1, init = 0.0)))
    return length(used) - rank(qr(X[:, used]))
end

# Per constant-phase node, per stack: the delay and rate nodes, with their
# coefficients, on the node's side of that stack's phase rows. They add the
# station phase those components carry at the stack's reference frequency and
# epoch.
function _phase_sides(rows, phase_rows, kind)
    T = eltype(eltype(rows.cA))
    out = Dict{Int, Dict{Int, Tuple{Vector{Int}, Vector{T}}}}()
    for i in phase_rows, (ns, cs) in ((rows.A[i], rows.cA[i]), (rows.B[i], rows.cB[i]))
        other = [kind[m] !== :phase for m in ns]
        for n in ns
            kind[n] === :phase || continue
            get!(() -> Dict{Int, Tuple{Vector{Int}, Vector{T}}}(), out, n)[rows.scan[i]] = (ns[other], cs[other])
        end
    end
    return out
end

# A station's place in a gauge's order: its rank among the listed references,
# after which every unlisted station ranks equal.
function _station_rank(g, a)
    r = findfirst(==(a), collect(gauge_antenna_order(g)))
    return isnothing(r) ? (1, 0) : (0, r)
end

# The rules that fix what the detections leave free, in the order they apply.
# Each sets `Σ coef·x[nodes]`: to zero, or, where `phases` is given, so the
# circular mean of `phases(x)` is zero.
#  1. Across the stations rows connect, per component, feed node and segment:
#     `PinAntenna` zeroes the node of feed 1 at its first listed station
#     present, else at the best-observed station; `ZeroSumPhase` zeroes the sum
#     over the stations. Only stations `seen` take part, unless none is. Rows
#     `keep` selects connect stations, and other rows connect a station to
#     one not `seen`.
#  2. Per station and feed node, a delay or rate split in frequency: the sum
#     over its frequency segments; then one split in time: the sum over its
#     time segments. A shared part goes to the coarser component.
#  3. Per station, phase component and time segment: the first feed's phases
#     over the frequency segments, then each other feed's differences from the
#     first at the detections' reference frequency and epoch.
#  4. Per station and segment: each feed's offset from feed 1, or, where the
#     component has no node for feed 1, its value. Reference stations first.
function _gauge_rules(gauge, plans, rows, keep, nodes, group, seen, weight, sides, base)
    T = eltype(base)
    rules = Any[]
    tying = Dict(plan.path => plan.tying for plan in plans)
    node1(path) = _feed_node(tying[path], 1)
    across = Dict{Tuple{Tuple{Vararg{Symbol}}, Int, Int, Int}, Vector{Int}}()
    within = Dict{Tuple{Tuple{Vararg{Symbol}}, Int, Int, Int}, Vector{Int}}()
    phase = Dict{Tuple{Tuple{Vararg{Symbol}}, Int, Int}, Dict{Int, Dict{Int, Int}}}()
    for n in sort!(collect(keys(group)))
        path, nd, fs, ts = group[n]
        push!(get!(across, (path, nd, fs, ts), Int[]), n)
        push!(get!(within, (path, nodes.antenna[n], fs, ts), Int[]), n)
        if nodes.kind[n] === :phase
            byfeed = get!(() -> Dict{Int, Dict{Int, Int}}(), phase, (path, nodes.antenna[n], ts))
            get!(() -> Dict{Int, Int}(), byfeed, nd)[fs] = n
        end
    end

    # Stations connected by rows, per component and segment.
    up = Dict{NTuple{4, Any}, NTuple{4, Any}}()
    station_key(n) = (group[n][1], group[n][3], group[n][4], nodes.antenna[n])
    root(k) = (r = get(up, k, k); r == k ? k : (up[k] = root(r)))
    for i in eachindex(rows.A, rows.B, keep), n in rows.A[i], m in rows.B[i]
        (haskey(group, n) && haskey(group, m)) || continue
        (keep[i] || !seen[n] || !seen[m]) || continue
        group[n][[1, 3, 4]] == group[m][[1, 3, 4]] || continue
        a, b = root(station_key(n)), root(station_key(m))
        a == b || (up[a] = b)
    end
    islands = Dict{Tuple{Tuple{Tuple{Vararg{Symbol}}, Int, Int, Int}, NTuple{4, Any}}, Vector{Int}}()
    for (key, ns) in across, n in ns
        push!(get!(islands, (key, root(station_key(n))), Int[]), n)
    end

    for ikey in sort!(collect(keys(islands)); by = k -> (k[1], minimum(islands[k])))
        key = ikey[1]
        path, nd, _, _ = key
        g = _gauge_for(gauge, path)
        part = filter(n -> seen[n], islands[ikey])
        isempty(part) && (part = islands[ikey])
        if g isa PinAntenna
            nd == node1(path) || continue
            n = argmin(n -> (_station_rank(g, nodes.antenna[n]), -weight[n], nodes.antenna[n]), part)
            push!(rules, (; nodes = [n], coef = [one(T)], phases = nothing))
        elseif g isa ZeroSumPhase && nodes.kind[first(part)] !== :phase
            push!(rules, (; nodes = part, coef = fill(one(T) / length(part), length(part)), phases = nothing))
        else
            throw(_closure_gauge_error(path, g, nodes.kind[first(part)]))
        end
    end

    split = Dict{Tuple{Bool, Tuple{Vararg{Symbol}}, Int, Int, Int}, Vector{Int}}()
    for n in sort!(collect(keys(group)))
        nodes.kind[n] === :phase && continue
        path, nd, fs, ts = group[n]
        push!(get!(split, (false, path, nodes.antenna[n], nd, ts), Int[]), n)
        push!(get!(split, (true, path, nodes.antenna[n], nd, fs), Int[]), n)
    end
    for key in sort!(collect(keys(split)))
        ns = split[key]
        length(ns) > 1 && push!(rules, (; nodes = ns, coef = fill(one(T) / length(ns), length(ns)), phases = nothing))
    end

    value(n, x) = base[n] + x[n]
    total(n, s, x) = value(n, x) + sum((c * value(m, x) for (m, c) in zip(sides[n][s]...)); init = zero(T))
    for key in sort!(collect(keys(phase)))
        byfeed = phase[key]
        feeds = sort!(collect(keys(byfeed)))
        first_feed = byfeed[first(feeds)]
        ns = [first_feed[fs] for fs in sort!(collect(keys(first_feed)))]
        push!(rules, (; nodes = ns, coef = fill(one(T) / length(ns), length(ns)), phases = x -> T[value(n, x) for n in ns]))
        for nd in feeds[2:end]
            pairs_ = [(byfeed[nd][fs], first_feed[fs]) for fs in sort!(collect(keys(byfeed[nd]))) if haskey(first_feed, fs)]
            isempty(pairs_) && continue
            shared = [(n, m, s) for (n, m) in pairs_ for s in sort!(collect(keys(sides[n]))) if haskey(sides[m], s)]
            terms = isempty(shared) ? [(n, m, nothing) for (n, m) in pairs_] : shared
            phases = isempty(shared) ? (x -> T[value(n, x) - value(m, x) for (n, m) in pairs_]) :
                (x -> T[total(n, s, x) - total(m, s, x) for (n, m, s) in shared])
            coef = OrderedDict{Int, T}()
            add!(n, c) = (coef[n] = get(coef, n, zero(T)) + c / length(terms))
            for (n, m, s) in terms, (side, sign) in ((n, 1), (m, -1))
                add!(side, sign)
                isnothing(s) || foreach((o, c) -> add!(o, sign * c), sides[side][s]...)
            end
            push!(rules, (; nodes = collect(keys(coef)), coef = collect(values(coef)), phases))
        end
    end

    order = sort!(collect(keys(within)); by = k -> (_station_rank(_gauge_for(gauge, k[1]), k[2]), k))
    for key in order
        ns = within[key]
        n1 = node1(key[1])
        anchor = findfirst(n -> group[n][2] == n1, ns)
        for n in ns
            group[n][2] == n1 && continue
            push!(
                rules, isnothing(anchor) ? (; nodes = [n], coef = [one(T)], phases = nothing) :
                    (; nodes = [n, ns[anchor]], coef = [one(T), -one(T)], phases = nothing),
            )
        end
    end
    return rules
end

_closure_gauge_error(path, g, kind) = ArgumentError(
    "FringeClosure fixes what the detections leave free of a phase against a reference station " *
        "(`PinAntenna`), and of a delay or rate against a reference station or by a zero sum " *
        "(`ZeroSumPhase`); the $kind component $(join(path, '.')) has $(nameof(typeof(g))). " *
        "`ByComponent` sets a gauge per component.",
)

# `x` moved along the free directions `N` (in units of `scale`) so the rules
# hold of `base + x`, each where it moves a direction no earlier rule or the
# data fix. A free direction no rule fixes is an error naming the nodes it
# moves.
function _apply_gauge_rules(x, base, N, scale, rules, describe)
    size(N, 2) == 0 && return x
    x = copy(x)
    T = eltype(x)
    clusters = _column_clusters(N)
    rv = rowvals(N)
    owner = zeros(Int, size(N, 1))
    for (k, cols) in pairs(clusters), j in cols, p in nzrange(N, j)
        owner[rv[p]] = k
    end
    # Clusters one rule touches are fixed together.
    up = collect(eachindex(clusters))
    root(k) = up[k] == k ? k : (up[k] = root(up[k]))
    for r in rules
        ks = unique(owner[n] for n in r.nodes if owner[n] > 0)
        foreach(k -> up[root(k)] = root(first(ks)), ks)
    end
    rules_of = Dict{Int, Vector{Int}}()
    for (i, r) in pairs(rules)
        ks = unique(root(owner[n]) for n in r.nodes if owner[n] > 0)
        isempty(ks) || push!(get!(rules_of, only(ks), Int[]), i)
    end
    merged = OrderedDict{Int, Vector{Int}}()
    foreach(k -> push!(get!(merged, root(k), Int[]), k), eachindex(clusters))
    for (rk, ks) in merged
        cols = reduce(vcat, clusters[ks])
        support = sort!(unique(rv[p] for j in cols for p in nzrange(N, j)))
        pos = Dict(n => i for (i, n) in pairs(support))
        Q = qr(Matrix(N[support, cols])).Q * Matrix{T}(I, length(support), length(cols))
        for i in get(rules_of, rk, Int[])
            size(Q, 2) == 0 && break
            r = rules[i]
            c = zeros(T, length(support))
            for (n, a) in zip(r.nodes, r.coef)
                j = get(pos, n, 0)
                j == 0 || (c[j] += a * scale[n])
            end
            v = transpose(Q) * c
            norm(v) > sqrt(eps(T)) * norm(c) || continue
            # Moves the rule's sum by one, in the rule's units.
            step = (Q * v) ./ dot(v, v) .* scale[support]
            _satisfy_rule!(x, base, support, step, r)
            Q = Q * nullspace(transpose(v))
        end
        if size(Q, 2) > 0
            q = abs.(Q[:, 1])
            top = support[sortperm(q; rev = true)[1:min(3, length(q))]]
            error(
                "FringeClosure: a direction the detections leave free is fixed by no gauge rule; " *
                    "it moves $(join(describe.(top), "; "))",
            )
        end
    end
    return x
end

function _satisfy_rule!(x, base, support, step, r)
    T = eltype(x)
    if isnothing(r.phases)
        x[support] .-= sum(a * (base[n] + x[n]) for (n, a) in zip(r.nodes, r.coef)) .* step
        return x
    end
    # The phases move along `step` at the fixed rates `d`; Newton steps on
    # the circular mean continue while they still halve it.
    φ = r.phases(x)
    y = copy(x)
    y[support] .-= step
    d = φ .- r.phases(y)
    t = zero(T)
    gs = T[]
    for _ in 1:50
        z = cis.(φ .- t .* d)
        S = sum(z)
        g = angle(S)
        push!(gs, g)
        if length(gs) > 1 && !(abs(g) < abs(gs[end - 1]) / 2)
            abs(g) <= sqrt(eps(T)) || break
            x[support] .-= t .* step
            return x
        end
        t += g / real(sum(d .* z) / S)
    end
    return error(
        "FringeClosure: a circular-mean gauge rule did not converge; its mean phase over the last steps " *
            "was $(join(last(gs, 5), ", ")) rad",
    )
end

function _describe_node(n, nodes, names, scans, scan_of_time)
    s = nodes.scan[n]
    ti = s == 0 ? 0 : _scan_ti(scans[s])
    where = s == 0 ? "several scans" : "scan $(isnothing(scan_of_time) ? ti : scan_of_time[ti])"
    feed = nodes.feed[n] == 0 ? "shared feeds" : "feed $(nodes.feed[n])"
    return "$(join(nodes.component[n], '.')) of $(get(names, nodes.antenna[n], nodes.antenna[n])) $feed in $where"
end

# The columns of `N` grouped by the rows they share.
function _column_clusters(N)
    group = collect(axes(N, 2))
    root(j) = group[j] == j ? j : (group[j] = root(group[j]))
    first_col = zeros(Int, size(N, 1))
    rv = rowvals(N)
    for j in axes(N, 2), p in nzrange(N, j)
        i = rv[p]
        first_col[i] == 0 ? (first_col[i] = j) : (group[root(j)] = root(first_col[i]))
    end
    clusters = OrderedDict{Int, Vector{Int}}()
    foreach(j -> push!(get!(clusters, root(j), Int[]), j), axes(N, 2))
    return collect(values(clusters))
end

# The `(row type, stack)` pairs, for delay and rate rows, in which a direction
# the rows `keep` selects and the prior rows leave free changes the
# difference between two feeds of one station: the detections do not link
# that station's feeds, so only the gauge sets the offset between them.
function _unlinked_scans(As, rows, keep, scale)
    T = eltype(As)
    out = Set{Tuple{Symbol, Int}}()
    N = _free_directions(As, rows.prior.M, keep, scale).N
    size(N, 2) == 0 && return out
    N = N * Diagonal(inv.(vec(sqrt.(sum(abs2, N; dims = 1)))))
    for t in (:delay, :rate)
        sides = Dict{Tuple{Int, Int, Int}, Tuple{Vector{Int}, Vector{T}}}()
        for i in eachindex(rows.type, keep)
            (keep[i] && rows.type[i] === t) || continue
            sides[(rows.sta_a[i], rows.feed_a[i], rows.scan[i])] = (rows.A[i], rows.cA[i])
            sides[(rows.sta_b[i], rows.feed_b[i], rows.scan[i])] = (rows.B[i], rows.cB[i])
        end
        feeds = Dict{Tuple{Int, Int}, Vector{Pair{Int, Tuple{Vector{Int}, Vector{T}}}}}()
        for ((st, f, sc), side) in sides
            push!(get!(feeds, (st, sc), Pair{Int, Tuple{Vector{Int}, Vector{T}}}[]), f => side)
        end
        for ((_, sc), fs) in feeds
            sort!(fs; by = first)
            for k in 2:length(fs)
                d = zeros(T, size(As, 2))
                (ns, cs), (ms, ds) = last(fs[k]), last(fs[k - 1])
                d[ns] .+= cs .* scale[ns]
                d[ms] .-= ds .* scale[ms]
                nd = norm(d)
                iszero(nd) && continue
                maximum(abs, transpose(N) * d) > sqrt(eps(T)) * nd && push!(out, (t, sc))
            end
        end
    end
    return out
end

"""
    antenna_closure_residuals(dets; observable = :phase, feeds = (1, 1), pfa_max) -> Vector

For every closed triangle of antenna pairs in the detection stack `dets` (the
`AntennaPair × FeedPair` shape a fringe search returns), the residual
closure quantity of the chosen `observable` (`:delay`/`:rate`/`:phase`) on the
feed pair `feeds`, using the *measured* detections: the signed sum around the
triangle that station-based quantities cancel. On noiseless station-differenced
data a pair `(f, f)` closes to ≈ 0; a pair of different feeds does not, since
its legs read different feeds at the shared station. This is a property of the
data alone, so no solution is needed to evaluate it.

A triangle counts only when all three legs are accepted detections
(`pfa <= pfa_max`); a leg above that threshold carries an arbitrary value,
which would enter the sum as noise rather than as evidence of non-closure.
"""
function antenna_closure_residuals(
        dets::AbstractDimStack; observable::Symbol = :phase, feeds::Tuple{Integer, Integer} = (1, 1),
        pfa_max::Real = Stationization().pfa_max,
    )
    observable in (:delay, :rate, :phase) || throw(ArgumentError("observable must be :delay, :rate or :phase"))
    q = FeedPair(At(feeds))
    # A pair read in the other order negates only when both feeds are the same.
    leg = Dict{Tuple{String, String}, Float64}()
    for ab in _scan_pairs(dets)
        d = dets[AntennaPair(At(ab)), q]
        (d.valid && d.pfa <= pfa_max) || continue
        leg[ab] = getfield(d, observable)
        feeds[1] == feeds[2] && (leg[reverse(ab)] = -leg[ab])
    end
    ants = unique(Iterators.flatten(_scan_pairs(dets)))
    res = Float64[]
    for i in eachindex(ants), j in eachindex(ants), k in eachindex(ants)
        i < j < k || continue
        a, b, c = ants[i], ants[j], ants[k]
        (haskey(leg, (a, b)) && haskey(leg, (b, c)) && haskey(leg, (a, c))) || continue
        s = leg[(a, b)] + leg[(b, c)] - leg[(a, c)]
        observable === :phase && (s = rem2pi(s, RoundNearest))
        push!(res, s)
    end
    return res
end
