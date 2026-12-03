# ── Fringe search over one scan group ────────────────────────────────────────
#
# Given a scan group (a `ProcessingSet` of Measurement Sets sharing one time
# axis) and its `DataGeometry`, run the per-baseline kernels in `search.jl` over
# every (antenna pair, feed pair) cell.

# A scan group indexed by cell: each member's layers and, for every cross
# antenna pair `j` (antenna names) and feed pair `q` of the group, where that cell is stored in
# member `m` (`loc[m, j, q] = (bi, p)`, or `(0, 0)` when the member lacks it). A
# stored product's feed pair varies by baseline, so the cells are joined by
# label. Members are in frequency order and share one time axis; `freqs` is
# their channels concatenated in that order, the rows of a gathered plane.
struct _GroupCells{L, N, F, T, B, P, I}
    layers::L
    nchan::N
    freqs::F
    times::T
    antenna_pairs::B
    feeds::P
    loc::I
end

function _GroupCells(group::XRadio.ProcessingSet, geom::DataGeometry)
    isempty(group) && throw(ArgumentError("the scan group holds no Measurement Sets"))
    members = _members_by_frequency(group)
    times = collect(XRadio.times(first(members)))
    for ms in members
        XRadio.times(ms) == times || throw(
            DimensionMismatch("the members of a scan group must share one time axis"),
        )
    end
    member_pairs = map(_member_antenna_pairs, members)
    member_feeds = map(feed_pairs, members)
    antennas, feeds = _cross_cell_labels(member_pairs, member_feeds, geom)
    row = Dict(p => j for (j, p) in pairs(antennas))
    col = Dict(f => q for (q, f) in pairs(feeds))
    loc = fill((0, 0), length(members), length(antennas), length(feeds))
    for (m, (ps, fs)) in enumerate(zip(member_pairs, member_feeds)), bi in axes(fs, 2)
        j = get(row, ps[bi], 0)
        j == 0 && continue
        for p in axes(fs, 1)
            loc[m, j, col[fs[p, bi]]] = (bi, p)
        end
    end
    return _GroupCells(
        map(_member_layers, members), [length(XRadio.frequencies(ms)) for ms in members],
        reduce(vcat, (collect(XRadio.frequencies(ms)) for ms in members)), times,
        antennas, feeds, loc,
    )
end

# The cross antenna pairs of Measurement Sets with antenna pairs `member_pairs`
# and feed pairs `member_feeds`, in `geom`'s station order, and the sorted union
# of their feed pairs.
function _cross_cell_labels(member_pairs, member_feeds, geom::DataGeometry)
    cross = [p for ps in member_pairs for p in ps if p[1] != p[2]]
    feeds = sort!(unique!([f for fs in member_feeds for f in fs]))
    return _canonical_antenna_pairs(cross, geom), feeds
end

# The false-alarm family of a search of `gc` (see `search_scan`): the trial
# count of one search times the scan's `ncross×npol` searches.
function _family_cells(gc::_GroupCells, params::FringeSearch)
    nsearch = max(length(gc.antenna_pairs) * length(gc.feeds), 1)
    return _search_cells(gc.freqs, gc.times, params) * nsearch
end

# Cell `(j, q)`'s weighted plane (`_weigh_plane!`) in `ws`, frequency-fastest,
# one member's channels after another. A member that does not store the cell
# contributes rows of zero weight.
function _gather_cell!(ws::FringeWorkspace, gc::_GroupCells, j::Integer, q::Integer)
    X, Wm = _plane_buffers!(ws, (length(gc.freqs), length(gc.times)))
    offset = 0
    for m in eachindex(gc.layers, gc.nchan)
        rows = (offset + 1):(offset + gc.nchan[m])
        offset = last(rows)
        _weigh_cell_rows!(view(X, rows, :), view(Wm, rows, :), gc.layers[m], gc.loc[m, j, q])
    end
    return X, Wm
end

# One member's rows of a cell's weighted plane: zero where the member lacks the
# cell (`bi == 0`).
function _weigh_cell_rows!(X, Wm, layers, (bi, p))
    if bi == 0
        fill!(X, zero(eltype(X)))
        fill!(Wm, zero(eltype(Wm)))
        return nothing
    end
    _weigh_plane!(X, Wm, map(L -> _cell_plane(L, bi, p), layers)...)
    return nothing
end

"""
    search_scan(group::XRadio.ProcessingSet, geom::DataGeometry, params::FringeSearch;
                executor = SerialScheduler(), t0 = geom.t0) -> DimStack

Fringe-search every cross (antenna pair, feed pair) cell of a scan
group, one Measurement Set per spectral window sharing one time axis. Each
cell's plane is gathered across the members in frequency order, so the delay
search spans every window. Autocorrelations are skipped. `geom` supplies the
reference frequency `f0`, the default phase epoch, and the order of the
antenna pairs.

Each cell's `pfa` is computed over the scan's family of `ncross×npol`
searches, which share one budget (Bonferroni), so a recorded `pfa` is directly
comparable to `Stationization.pfa_max` and does not depend on how many other
scans a solve holds.

`t0` (seconds) is the epoch the detection phases are referenced to
(delay/rate/SNR are epoch-invariant). Quoting a phase a lever arm from the
data costs it `2π·σ_rate·Δt`, so the scan midpoint is usually wanted. The
default is `geom`'s track epoch, which is the midpoint only for a single-scan
geometry.

Returns a `DimStack` over `AntennaPair × FeedPair` whose layers are the seven
[`Detection`](@ref) fields (`:delay`/`:rate`/`:phase`/`:amp`/`:snr`/`:pfa`/`:valid`).
With `params.readout = PerSpectralWindow()` it also holds `:window_delay`,
`:window_phase`, `:window_amp` and `:window_snr` over `AntennaPair × FeedPair ×
SpectralWindow` (the lookup holds the window names): each window measured at
the cell's joint peak, its delay polished within the window from the joint
delay at the joint rate, its phase referred to the window's mean frequency and
`t0`. A window is `NaN` where the cell is not `valid` or the window holds no
usable sample.

The `AntennaPair` lookup holds each cross pair's antenna names, in `geom`'s
station order, and the `FeedPair` lookup the feed-index pairs. The layers' element type is the real
type of the visibilities. Results are bit-identical to the serial loop
regardless of the fan-out `executor`.
"""
search_scan(group::XRadio.ProcessingSet, geom::DataGeometry, params::FringeSearch; kw...) =
    search_scan(_GroupCells(group, geom), geom, params; kw...)

function search_scan(
        gc::_GroupCells, geom::DataGeometry, params::FringeSearch;
        executor = SerialScheduler(), t0::Real = geom.t0,
    )
    C = eltype(first(first(gc.layers)))
    family_cells = _family_cells(gc, params)
    ax = _search_axes(gc.freqs, gc.times, params, C)
    stack = _measure_cells(gc, geom, params, Float64(t0), executor) do X, Wm, ws, j, q
        _baseline_fringe_search(X, Wm, gc.freqs, gc.times, geom.f0, Float64(t0), ax, ws, params, family_cells)
    end
    _warn_edge_peaks(stack, params, ax)
    return stack
end

# Every cross cell of `gc` measured by `measure(X, Wm, workspace, j, q) ->
# Detection` on its weighted plane, and read out over the windows of
# `params.readout` at that detection: the stack `search_scan` documents.
function _measure_cells(measure, gc::_GroupCells, geom::DataGeometry, params::FringeSearch, t0::Float64, executor)
    C = eltype(first(first(gc.layers)))
    T = real(C)
    dims = (_antenna_pair_dim(gc.antenna_pairs), FeedPair(gc.feeds))
    delay = zeros(T, dims...)
    rate = similar(delay)
    phase = similar(delay)
    amp = similar(delay)
    snr = similar(delay)
    # `zeros(Bool, …)`, not `falses`: adjacent bits of a BitArray share a word,
    # and the fan-out writes distinct cells concurrently.
    valid = zeros(Bool, dims...)
    pfa = similar(delay)
    scube = DimensionalData.DimStack((; delay, rate, phase, amp, snr, pfa, valid))

    windows = _readout_windows(params.readout, gc, geom)
    wcube = _window_layers(windows, dims, T)

    workspace = TaskLocalValue{FringeWorkspace{C, T}}(() -> FringeWorkspace(C))
    tforeach(vec(CartesianIndices(valid)); scheduler = executor) do I
        j, q = Tuple(I)
        ws = workspace[]
        X, Wm = _gather_cell!(ws, gc, j, q)
        det = measure(X, Wm, ws, j, q)
        scube[AntennaPair(j), FeedPair(q)] = det
        _read_windows!(wcube, windows, det, X, Wm, gc, t0, params.quad_interp, j, q)
    end
    isnothing(windows) && return scube
    return DimensionalData.DimStack((; DimensionalData.layers(scube)..., wcube...))
end

# The segments `search_scan` reads each cell out over beside its joint peak:
# `nothing` for `GlobalFrequency()`, and for `PerSpectralWindow()` one entry per
# spectral window of `geom`, in its window order, holding the window's `name`,
# its `rows` in the gathered plane, its `channels` as positions in
# `geom.channel_freqs`, the mean `f0` and RMS spread `freq_rms` of its channel
# frequencies (Hz), and the `delay_bin` its delay is polished over.
_readout_windows(::GlobalFrequency, gc, geom) = nothing

function _readout_windows(::PerSpectralWindow, gc, geom::DataGeometry)
    isempty(geom.spw_names) && throw(
        ArgumentError("a per-window readout needs named spectral windows; the scan's geometry names none"),
    )
    rank, nspw = Calibration.freq_segment_ids(PerSpectralWindow(), geom)
    position = Dict(f => c for (c, f) in pairs(geom.channel_freqs))
    window_of_row = [rank[position[f]] for f in gc.freqs]
    return map(1:nspw) do w
        rows = findall(==(w), window_of_row)
        freqs = gc.freqs[rows]
        (;
            name = geom.spw_names[w], rows, channels = findall(==(w), rank),
            f0 = sum(freqs) / length(freqs), freq_rms = _rms_spread(freqs),
            delay_bin = _window_delay_bin(freqs),
        )
    end
end

# One resolution element of a window's delay response, `1/(n·Δf)`; zero for a
# single channel, whose delay is not measured.
function _window_delay_bin(freqs)
    ax = _uniform_axis(freqs)
    return ax.degenerate ? 0.0 : 1 / (ax.n * ax.step)
end

# The per-window layers over `dims × SpectralWindow`, `NaN` until measured.
_window_layers(::Nothing, dims, ::Type{T}) where {T} = nothing
function _window_layers(windows, dims, ::Type{T}) where {T}
    wdims = (dims..., SpectralWindow([w.name for w in windows]))
    layer() = fill(T(NaN), wdims...)
    return (; window_delay = layer(), window_phase = layer(), window_amp = layer(), window_snr = layer())
end

# Read cell `(j, q)`'s weighted plane `(X, Wm)` out over each window at the
# point `det` (`valid`, `delay`, `rate`): the plane collapsed in time at its
# rate, then per window the delay polished from its delay on the window's
# channels (when `polish`) and the matched filter there, referred to the
# window's `f0` and the epoch `t0`.
_read_windows!(::Nothing, windows, det, X, Wm, gc, t0, polish, j, q) = nothing

function _read_windows!(out::NamedTuple, windows, det, X, Wm, gc, t0, polish::Bool, j, q)
    det.valid || return nothing
    S = similar(X, (axes(X, 1),))
    _collapse_time!(S, X, gc.times, t0, det.rate)
    for (w, win) in pairs(windows)
        Wsum = sum(view(Wm, win.rows, :))
        Wsum > 0 || continue
        bin = polish ? win.delay_bin : 0.0
        delay, D = _polish_delay(view(S, win.rows), view(gc.freqs, win.rows), win.f0, det.delay, bin)
        cell = (AntennaPair(j), FeedPair(q), SpectralWindow(w))
        out.window_delay[cell...] = delay
        out.window_phase[cell...] = angle(D)
        out.window_amp[cell...] = abs(D) / Wsum
        out.window_snr[cell...] = abs(D) / sqrt(Wsum)
    end
    return nothing
end
