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
struct GroupCells{L, N, F, T, B, P, I}
    layers::L
    nchan::N
    freqs::F
    times::T
    antenna_pairs::B
    feeds::P
    loc::I
end

function GroupCells(group::XRadio.ProcessingSet, geom::DataGeometry)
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
    return GroupCells(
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
function _family_cells(gc::GroupCells, params::FringeSearch)
    nsearch = max(length(gc.antenna_pairs) * length(gc.feeds), 1)
    return _search_cells(gc.freqs, gc.times, params) * nsearch
end

# Buffers for one cell's weighted plane, `(length(gc.freqs), length(gc.times))`
# at the visibilities' element type.
function _plane_buffers(gc::GroupCells)
    V = parent(first(first(gc.layers)))
    X = similar(V, eltype(V), (length(gc.freqs), length(gc.times)))
    return X, similar(X, real(eltype(V)))
end

# A workspace for the cells of `gc`, its scratch `scratch_of(X)`.
FringeWorkspace(gc::GroupCells, scratch_of) = FringeWorkspace(_plane_buffers(gc)..., scratch_of)

# Cell `(j, q)`'s weighted plane (`_weigh_plane!`) in `(X, Wm)`, frequency-fastest,
# one member's channels after another. A member that does not store the cell
# contributes rows of zero weight.
function _gather_cell!(X, Wm, gc::GroupCells, j::Integer, q::Integer)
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
    search_scan(gc::GroupCells, geom::DataGeometry, params::FringeSearch; executor) -> DimStack

Fringe-search every cross (antenna pair, feed pair) cell of a scan group, its
Measurement Sets (one per spectral window, sharing one time axis) indexed by
cell in `gc`. Each cell's plane is gathered across the members in frequency
order, so the delay search spans every window. Autocorrelations are skipped.
`geom` supplies the reference frequency `f0` and the spectral windows.

Returns a `DimStack` over `AntennaPair × FeedPair` whose layers are the seven
[`Detection`](@ref) fields (`:delay`/`:rate`/`:phase`/`:amp`/`:snr`/`:pfa`/`:valid`).
A scan of two or more spectral windows also holds `:window_delay`,
`:window_phase`, `:window_amp` and `:window_snr` over `AntennaPair × FeedPair ×
SpectralWindow` (the lookup holds the window names): each window measured at
the cell's joint peak, its delay refined within the window from the joint
delay at the joint rate, its phase referred to the window's mean frequency and
the epoch. A window's values are `NaN` where the cell is not `valid` or the
window holds no usable sample, and its delay is `NaN` for a single channel.

The stack's metadata holds `epoch`, the mean time (s) the phases are referred
to (delay, rate and SNR do not depend on it); `ncells`, the trial count of each
`pfa`, which covers the scan's `ncross×npol` searches (Bonferroni,
`_family_cells`) so that it compares directly with `Stationization.pfa_max`
whatever else a solve holds; and `windows`, `nothing` or, per window in
`SpectralWindow` order, its `name`, `channels` (positions in
`geom.channel_freqs`), mean frequency `f0` and RMS spread `freq_rms`.

The `AntennaPair` lookup holds each cross pair's antenna names, in `geom`'s
station order, and the `FeedPair` lookup the feed-index pairs. The layers' element type is the real
type of the visibilities. Results are bit-identical to the serial loop
regardless of the fan-out `executor`.
"""
function search_scan(gc::GroupCells, geom::DataGeometry, params::FringeSearch; executor)
    C = eltype(first(first(gc.layers)))
    ax = _search_axes(gc.freqs, gc.times, params, C)
    family_cells = _family_cells(gc, params)
    stack = _measure_cells(gc, geom, family_cells, executor, X -> scratch(ax.grid, ax, X)) do ws, lik, j, q
        _baseline_fringe_search(ws, lik, ax, params, family_cells)
    end
    _warn_edge_peaks(stack, params, ax)
    return stack
end

# Every cross cell of `gc` measured by `measure(workspace, likelihood, j, q) ->
# Detection`, the likelihood's phases referred to `geom.f0` and the scan's mean
# time, and read out over the scan's spectral windows at that detection: the
# stack `search_scan` documents, `ncells` its recorded trial count. Each task
# holds one workspace, its scratch `scratch_of(X)`.
function _measure_cells(measure, gc::GroupCells, geom::DataGeometry, ncells, executor, scratch_of)
    C = eltype(first(first(gc.layers)))
    T = real(C)
    epoch = sum(gc.times) / length(gc.times)
    windows = _readout_windows(gc, geom)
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
    wcube = _window_layers(windows, dims, T)

    workspace = TaskLocalValue(() -> FringeWorkspace(gc, scratch_of))
    tforeach(vec(CartesianIndices(valid)); scheduler = executor) do I
        j, q = Tuple(I)
        ws = workspace[]
        _gather_cell!(ws.X, ws.Wm, gc, j, q)
        lik = FringeLikelihood(ws.X, ws.Wm, gc.freqs, gc.times, geom.f0, epoch)
        det = measure(ws, lik, j, q)
        scube[AntennaPair(j), FeedPair(q)] = det
        _read_windows!(wcube, windows, det, ws.buffers, lik, j, q)
    end
    metadata = (; epoch, ncells, windows = _window_meta(windows))
    layers = isnothing(windows) ? DimensionalData.layers(scube) : (; DimensionalData.layers(scube)..., wcube...)
    return DimensionalData.DimStack(layers; metadata)
end

# The spectral windows `search_scan` reads each cell out over beside its joint
# peak: `nothing` for a scan of one window, else one entry per spectral window
# of `geom`, in its window order, holding the window's `name`, its `rows` in the
# gathered plane, its `channels` as positions in `geom.channel_freqs`, the mean
# `f0` and RMS spread `freq_rms` of its channel frequencies (Hz), and the
# `delay_bin` (one resolution element) its delay is refined within.
function _readout_windows(gc, geom::DataGeometry)
    rank, nspw = Calibration.freq_segment_ids(PerSpectralWindow(), geom)
    nspw < 2 && return nothing
    isempty(geom.spw_names) && throw(
        ArgumentError("the scan's geometry holds $nspw spectral windows but names none"),
    )
    position = Dict(f => c for (c, f) in pairs(geom.channel_freqs))
    window_of_row = [rank[position[f]] for f in gc.freqs]
    return map(1:nspw) do w
        rows = _row_block(findall(==(w), window_of_row), geom.spw_names[w])
        freqs = gc.freqs[rows]
        (;
            name = geom.spw_names[w], rows, channels = findall(==(w), rank),
            f0 = sum(freqs) / length(freqs), freq_rms = _rms_spread(freqs),
            delay_bin = _window_delay_bin(freqs),
        )
    end
end

_window_meta(::Nothing) = nothing
_window_meta(windows) = [(; w.name, w.channels, w.f0, w.freq_rms) for w in windows]

# A window's rows of the gathered plane as one contiguous range, so its views
# of the plane stay strided.
function _row_block(rows, name)
    block = first(rows):last(rows)
    length(block) == length(rows) || throw(
        ArgumentError("spectral window $(name)'s channels are not one contiguous block of the scan's frequency axis")
    )
    return block
end

# The total of `Wm` over the rows `rows`, a column at a time.
_rows_sum(Wm, rows) = sum(t -> sum(view(Wm, rows, t)), axes(Wm, 2))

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

# Read cell `(j, q)`, its likelihood `lik`, out over each window at the point
# `det` (`valid`, `delay`, `rate`): per window, the MLE of the delay on the
# window's channels from `det.delay` at `det.rate`, referred to the window's
# `f0` and `lik.t0`.
_read_windows!(::Nothing, windows, det, buf, lik, j, q) = nothing

function _read_windows!(out::NamedTuple, windows, det, buf, lik::FringeLikelihood, j, q)
    det.valid || return nothing
    for (w, win) in pairs(windows)
        wlik = _rows_likelihood(lik, win.rows, win.f0, _rows_sum(lik.Wm, win.rows))
        wlik.Wsum > 0 || continue
        start = (; det.delay, det.rate, delay_step = win.delay_bin, rate_step = 0)
        pk = _mle(_rows_buffers(buf, win.rows), wlik, start)
        cell = (AntennaPair(j), FeedPair(q), SpectralWindow(w))
        out.window_delay[cell...] = iszero(win.delay_bin) ? oftype(pk.delay, NaN) : pk.delay
        out.window_phase[cell...] = angle(pk.D)
        out.window_amp[cell...] = abs(pk.D) / wlik.Wsum
        out.window_snr[cell...] = abs(pk.D) / sqrt(wlik.Wsum)
    end
    return nothing
end
