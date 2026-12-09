# One baseline's fringe search and delay–rate map on plain `(nchan, ntime)`
# arrays: the kernels the scan search and `fringe_search_map` run on each
# gathered cell, with the pfa over that one search's cells.
using Gustavo

function weighted_plane(V, W; flags = falses(size(V)))
    C = eltype(V)
    return Gustavo.Fring._weigh_plane!(similar(V, C), similar(V, real(C)), V, W, flags)
end

function search_plane(V, W, freqs, times, f0, t0; opts = Gustavo.Fring.FringeSearch(), flags = falses(size(V)))
    FR = Gustavo.Fring
    X, Wm = weighted_plane(V, W; flags)
    ax = FR._search_axes(freqs, times, opts, eltype(X))
    ws = FR.FringeWorkspace(X, Wm, X -> FR.scratch(ax.grid, ax, X))
    return FR._baseline_fringe_search(ws, FR.FringeLikelihood(X, Wm, freqs, times, f0, t0), ax, opts, FR._search_cells(ax, opts))
end

function map_plane(V, W, freqs, times, f0, t0; opts = Gustavo.Fring.FringeSearch())
    FR = Gustavo.Fring
    X, Wm = weighted_plane(V, W)
    return FR._fringe_map(FR.FringeLikelihood(X, Wm, freqs, times, f0, t0), opts, FR._search_cells(freqs, times, opts))
end

# Every cell of one scan group (a `ProcessingSet` or its `GroupCells`), as
# `fit(FringeSearch(...), ps)` searches or steers it.
_group_cells(ps, geom) = Gustavo.Fring.GroupCells(ps, geom)
_group_cells(gc::Gustavo.Fring.GroupCells, geom) = gc

function _scan_keywords(gc, geom, search, executor, t0)
    FR = Gustavo.Fring
    return (; windows = FR._readout_windows(search.readout, gc, geom), executor, t0)
end

function scan_search(group, geom, search = Gustavo.Fring.FringeSearch(); executor = SerialScheduler(), t0 = geom.t0)
    gc = _group_cells(group, geom)
    return Gustavo.Fring.search_scan(
        gc, geom, search; _scan_keywords(gc, geom, search, executor, t0)...,
        family_cells = Gustavo.Fring._family_cells(gc, search),
    )
end

function scan_steer(group, geom, search, predicted; executor = SerialScheduler(), t0 = geom.t0)
    gc = _group_cells(group, geom)
    return Gustavo.Fring.steer_scan(gc, geom, search, predicted; _scan_keywords(gc, geom, search, executor, t0)...)
end
