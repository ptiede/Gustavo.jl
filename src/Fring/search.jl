# ── Per-baseline FFT delay/rate fringe search ────────────────────────────────
#
# The algorithm — the matched filter, its evaluation as a 2-D FFT over a
# uniform frequency × time grid, oversampling, multi-band aliasing and the
# hierarchical SBD → MBD decomposition — is derived in
# `docs/src/fringe_fitting.md`.
#
# Precision: the compute type `C` follows the visibility block's own eltype, so
# a `ComplexF32` caller's FFT runs natively in `Float32`. Axis origins and
# spacings (`_uniform_axis`'s `origin`/`step`, `MBDAxes`'s `f_lo`)
# and the `freqs`/`times` that `_exact_matched_filter` uses must stay `Float64`
# whatever `C` is: they are absolute physical values near 10¹¹ Hz, and
# `Float32`'s ~7 significant digits would quantize a GHz-scale origin to within
# a few kHz, enough to misround channel bins on fine spacing. Only relative
# quantities — grid reciprocals, FFT outputs, a coordinate's offset from its
# origin — narrow to `T`; every sum, phase and refined peak is at `T`.

"""
    AbstractSearchAlgorithm

How the delay search lays out its FFT grid: [`FullGrid`](@ref) or
[`HierarchicalMBD`](@ref).
"""
abstract type AbstractSearchAlgorithm end

"""
    FullGrid()

One brute-force FFT over the common-Δf grid spanning the whole frequency axis.
Simple and fast for contiguous bands (e.g. VLBA); on widely-separated narrow
bands the grid is almost entirely zero-padding.
"""
struct FullGrid <: AbstractSearchAlgorithm end

"""
    HierarchicalMBD()

Hierarchical single-band → multi-band delay search (HOPS/fourfit style): a
per-band in-band delay, then a multi-band delay over the band origins, which
resolves the MBD ambiguity explicitly against the in-band delay. Far cheaper
than [`FullGrid`](@ref) when narrow bands are spread over a wide span
(VGOS-style). Throws when the frequency axis cannot support it: a degenerate
or unsorted axis, fewer than two band blocks, band origins on no common grid
or sharing a grid bin, a band-origin grid over 65536 points, or no delay or
rate inside the search windows. `algorithm = :auto` runs the full grid in
those cases instead.
"""
struct HierarchicalMBD <: AbstractSearchAlgorithm end

"""
    FringeSearch(; delay_window, rate_window, oversample, algorithm, steer_cells, readout)

Options for a fringe search: `fit(FringeSearch(...), ps)` searches every scan
of `ps`, and [`fringe_search_map`](@ref) maps one baseline's search.

Every cell holding usable data yields a peak with its signal-to-noise and
false-alarm probability; no detection threshold is applied here — admission
to the station solve is [`Stationization`](@ref)'s decision, taken on the
recorded `pfa`.

- `delay_window`  : `(lo, hi)` delay search window in seconds. Default ±1 µs.
- `rate_window`   : `(lo, hi)` fringe-rate search window in Hz. Default ±0.8 Hz.
  Narrowing it buys no speed (the FFT spans the whole plane), only a smaller
  false-alarm trial count, while a window narrower than the true rate spread
  hides a station outright. Keep any choice well inside the ±1/(2Δt) Nyquist
  rate, past which a peak is an alias of its own wrap.
- `oversample`    : zero-padding factor per axis, equivalently the number of grid
  cells laid across the main lobe of the delay (or rate) response. It sets which
  lobe the search finds, not how accurately the peak is then measured — the peak
  is polished off-grid on the exact matched filter — so it only has to be fine
  enough to tell the main lobe from the alias lobes a gapped axis puts beside it.
  `:auto` (default) therefore reads each axis's factor off that axis's own
  sparsity: 2 for contiguous channels or integrations, rising to 8 as the bands
  sparsify toward the [`HierarchicalMBD`](@ref) crossover. An explicit positive
  `Int` pads both axes by that factor; raise it if detections are landing on a
  multi-band alias, or lower it if the axes are contiguous and the search is the
  bottleneck. The grid is `oversample·nchan × oversample·ntime`.
- `algorithm`     : [`FullGrid`](@ref)`()`, [`HierarchicalMBD`](@ref)`()`, or the sentinel `:auto` (default), which picks
  between them from the frequency axis: `HierarchicalMBD` when the axis has ≥ 2
  band blocks and the common grid would be > 4× the real channel count (mostly
  zero-padding), else `FullGrid`. Contiguous-band data (e.g. VLBA) always takes
  the full-grid path.
- `steer_cells`   : the trial count of a steered measurement's `pfa`, the cells
  covering the uncertainty of the predicted fringe location (see
  `fit(::FringeSearch, ps; at)`). Default 9.
- `readout`       : how [`search_scan`](@ref) reads each cell out at its peak.
  `GlobalFrequency()` (default) reads the joint peak alone. `PerSpectralWindow()`
  also measures each spectral window at the joint peak: the window's delay,
  polished within the window from the joint delay, and its phase, amplitude and
  SNR, the phase referred to the window's mean frequency. The joint search is
  unchanged, so every window shares its rate and `pfa`.
"""
Base.@kwdef struct FringeSearch
    delay_window::Tuple{Float64, Float64} = (-1.0e-6, 1.0e-6)
    rate_window::Tuple{Float64, Float64} = (-0.8, 0.8)
    oversample::Union{Symbol, Int} = :auto
    algorithm::Union{Symbol, AbstractSearchAlgorithm} = :auto
    steer_cells::Float64 = 9.0
    readout::AbstractFrequencySegmentation = GlobalFrequency()
end

"""
    Detection{T} = @NamedTuple{delay, rate, phase, amp, snr, pfa, valid}

The result of a single-baseline fringe search. `delay` (s) and `rate` (Hz) are
the station-pair group delay and fringe rate; `phase` (rad) is the constant
phase φ referenced to `(f0, t0)`; `amp` is the coherent amplitude; `snr` the
detection signal-to-noise.

`pfa` is the probability that noise alone would produce a peak this strong
somewhere in the search family the measurement belongs to — the whole family of
(baseline × product × scan) searches sharing one false-alarm budget, not this
one search in isolation, so it is directly comparable to
`Stationization.pfa_max`.

`valid` says a peak was measured here, not that it passed any threshold: it is
false only for a cell with no usable data (zero total weight, no peak), whose
other fields are all zero and carry no information. `pfa` is the quantity that
separates a real fringe from noise.

`T` is the search's compute precision (`real(C)` for a `ComplexF32`/`ComplexF64`
visibility block).
"""
const Detection{T} = @NamedTuple{
    delay::T, rate::T, phase::T,
    amp::T, snr::T, pfa::T, valid::Bool,
}

# The zeroed detection of a cell with no usable data, at precision `T`. `pfa` is
# 1 — certainty that noise explains it — so a cell that reaches an admission test
# despite `valid = false` is rejected rather than admitted on a zero `pfa`.
_invalid_detection(::Type{T}) where {T} =
    Detection{T}((zero(T), zero(T), zero(T), zero(T), zero(T), one(T), false))

# The detection at the refined peak `Dref` of the matched filter, from the
# plane's total weight `Wsum`: each component of `D` has variance `Wsum` under
# noise, so `|Dref| / √Wsum` is the amplitude over its per-component σ.
function _detection(Dref, delay, rate, Wsum::T, family_cells::Real) where {T}
    absref = abs(Dref)
    snr = absref / sqrt(Wsum)
    phase = rem2pi(angle(Dref), RoundNearest)
    return Detection{T}((delay, rate, phase, absref / Wsum, snr, T(fringe_pfa(snr, family_cells)), true))
end

# One task's buffers for the cells of a scan: the cell's weighted plane
# `X = w·v` and `Wm = w` (zero at an unusable sample), the vectors the
# exact-filter polish collapses the plane into, and the search algorithm's own
# `scratch` (`nothing` for a measurement that runs no search).
struct FringeWorkspace{M <: AbstractMatrix, W <: AbstractMatrix, B, R}
    X::M
    Wm::W
    polish::B
    scratch::R
end

# The workspace around the plane `(X, Wm)`, its scratch `scratch_of(X)`.
function FringeWorkspace(X::AbstractMatrix, Wm::AbstractMatrix, scratch_of)
    C = eltype(X)
    S = similar(X, C, (axes(X, 1),))
    polish = (; S, Tt = similar(X, C, (axes(X, 2),)), cf = similar(S))
    return FringeWorkspace(X, Wm, polish, scratch_of(X))
end

# The scan's shared FFT plan at compute type `C`. `FFTW.MEASURE` times candidate
# transforms when a size is first planned (about a second; FFTW remembers the
# choice for later plans of that size), and runs 6–8× faster on the padded
# search grids than the `ESTIMATE` heuristic. Its choice can differ between runs,
# and with it the FFT's rounding, but the FFT only places the grid peak: the
# reported delay, rate, phase and SNR come from the exact matched filter at the
# polished peak. The plan depends only on the padded grid size and `C`, so it is
# built once per scan and shared read-only across every baseline/task: FFTW
# executes one plan concurrently across threads through out-of-place
# `mul!(D, plan, G)`, which never mutates the plan.
_plan_grid(::Type{C}, nf::Integer, nt::Integer) where {C} = plan_fft(zeros(C, nf, nt); flags = MEASURE)

# Uniform-grid descriptor for one axis: the origin, spacing, and grid length such
# that every sample `x` lands at `round((x - origin)/Δ) + 1 ∈ 1:n`. Δ is the
# median adjacent spacing (robust to gaps); n spans min→max. A length-1 axis is
# degenerate (Δ = 1, n = 1) — its conjugate (delay or rate) is not searched.
# Always Float64: `x` is an absolute physical (Hz, s) axis, and origin/step keep
# full precision regardless of the search's compute type `C` (see the header
# note on precision scope).
function _uniform_axis(x::AbstractVector)
    n = length(x)
    n <= 1 && return (origin = (isempty(x) ? 0.0 : float(first(x))), step = 1.0, n = 1, degenerate = true)
    xs = sort(collect(float.(x)))
    diffs = diff(xs)
    Δ = median(diffs)
    Δ = Δ > 0 ? Δ : 1.0
    span = xs[end] - xs[1]
    ngrid = round(Int, span / Δ) + 1
    return (origin = xs[1], step = Δ, n = ngrid, degenerate = false)
end

# Next FFT-friendly size ≥ m (products of small primes are fast in FFTW).
_fast_fft_size(m::Integer) = nextprod((2, 3, 5, 7), max(1, m))

# A `_uniform_axis` descriptor (concrete NamedTuple type, so `SearchAxes` fields
# stay type-stable). Always Float64 — see `_uniform_axis`.
const _Axis = @NamedTuple{origin::Float64, step::Float64, n::Int, degenerate::Bool}

# Per-(scan group) search-grid geometry: the frequency/time uniform-axis
# descriptors, the padded FFT sizes, and the conjugate delay/rate coordinate
# vectors (at compute precision `T`). These depend only on (freqs, times,
# oversample, C), so `_search_axes` builds them once per scan group for every
# (antenna pair, feed pair) cell.
struct SearchAxes{T, G}
    fax::_Axis
    tax::_Axis
    nf_pad::Int
    nt_pad::Int
    delays::Vector{T}
    rates::Vector{T}
    grid::G                    # the algorithm's own geometry: `FullGridAxes` or `MBDAxes`
end

# The full-grid search's geometry: its FFT plan at compute type `C` and the
# in-window rows (`delay_bins`) and columns (`rate_bins`) of the transformed
# plane, in FFT order: the peak scan keeps the first of equal cells, so the
# order decides between exactly equal aliases.
struct FullGridAxes{P}
    plan::P
    delay_bins::Vector{Int}
    rate_bins::Vector{Int}
end

# The full-grid search's per-task buffers: the gridded plane `G` and its
# transform `D`.
struct FullGridScratch{M <: AbstractMatrix}
    G::M
    D::M
end

scratch(::FullGridAxes, ax::SearchAxes, X) =
    FullGridScratch(similar(X, eltype(X), (ax.nf_pad, ax.nt_pad)), similar(X, eltype(X), (ax.nf_pad, ax.nt_pad)))

# The positions of `x` inside `window`.
_window_bins(x, window, degenerate::Bool) = [k for k in eachindex(x) if _in_window(x[k], window, degenerate)]

# One grid step of each conjugate axis (zero on a degenerate axis, whose
# coordinate is not searched).
_delay_bin(ax::SearchAxes{T}) where {T} = ax.fax.degenerate ? zero(T) : T(1 / (ax.nf_pad * ax.fax.step))
_rate_bin(ax::SearchAxes{T}) where {T} = ax.tax.degenerate ? zero(T) : T(1 / (ax.nt_pad * ax.tax.step))

# The rate axis spans ±1/(2Δt); a window reaching into that wrap admits peaks
# indistinguishable from aliases of their own conjugate. The window is a
# configuration choice rather than a per-group event, hence `maxlog`.
function _check_rate_window(tax::_Axis, opts::FringeSearch)
    tax.degenerate && return nothing
    nyquist = 1 / (2 * tax.step)
    half = max(abs(opts.rate_window[1]), abs(opts.rate_window[2]))
    half > 0.8 * nyquist && @warn(
        "FringeSearch rate_window half-width $(round(half, sigdigits = 3)) Hz reaches " *
            "$(round(Int, 100 * half / nyquist))% of the ±$(round(nyquist, sigdigits = 3)) Hz Nyquist " *
            "rate of a $(round(tax.step, sigdigits = 3)) s integration — peaks near the wrap are aliases.",
        maxlog = 1,
    )
    return nothing
end

# False-alarm level at which an edge-pinned peak is worth reporting. This is a
# diagnostic level only; admission to the station solve is
# `Stationization.pfa_max`'s decision.
const _EDGE_WARN_PFA = 1.0e-4

"""
    _warn_edge_peaks(scube, opts, ax)

Warn when a peak strong enough to be a detection sits on the `rate_window`
boundary. The window, not the data, then chose that peak: the true fringe rate
lies outside it, and the station it belongs to is being hidden rather than
measured.
"""
function _warn_edge_peaks(scube, opts::FringeSearch, ax::SearchAxes)
    ax.tax.degenerate && return nothing
    lo, hi = opts.rate_window
    (isfinite(lo) && isfinite(hi)) || return nothing
    drate = _rate_bin(ax)
    rate = scube[:rate]
    pfa = scube[:pfa]
    valid = scube[:valid]
    n = 0
    for i in eachindex(rate, pfa, valid)
        (valid[i] && pfa[i] <= _EDGE_WARN_PFA) || continue
        (rate[i] - lo <= drate || hi - rate[i] <= drate) && (n += 1)
    end
    n > 0 && @warn(
        "$n detection(s) peak within one grid step of the rate_window boundary " *
            "(±$(round(max(abs(lo), abs(hi)), sigdigits = 3)) Hz): their fringe rate lies outside the window.",
        maxlog = 1,
    )
    return nothing
end

# The scan's search geometry for `algorithm`, at compute type `C`.
function _search_axes(
        freqs::AbstractVector, times::AbstractVector, opts::FringeSearch, ::Type{C}, algorithm = opts.algorithm,
    ) where {C}
    T = real(C)
    fax = _uniform_axis(freqs)
    tax = _uniform_axis(times)
    _check_rate_window(tax, opts)
    # Resolved once here, so every grid below reads a concrete Int.
    nf_pad = fax.degenerate ? 1 : _fast_fft_size(_resolve_oversample(opts.oversample, fax, length(freqs)) * fax.n)
    nt_pad = tax.degenerate ? 1 : _fast_fft_size(_resolve_oversample(opts.oversample, tax, length(times)) * tax.n)
    delays = fax.degenerate ? [zero(T)] : collect(fftfreq(nf_pad, T(1.0 / fax.step)))
    rates = tax.degenerate ? [zero(T)] : collect(fftfreq(nt_pad, T(1.0 / tax.step)))
    base = (; fax, tax, nf_pad, nt_pad, delays, rates)
    return SearchAxes(base..., _grid_axes(algorithm, freqs, base, opts, C))
end

# The weighted plane of visibilities `V`, weights `W` and flags `F`, in the
# compute type of `X`: `X = w·v` and `Wm = w` at each usable sample, zero at the
# rest. Every kernel sweeps a cell's plane many times, so the usability test
# and the weighting are paid once here, and the sweeps are plain products.
function _weigh_plane!(X::AbstractMatrix{C}, Wm, V, W, F) where {C}
    axes(X) == axes(Wm) == axes(V) == axes(W) == axes(F) || throw(
        DimensionMismatch("the weighted plane has axes $(axes(X)); the layers have $(axes(V))"),
    )
    T = real(C)
    for I in CartesianIndices(V)
        w = W[I]
        v = V[I]
        if _usable(F[I], w, v)
            X[I] = T(w) * v
            Wm[I] = T(w)
        else
            X[I] = zero(C)
            Wm[I] = zero(T)
        end
    end
    return X, Wm
end

# `x` labels dimension `d` of the plane `V`.
function _check_coord(V, d, x)
    axes(x, 1) == axes(V, d) || throw(
        DimensionMismatch("a coordinate vector has axes $(axes(x, 1)); dimension $d of the plane has $(axes(V, d))"),
    )
    return nothing
end

# `cis(−2π·x·(coord − origin))` at precision `T`. The offset is taken before
# narrowing: `coord` and `origin` are absolute (Hz, s) values.
@inline _phasor(::Type{T}, x, coord, origin) where {T} = cis(-2 * T(π) * T(x) * T(coord - origin))

# Grid the weighted plane `(X, Wm)` of channels `rows` onto `G` (zeroed here),
# the frequency axis starting at `forigin` with spacing `fax.step`; returns
# `Wsum` plus the total weight gridded. Samples off `G` are dropped.
function _grid!(
        G::AbstractMatrix{C}, X, Wm, freqs, times, rows, forigin::Real, fax::_Axis, tax::_Axis,
        Wsum::T,
    ) where {C, T}
    fill!(G, zero(C))
    for ti in axes(X, 2), ci in rows
        w = Wm[ci, ti]
        iszero(w) && continue
        bf = fax.degenerate ? 1 : round(Int, (freqs[ci] - forigin) / fax.step) + 1
        bt = tax.degenerate ? 1 : round(Int, (times[ti] - tax.origin) / tax.step) + 1
        (1 <= bf <= size(G, 1) && 1 <= bt <= size(G, 2)) || continue
        G[bf, bt] += X[ci, ti]
        Wsum += w
    end
    return Wsum
end

# `X` and `Wm` are one `(Frequency, Ti)` plane labeled by `freqs` and `times`.
function _check_plane(X, Wm, freqs, times)
    check_layer_axes(X, Wm)
    _check_coord(X, 1, freqs)
    _check_coord(X, 2, times)
    return nothing
end

# Grid the plane onto `s.G` and transform it into `s.D`; returns Σw.
function _transform!(s::FullGridScratch, grid::FullGridAxes, X, Wm, freqs, times, ax::SearchAxes{T}) where {T}
    Wsum = _grid!(s.G, X, Wm, freqs, times, axes(X, 1), ax.fax.origin, ax.fax, ax.tax, zero(T))
    Wsum > 0 && mul!(s.D, grid.plan, s.G)
    return Wsum
end

# One cell's detection: the search algorithm's rough peak on the weighted plane
# in `ws`, polished on the exact matched filter. Called once per (antenna pair,
# feed pair) cell with the scan's shared axes `ax`.
function _baseline_fringe_search(
        ws::FringeWorkspace, freqs::AbstractVector, times::AbstractVector, f0::Real, t0::Real,
        ax::SearchAxes, opts::FringeSearch, family_cells::Real,
    )
    (; X, Wm) = ws
    _check_plane(X, Wm, freqs, times)
    peak = _rough_peak(ax.grid, ws.scratch, X, Wm, freqs, times, f0, t0, ax, opts)
    return _polished_detection(ws, peak, freqs, times, f0, t0, family_cells)
end

# The detection at the rough `peak`, or the invalid one when there is none. The
# grid only locates the main lobe; the reported delay, rate, phase and amplitude
# come from the exact matched filter, referenced to (f0, t0):
#     Dref = Σ w·V·exp(−2πi[delay·(f−f0) + rate·(t−t0)])
# so amp = |Dref|/Σw and φ = angle(Dref).
function _polished_detection(ws::FringeWorkspace, peak, freqs, times, f0, t0, family_cells)
    isnothing(peak) && return _invalid_detection(real(eltype(ws.X)))
    (; delay, rate, delay_bin, rate_bin, Wsum) = peak
    pk = _polish_peak_exact!(ws.polish, ws.X, freqs, times, f0, t0, delay, rate; delay_bin, rate_bin)
    return _detection(pk.Dref, pk.delay, pk.rate, Wsum, family_cells)
end

# The search's rough peak `(; delay, rate, delay_bin, rate_bin, Wsum)` inside
# the search windows, from which the polish starts, or `nothing` when the cell
# holds no usable sample or no window cell.
function _rough_peak(
        grid::FullGridAxes, s::FullGridScratch, X::AbstractMatrix, Wm::AbstractMatrix,
        freqs::AbstractVector, times::AbstractVector, f0::Real, t0::Real,
        ax::SearchAxes, opts::FringeSearch,
    )
    Wsum = _transform!(s, grid, X, Wm, freqs, times, ax)
    return _plane_peak(s.D, grid, ax, Wsum)
end

# The largest in-window cell of the transformed plane `D`.
function _plane_peak(D, grid::FullGridAxes, ax::SearchAxes, Wsum)
    Wsum > 0 || return nothing
    kbest = lbest = 0
    peakabs = -one(Wsum)
    for l in grid.rate_bins, k in grid.delay_bins
        a = abs(D[k, l])
        if a > peakabs
            peakabs = a
            kbest = k
            lbest = l
        end
    end
    peakabs >= 0 || return nothing
    return (; delay = ax.delays[kbest], rate = ax.rates[lbest], delay_bin = _delay_bin(ax), rate_bin = _rate_bin(ax), Wsum)
end

# The matched filter `Σ w·v·cis(−2π[delay·(f−f0) + rate·(t−t0)])` of the weighted
# plane `X`: the frequency collapse at `delay`, swept at `rate`.
function _exact_matched_filter(
        X::AbstractMatrix{C}, freqs::AbstractVector, times::AbstractVector, f0::Real, t0::Real,
        delay::Real, rate::Real,
    ) where {C}
    _check_coord(X, 2, times)
    Tt = similar(X, C, (axes(X, 2),))
    cf = similar(X, C, (axes(X, 1),))
    _collapse_freq!(Tt, cf, X, freqs, f0, delay)
    return _phase_sum(Tt, times, t0, rate)
end

# ── Separable evaluation: collapse one axis, then sweep the other ───────────
#
# The matched-filter phase is separable, so collapsing the weighted plane `X`
# along one axis leaves a vector the conjugate coordinate can be swept over in
# O(length):
#
#     S[c] = Σ_t X[c,t]·cis(−2π·ṙ(t−t0))   ⇒  D(τ, ṙ) = Σ_c S[c]·cis(−2π·τ(f_c−f0))
#     T[t] = Σ_c X[c,t]·cis(−2π·τ(f_c−f0)) ⇒  D(τ, ṙ) = Σ_t T[t]·cis(−2π·ṙ(t−t0))
#
# Each collapse is one matrix–vector product. A coordinate-descent step
# therefore costs one product for the whole axis rather than one per probe,
# which is what `_polish_peak_exact!` is built on. `_exact_matched_filter` is the
# frequency collapse followed by its sweep, so the two agree exactly;
# `_collapse_time!` sums time-major and agrees to float rounding.

# `pt` is scratch for the time phasors.
function _collapse_time!(S, pt, X::AbstractMatrix{C}, times, t0::Real, rate::Real) where {C}
    _check_coord(X, 1, S)
    _check_coord(X, 2, times)
    T = real(C)
    for ti in eachindex(pt, times)
        pt[ti] = _phasor(T, rate, times[ti], t0)
    end
    return mul!(S, X, pt)
end

function _collapse_freq!(Tt, cf, X::AbstractMatrix{C}, freqs, f0::Real, delay::Real) where {C}
    _check_coord(X, 1, freqs)
    _check_coord(X, 1, cf)
    _check_coord(X, 2, Tt)
    T = real(C)
    for ci in eachindex(cf, freqs)
        cf[ci] = _phasor(T, delay, freqs[ci], f0)
    end
    return mul!(Tt, transpose(X), cf)
end

# `Σ_k z[k]·cis(−2π·x·(coord[k] − origin))` — the collapsed cube evaluated at one
# conjugate coordinate.
function _phase_sum(z, coord, origin::Real, x::Real)
    T = real(eltype(z))
    D = zero(eltype(z))
    for k in eachindex(z, coord)
        D += z[k] * _phasor(T, x, coord[k], origin)
    end
    return D
end

# Refine a coarse (delay, rate) peak by maximizing the exact matched filter
# |Σ w·V·exp(−2πi[τ(f−f0)+ṙ(t−t0)])| directly, rather than fitting a parabola to
# the coarse FFT |D|, whose bias grows with the grid cell size. Passes of a
# per-axis 3-point parabolic step on the exact objective, seeded at the FFT peak
# cell with a half-bin probe. Each axis is swept on its collapsed vector
# (`_collapse_time!`/`_collapse_freq!`), so a pass costs two matrix–vector
# products of the weighted plane rather than one sweep per probe.
#
# The passes end once the probe is below 1/256 of the axis's resolution, over
# which the main lobe is quadratic to well within the noise; the accepted step
# is the parabola vertex, a continuous estimate, so the achieved resolution is
# not the bracket width.
# Optimizing the true objective can only raise |D|, so the refined SNR is at
# least the on-grid SNR; steps that leave the seed cell or head downhill are
# rejected, so a coarse grid still seeds it safely. A zero bin leaves that
# coordinate fixed (a degenerate axis); with both zero the polish reduces to a
# single exact evaluation. Returns `(delay, rate, Dref)` at the compute
# precision `real(eltype(X))`. `buf` holds the collapsed vectors `S`, `Tt` and
# the phasors `cf`, index-matched to `X`'s axes so `_phase_sum`'s
# `eachindex(z, coord)` checks each against the coordinate it is swept over.
function _polish_peak_exact!(
        buf, X, freqs, times, f0, t0, delay0::Real, rate0::Real;
        delay_bin::Real, rate_bin::Real,
    )
    T = real(eltype(X))
    (; S, Tt, cf) = buf
    delay, rate = T(delay0), T(rate0)
    # Per-axis probe half-width, halved each pass until it is below 1/256 of
    # the axis's resolution (1/span), so the polish ends at the same precision
    # whatever the grid. The seed is the FFT argmax, so the true peak lies
    # within ±half a grid bin and probing ±bin/2 brackets it. Where the three
    # probes are concave the parabolic vertex is taken, else a step toward the
    # taller side; the step is clamped to one probe width rather than rejected,
    # since a coarse-grid parabola can overshoot the sinc peak, so the point
    # always walks toward the peak and only an uphill move is kept. Each axis'
    # three probes and its center are read off the same collapsed vector, so the
    # parabola is built from mutually consistent values.
    hd = T(delay_bin) / 2
    hr = T(rate_bin) / 2
    hd_min = T(_finest_probe(freqs))
    hr_min = T(_finest_probe(times))
    _collapse_time!(S, Tt, X, times, t0, rate)
    collapsed_at = rate
    Dref = _phase_sum(S, freqs, f0, delay)
    while hd > hd_min || hr > hr_min
        if hd > hd_min
            rate == collapsed_at || (_collapse_time!(S, Tt, X, times, t0, rate); collapsed_at = rate)
            delay, Dref = _polish_step(S, freqs, f0, delay, hd, Dref)
            hd /= 2
        end
        if hr > hr_min
            _collapse_freq!(Tt, cf, X, freqs, f0, delay)
            rate, Dref = _polish_step(Tt, times, t0, rate, hr, Dref)
            hr /= 2
        end
    end
    return (; delay, rate, Dref)
end

# The polish's last probe half-width on an axis with coordinates `x`: 1/256 of
# its resolution.
_finest_probe(x) = 1 / (256 * (maximum(x) - minimum(x)))

# One polish step of the coordinate `x` swept over the collapsed vector `z`,
# probing `±h`: the moved coordinate and its matched filter when the move is
# uphill, else `x` and `D`.
function _polish_step(z, coord, origin, x, h, D)
    b0 = abs(_phase_sum(z, coord, origin, x))
    am = abs(_phase_sum(z, coord, origin, x - h))
    ap = abs(_phase_sum(z, coord, origin, x + h))
    δ = _probe_step(am, b0, ap, h)
    iszero(δ) && return x, D
    Dn = _phase_sum(z, coord, origin, x + δ)
    return abs(Dn) >= b0 ? (x + δ, Dn) : (x, D)
end

# The polish's step from probes `am, b0, ap` at `−h, 0, +h`: the parabola vertex
# where they are concave, else `h` toward the taller side.
function _probe_step(am, b0, ap, h)
    den = am - 2 * b0 + ap
    den < 0 && return clamp(h * (am - ap) / (2 * den), -h, h)
    return ap > am ? h : am > ap ? -h : zero(h)
end

# 3-point quadratic vertex offset (in bins) given neighbor magnitudes `ym, y0,
# yp` straddling the peak `y0`. Returns 0 if the curvature is non-concave.
function _quad_offset(ym::Real, y0::Real, yp::Real)
    denom = ym - 2y0 + yp
    denom < 0 || return zero(denom)
    δ = (ym - yp) / (2 * denom)
    return clamp(δ, -one(δ) / 2, one(δ) / 2)
end

_wrap(i::Int, n::Int) = mod(i - 1, n) + 1

# Window test; a degenerate axis (single sample) always passes (its conjugate
# coordinate is identically 0).
_in_window(x::Real, window::Tuple{<:Real, <:Real}, degenerate::Bool) =
    degenerate || (window[1] <= x <= window[2])

# ── Hierarchical SBD → MBD search (HOPS/fourfit-style) ───────────────────────
#
# The band factorization, the two FFT stages, the MBD ambiguity and how the
# exact matched filter arbitrates it are derived in
# `docs/src/fringe_fitting.md`. Noise and SNR conventions are identical to the
# full-grid path: every cube cell is a matched-filter output with variance Σw
# under noise.

# Approximate GCD of nonnegative reals within absolute tolerance `tol` (folded
# Euclid: remainders within `tol` of 0 OR of the divisor count as exact).
# Returns 0 when no value exceeds `tol`.
function _approx_gcd(vals::AbstractVector{<:Real}, tol::Real)
    g = 0.0
    for v0 in vals
        v = abs(float(v0))
        v <= tol && continue
        if g == 0.0
            g = v
            continue
        end
        a, b = max(g, v), min(g, v)
        while b > tol
            r = mod(a, b)
            a, b = b, min(r, b - r)
        end
        g = a
    end
    return g
end

# Split the stacked channel axis into contiguous band blocks: runs of channels
# that step by at most 1.5× the in-band spacing Δf, all in one direction. A
# block may run up or down in frequency.
function _detect_freq_groups(freqs::AbstractVector, Δf::Real)
    # The returned ranges index the stacked channel axis, which is 1-based.
    Base.require_one_based_indexing(freqs)
    freqgroups = UnitRange{Int}[]
    lo = 1
    for i in 1:(length(freqs) - 1)
        step = freqs[i + 1] - freqs[i]
        turns = i > lo && sign(step) != sign(freqs[i] - freqs[i - 1])
        if abs(step) > 1.5 * Δf || turns
            push!(freqgroups, lo:i)
            lo = i + 1
        end
    end
    push!(freqgroups, lo:length(freqs))
    return freqgroups
end

# Precomputed hierarchical-search geometry (per scan group, like `SearchAxes`).
# `f_lo` holds absolute band origins (Hz) and stays `Float64`,
# like `_Axis`'s `origin`/`step`; the SBD/MBD/rate coordinates (`ambig`,
# `sbd_bin`, `mbd_bin`, `sbd_val`, `mbd`, `rate_val`) are small FFT-conjugate
# values and track the search's compute precision `T`, like `SearchAxes`'s
# `delays`/`rates`.
struct MBDAxes{T, PB, PC}
    freqgroups::Vector{UnitRange{Int}}   # channel-index blocks, each monotonic in frequency
    f_lo::Vector{Float64}           # per-band grid origin (lowest channel freq)
    bc_bin::Vector{Int}             # band-origin bin on the Δbc grid (1-based)
    nbc_pad::Int                    # padded band-center FFT length
    nfb_pad::Int                    # padded per-band (SBD) FFT length, shared
    ambig::T                        # MBD ambiguity A = 1/Δbc
    sbd_bin::T                      # SBD grid spacing 1/(nfb_pad·Δf)
    mbd_bin::T                      # MBD grid spacing A/nbc_pad
    sbd_idx::Vector{Int}            # SBD FFT rows kept (sorted by SBD value)
    sbd_val::Vector{T}              # SBD value per kept row
    mbd::Vector{T}                  # MBD value per band-center FFT row (FFT order)
    rate_idx::Vector{Int}           # rate FFT cols kept (sorted by value; window ±1)
    rate_val::Vector{T}             # rate value per kept col
    rate_scan::Vector{Int}          # positions in rate_idx inside the rate window
    planb::PB                       # per-band 2-D FFT plan (nfb_pad × nt_pad), compute type C
    planc::PC                       # stage-2 band-center FFT plan (nbc_pad × nrw, dim 1), compute type C
end

# The algorithm `algorithm = :auto` prefers for a frequency axis.
function _resolve_algorithm(alg::Symbol, freqs, fax::_Axis)
    alg === :auto || throw(
        ArgumentError(
            "FringeSearch: algorithm must be :auto, FullGrid() or HierarchicalMBD(); got :$(alg)"
        )
    )
    # Hierarchical only when the common grid is mostly padding (> 4× the real
    # channel count) — else the single FFT is simple and fast enough.
    hierarchical = !fax.degenerate && fax.n > 4 * length(freqs)
    return hierarchical ? HierarchicalMBD() : FullGrid()
end

"""
    _resolve_oversample(oversample, ax, nsamples) -> Int

The zero-padding factor to build one axis of the search grid at, `ax` the
axis's `_uniform_axis` and `nsamples` its sample count: an explicit positive
`Int` passes through, `:auto` reads it off the axis's sparsity. The reasoning
below is for the frequency axis; the time axis follows the same thresholds, and
injected fringes on gapped time axes confirm them there (2 to sparsity 1.25, 4
at sparsity 2, 8 no better than 4).

The padded grid's delay cell is `1/(oversample·n·Δf)` and the main lobe of the
synthesized delay response is about `1/(n·Δf)` wide, so `oversample` is the
number of cells laid across the main lobe. One cell never suffices: the search
reports whichever cell is highest, and the sampled peak is scalloped away from
the true one by up to half a cell.

How finely the lobe must be sampled depends on what it is competing against.
Contiguous channels put a single lobe in the delay window, and scalloping costs
only accuracy — which `_polish_peak_exact!` then recovers off-grid. Channels
gathered into separated bands put a comb of alias lobes beside it, spaced by the
reciprocal of the band-origin spacing, and a scalloped main lobe can be reported
below one of them; the polish cannot undo that, because it refines whichever
lobe it was seeded in. The comb's density tracks `sparsity` — the common grid's
size over the real channel count, the same quantity `_resolve_algorithm` reads
to hand a very gapped axis to [`HierarchicalMBD`](@ref) — so the sampling
requirement tracks it too.

The thresholds come from injected fringes scored on how often the recovered
delay lands on the true lobe, swept over band sparsity and signal-to-noise: 2
cells hold to sparsity ≈ 1.5; 4 is indistinguishable from 8 up to sparsity ≈ 3;
only at the `HierarchicalMBD` crossover (sparsity 4) does 8 measurably beat 4,
and by 1–3 points. Below 2 cells the identification collapses — to 20–50% — at
every signal-to-noise, because it is a grid failure rather than a noise one.

`:auto` is a pure function of the axes, so a recorded `FringeSearch` still
determines the grid: replaying it on the same data resolves identically.
[`HierarchicalMBD`](@ref) floors its own band and band-center grids at 4
regardless of the frequency factor.
"""
function _resolve_oversample(oversample::Symbol, ax::_Axis, nsamples::Integer)
    oversample === :auto || throw(
        ArgumentError(
            "FringeSearch: oversample must be :auto or a positive Int; got :$(oversample)"
        )
    )
    (ax.degenerate || nsamples <= 0) && return 2
    sparsity = ax.n / nsamples
    return sparsity < 2 ? 2 : sparsity < 3 ? 4 : 8
end
function _resolve_oversample(oversample::Integer, ::_Axis, ::Integer)
    oversample >= 1 || throw(
        ArgumentError("FringeSearch: oversample must be ≥ 1; got $(oversample)")
    )
    return Int(oversample)
end

# The search geometry of `algorithm` for one scan, from the shared `base` axes
# (`SearchAxes`'s fields but the grid).
_grid_axes(::FullGrid, freqs, base, opts::FringeSearch, ::Type{C}) where {C} = FullGridAxes(
    _plan_grid(C, base.nf_pad, base.nt_pad),
    _window_bins(base.delays, opts.delay_window, base.fax.degenerate),
    _window_bins(base.rates, opts.rate_window, base.tax.degenerate),
)

function _grid_axes(::HierarchicalMBD, freqs, base, opts::FringeSearch, ::Type{C}) where {C}
    mbd = _hierarchical_axes(freqs, base, opts, C)
    mbd isa AbstractString && throw(
        ArgumentError("HierarchicalMBD cannot search this scan: $mbd. Use FullGrid() or algorithm = :auto.")
    )
    return mbd
end

_grid_axes(algorithm::Symbol, freqs, base, opts::FringeSearch, ::Type{C}) where {C} =
    _auto_grid_axes(_resolve_algorithm(algorithm, freqs, base.fax), freqs, base, opts, C)

# `:auto` runs the full grid wherever the hierarchical search cannot run.
_auto_grid_axes(::FullGrid, freqs, base, opts, ::Type{C}) where {C} =
    _grid_axes(FullGrid(), freqs, base, opts, C)

function _auto_grid_axes(::HierarchicalMBD, freqs, base, opts, ::Type{C}) where {C}
    mbd = _hierarchical_axes(freqs, base, opts, C)
    return mbd isa AbstractString ? _grid_axes(FullGrid(), freqs, base, opts, C) : mbd
end

# The hierarchical band geometry, or the reason the axis cannot support one.
function _hierarchical_axes(freqs, base, opts::FringeSearch, ::Type{C}) where {C}
    base.fax.degenerate && return "the frequency axis is degenerate"
    freqgroups = _detect_freq_groups(freqs, base.fax.step)
    length(freqgroups) >= 2 || return "the channels form $(length(freqgroups)) band block(s), not at least two"
    return _build_mbd_axes(freqs, freqgroups, base, opts, C)
end

function _build_mbd_axes(
        freqs::AbstractVector, freqgroups::Vector{UnitRange{Int}},
        base, opts::FringeSearch, ::Type{C},
    ) where {C}
    (; fax, tax, rates) = base
    T = real(C)
    Δf = fax.step
    spans = [extrema(view(freqs, b)) for b in freqgroups]
    f_lo = Float64[first(s) for s in spans]
    order = sortperm(f_lo)
    all(k -> spans[order[k]][2] < spans[order[k + 1]][1], 1:(length(order) - 1)) ||
        return "two band blocks overlap in frequency"
    maxbins = maximum(round(Int, (hi - lo) / Δf) + 1 for (lo, hi) in spans)
    # Each internal axis is padded by the factor its own sparsity calls for,
    # at least 4: the in-band axis over the bands' channels, the band-origin
    # axis over the bands.
    band_axis = (; origin = 0.0, step = Δf, n = length(freqgroups) * maxbins, degenerate = false)
    nfb_pad = _fast_fft_size(max(4, _resolve_oversample(opts.oversample, band_axis, length(freqs))) * maxbins)

    # Common band-origin grid spacing Δbc: the approximate GCD of the origin
    # offsets. Real layouts mix origin spacings (VGOS: 64/96/192 MHz within and
    # between band groups) whose common divisor (32 MHz there) is what defines
    # the MBD ambiguity. The tolerance is physical: an off-grid residual ε
    # decoheres the stage-2 band sum by 2π·τ·ε at trial delay τ, so residuals
    # must satisfy 2π·τmax·ε ≤ 0.3 rad across the delay window (the exact
    # matched filter, which uses the true frequencies, then removes even that
    # from the final delay/amp/phase/SNR).
    offs = f_lo .- minimum(f_lo)
    τmax = max(abs(opts.delay_window[1]), abs(opts.delay_window[2]), 1.0e-12)
    tol = 0.3 / (2π * τmax)
    Δbc = _approx_gcd(offs, tol)
    (Δbc > 0 && maximum(abs(o - round(o / Δbc) * Δbc) for o in offs) <= tol) ||
        return "the band origins lie on no common grid within $(tol) Hz"
    bc_bin = [round(Int, o / Δbc) + 1 for o in offs]
    allunique(bc_bin) || return "two band origins fall in one band-origin grid bin"
    origin_axis = (; origin = 0.0, step = Δbc, n = maximum(bc_bin), degenerate = false)
    nbc_pad = _fast_fft_size(max(4, _resolve_oversample(opts.oversample, origin_axis, length(bc_bin))) * maximum(bc_bin))
    # A near-continuum of origin bins means the hierarchy buys nothing (the
    # band-center FFT approaches the full grid).
    nbc_pad <= 65536 || return "the band-origin grid needs $nbc_pad points, over 65536"
    A = T(1.0 / Δbc)

    # SBD rows: window ± (A/2 + one bin) — the peak's SBD may sit half an
    # ambiguity from the true delay, and quad refinement needs a neighbor.
    sbd_all = fftfreq(nfb_pad, T(1.0 / Δf))
    sbd_bin = T(1.0 / (nfb_pad * Δf))
    lo, hi = opts.delay_window
    margin = A / 2 + sbd_bin
    sbd_idx = [k for k in eachindex(sbd_all) if (lo - margin) <= sbd_all[k] <= (hi + margin)]
    isempty(sbd_idx) && return "no single-band delay falls inside the delay window"
    sort!(sbd_idx; by = k -> sbd_all[k])
    sbd_val = T[sbd_all[k] for k in sbd_idx]

    # Rate cols: the window bins plus one value-neighbor each side (for quad).
    ord = sortperm(rates)
    sel = [i for i in eachindex(ord) if _in_window(rates[ord[i]], opts.rate_window, tax.degenerate)]
    isempty(sel) && return "no rate falls inside the rate window"
    i1 = max(first(sel) - 1, 1)
    i2 = min(last(sel) + 1, length(ord))
    rate_idx = ord[i1:i2]
    rate_val = rates[rate_idx]
    rate_scan = collect((first(sel) - i1 + 1):(last(sel) - i1 + 1))

    mbd = collect(fftfreq(nbc_pad, T(1.0 / Δbc)))
    # Plans are pure functions of the padded band/band-center grid sizes (the rate
    # axis reuses the scan's `nt_pad`, which is `length(rates)`) and the compute
    # type `C`, so build them here, once per scan, and share them across tasks
    # (see `_plan_grid`).
    nt_pad = base.nt_pad
    planb = plan_fft(zeros(C, nfb_pad, nt_pad); flags = MEASURE)
    planc = plan_fft(zeros(C, nbc_pad, length(rate_idx)), 1; flags = MEASURE)
    return MBDAxes(
        freqgroups, f_lo, bc_bin, nbc_pad, nfb_pad, A, sbd_bin, A / nbc_pad,
        sbd_idx, sbd_val, mbd, rate_idx, rate_val, rate_scan, planb, planc,
    )
end

# The hierarchical search's per-task buffers: the per-band gridding buffer and
# its transform (`nfb_pad × nt_pad`), the windowed stage-1 outputs
# (SBD row × rate col × band), and the stage-2 input and its transform
# (`nbc_pad × rate col`).
struct MBDScratch{M <: AbstractMatrix, A <: AbstractArray{<:Any, 3}}
    Gb::M
    Db::M
    stage1::A
    Mc::M
    Dc::M
end

function scratch(mx::MBDAxes, ax::SearchAxes, X)
    C = eltype(X)
    nrw = length(mx.rate_idx)
    return MBDScratch(
        similar(X, C, (mx.nfb_pad, ax.nt_pad)), similar(X, C, (mx.nfb_pad, ax.nt_pad)),
        similar(X, C, (length(mx.sbd_idx), nrw, length(mx.freqgroups))),
        similar(X, C, (mx.nbc_pad, nrw)), similar(X, C, (mx.nbc_pad, nrw)),
    )
end

# Stage 2 for one SBD row: scatter the bands onto the Δbc grid and FFT along it
# (dim 1) → the (MBD, rate) plane in `w.Dc`.
function _stage2_plane!(w::MBDScratch, mx::MBDAxes, sj::Int)
    Mc = w.Mc
    fill!(Mc, zero(eltype(Mc)))
    for b in axes(w.stage1, 3), rj in axes(w.stage1, 2)
        Mc[mx.bc_bin[b], rj] += w.stage1[sj, rj, b]
    end
    mul!(w.Dc, mx.planc, Mc)
    return w.Dc
end

# One (MBD row, rate col) value of the stage-2 sum for an arbitrary SBD row —
# the direct nfreqgroup-term sum, matching the FFT's index phase exactly. Used for
# quad refinement along the SBD axis without rebuilding whole planes.
function _stage2_value(w::MBDScratch, mx::MBDAxes, sj::Int, m::Int, rj::Int)
    T = real(eltype(w.stage1))
    acc = zero(eltype(w.stage1))
    ph = -2π * (m - 1) / mx.nbc_pad
    for b in axes(w.stage1, 3)
        acc += w.stage1[sj, rj, b] * cis(T(ph * (mx.bc_bin[b] - 1)))
    end
    return acc
end

# The hierarchical search: per-band FFTs, then an FFT across band origins, with
# the multi-band delay ambiguity resolved on the exact matched filter. Returns
# the same peak tuple as the full-grid `_rough_peak`.
function _rough_peak(
        mx::MBDAxes, w::MBDScratch, X::AbstractMatrix{C}, Wm::AbstractMatrix,
        freqs::AbstractVector, times::AbstractVector, f0::Real, t0::Real,
        ax::SearchAxes, opts::FringeSearch,
    ) where {C}
    T = real(C)
    tax = ax.tax

    # Stage 1: per band, grid + 2-D FFT (in-band delay × rate); keep the windowed
    # (SBD row, rate col) block.
    Wsum = zero(T)
    for bi in eachindex(mx.freqgroups)
        Wsum = _grid!(w.Gb, X, Wm, freqs, times, mx.freqgroups[bi], mx.f_lo[bi], ax.fax, tax, Wsum)
        mul!(w.Db, mx.planb, w.Gb)
        for (rj, l) in zip(axes(w.stage1, 2), mx.rate_idx),
                (sj, k) in zip(axes(w.stage1, 1), mx.sbd_idx)
            w.stage1[sj, rj, bi] = w.Db[k, l]
        end
    end
    Wsum > 0 || return nothing

    # Stage 2: scan the (SBD, MBD, rate) cube for the windowed peak.
    nsbd, nrw = size(w.stage1, 1), size(w.stage1, 2)
    nbc = mx.nbc_pad
    A = mx.ambig
    lo, hi = opts.delay_window
    peak2 = -one(T)
    ps = pm = pr = 0
    half_row = mx.sbd_bin / 2
    for sj in eachindex(mx.sbd_val)
        Dc = _stage2_plane!(w, mx, sj)
        sv = mx.sbd_val[sj]
        for rj in mx.rate_scan, m in axes(Dc, 1)
            a2 = abs2(Dc[m, rj])
            a2 > peak2 || continue
            # Total-delay candidate: the MBD unfolded to the branch nearest this
            # SBD row. A cell is the matched filter at that delay only when the
            # delay lies in this row; where the ambiguity A exceeds the in-band
            # resolution, the nearest branch can sit far down the row's in-band
            # response. Only in-row, in-window delays compete.
            du = mx.mbd[m] + A * round((sv - mx.mbd[m]) / A)
            (abs(du - sv) <= half_row && lo <= du <= hi) || continue
            peak2 = a2
            ps = sj
            pm = m
            pr = rj
        end
    end
    peak2 >= 0 || return nothing
    peak = sqrt(peak2)

    # Refinement. Rebuild the winning plane (the loop reused the buffers), then
    # quad-refine MBD (periodic → wrapped neighbors), rate, and SBD.
    Dc = _stage2_plane!(w, mx, ps)
    mbd_ref = mx.mbd[pm]
    rate_ref = mx.rate_val[pr]
    sbd_ref = mx.sbd_val[ps]
    rate_bin = _rate_bin(ax)
    ym = abs(Dc[_wrap(pm - 1, nbc), pr])
    yp = abs(Dc[_wrap(pm + 1, nbc), pr])
    mbd_ref += _quad_offset(ym, peak, yp) * mx.mbd_bin
    if !tax.degenerate && 1 < pr < nrw
        rate_ref += _quad_offset(abs(Dc[pm, pr - 1]), peak, abs(Dc[pm, pr + 1])) * rate_bin
    end
    if 1 < ps < nsbd
        ym = abs(_stage2_value(w, mx, ps - 1, pm, pr))
        yp = abs(_stage2_value(w, mx, ps + 1, pm, pr))
        sbd_ref += _quad_offset(ym, peak, yp) * mx.sbd_bin
    end

    # Ambiguity arbitration: candidate total delays mbd_ref + k·A near the SBD
    # estimate (within ±1.5 SBD bins, inside the window), decided by the exact
    # matched filter — it sees the true in-band slope, which is what separates
    # the aliases. Usually one candidate (A ≫ sbd_bin); a handful otherwise.
    half = 1.5 * mx.sbd_bin
    kmin = ceil(Int, (max(lo, sbd_ref - half) - mbd_ref) / A)
    kmax = floor(Int, (min(hi, sbd_ref + half) - mbd_ref) / A)
    if kmin > kmax
        kmin = kmax = round(Int, (clamp(sbd_ref, lo, hi) - mbd_ref) / A)
    end
    delay = mbd_ref + kmin * A
    if kmax > kmin
        best = -one(T)
        for k in kmin:kmax
            d = mbd_ref + k * A
            a = abs(_exact_matched_filter(X, freqs, times, f0, t0, d, rate_ref))
            if a > best
                best = a
                delay = d
            end
        end
    end

    # The exact-filter polish then re-centers any residual left by the Δbc-grid
    # quantization and refines the rate off the biased stage-2 grid.
    return (; delay, rate = rate_ref, delay_bin = mx.mbd_bin, rate_bin, Wsum)
end

# ── False-fringe statistics + the delay–rate map extractor ─────────────────────

# Effective number of independent search cells inside the (delay, rate) window.
# The delay resolution is 1/(gridded bandwidth span) = 1/(fax.n·fax.step) and the
# rate resolution 1/(time span), so cells-per-axis = window span / resolution,
# clamped to [1, n gridded samples] (zero-pad `oversample` refines the peak but
# adds no independent cells). A degenerate axis contributes a factor 1.
_search_cells(ax::SearchAxes, opts::FringeSearch) = _search_cells(ax.fax, ax.tax, opts)
_search_cells(freqs::AbstractVector, times::AbstractVector, opts::FringeSearch) =
    _search_cells(_uniform_axis(freqs), _uniform_axis(times), opts)

# Effective independent (delay, rate) cells inside the search window — the
# null-hypothesis trial count behind `fringe_pfa`. Depends only on the axis
# geometry and the windows, not on the FFT plan, so it is cheap to recompute
# from `freqs`/`times` without building a `SearchAxes`.
function _search_cells(fax::_Axis, tax::_Axis, opts::FringeSearch)
    nd = fax.degenerate ? 1.0 :
        clamp((opts.delay_window[2] - opts.delay_window[1]) * fax.n * fax.step, 1.0, Float64(fax.n))
    nr = tax.degenerate ? 1.0 :
        clamp((opts.rate_window[2] - opts.rate_window[1]) * tax.n * tax.step, 1.0, Float64(tax.n))
    return nd * nr
end

"""
    fringe_pfa(snr, ncells) -> Float64

Probability of false alarm of a fringe detection: the probability that pure
noise, searched over `ncells` independent (delay, rate) cells, produces a peak
of at least `snr` (HOPS-style). With `snr` the amplitude over its per-component
σ (`|D| / √Σw` for weights that are inverse variances per real component), a
noise cell exceeds `s` with probability `exp(−s²/2)`, so

    pfa = 1 − (1 − exp(−snr²/2))^ncells

evaluated stably (`≈ ncells·exp(−snr²/2)` when small). See the "Detection
statistics" section of the fringe-fitting manual for the derivation. `pfa ≪ 1` marks a secure
detection; `pfa ≳ 0.01` means the peak is consistent with the noise sidelobe
forest — a likely FALSE fringe. Returns `NaN` for non-finite inputs.
"""
function fringe_pfa(snr::Real, ncells::Real)
    (isfinite(snr) && isfinite(ncells)) || return NaN
    snr <= 0 && return 1.0
    p1 = exp(-float(snr)^2 / 2)                # single-cell exceedance
    p1 >= 1 && return 1.0
    return -expm1(max(ncells, 1.0) * log1p(-p1))
end

"""
    fringe_snr_cut(pfa, ncells) -> Float64

Inverse of [`fringe_pfa`](@ref) in `snr`: the SNR at which a search over
`ncells` independent (delay, rate) cells reaches false-alarm probability `pfa` —
i.e. the effective SNR detection threshold implied by a PFA gate
(`fringe_pfa(fringe_snr_cut(pfa, ncells), ncells) = pfa`). Because the cut only
grows as `√(2 log(ncells/pfa))`, it moves slowly with both arguments: a PFA-gated
acceptance threshold is nearly flat across scans while still self-adjusting to
the search size. Returns `0.0` for `pfa ≥ 1` and `Inf` for `pfa ≤ 0`.
"""
function fringe_snr_cut(pfa::Real, ncells::Real)
    (isfinite(pfa) && isfinite(ncells)) || return NaN
    pfa >= 1 && return 0.0
    pfa <= 0 && return Inf
    p1 = -expm1(log1p(-float(pfa)) / max(ncells, 1.0))   # per-cell exceedance
    return sqrt(-2 * log(p1))
end

DimensionalData.@dim FringeDelay "Fringe delay (s)"
DimensionalData.@dim FringeRate "Fringe rate (Hz)"

"""
    FringeSearchMap

The windowed delay–rate matched-filter surface of one cross baseline, produced
by [`fringe_search_map`](@ref) — the classic false-fringe diagnostic. The
coordinates, map and detection are at the search's compute precision, the real
type of the visibilities. Fields:

- `snr` — `DimArray` of `|D| / noise` over `(FringeDelay, FringeRate)` (s, Hz;
  the in-window grid, ascending), in the same units as the detection's `snr`,
  so the map's peak sits at ≈ `detection.snr`. Its `refdims` name the scan,
  baseline and feed pair.
- `detection` — the refined peak, as the scan's fringe search measures it.
- `ncells` — the false-alarm family of `pfa` (see `fringe_pfa`).
- `pfa` — `fringe_pfa(detection.snr, ncells)`.
"""
struct FringeSearchMap{S, Det}
    snr::S
    detection::Det
    ncells::Float64
    pfa::Float64
end

# Explicit lookups: an empty map would otherwise infer a different lookup type.
_ascending(x) = DimensionalData.Lookups.Sampled(
    x; order = DimensionalData.Lookups.ForwardOrdered(), span = DimensionalData.Lookups.Irregular(),
    sampling = DimensionalData.Lookups.Points(),
)
_snr_map(snr, delays, rates) = DimArray(snr, (FringeDelay(_ascending(delays)), FringeRate(_ascending(rates))); name = :snr)

# The full-grid axes a map is drawn on: the search's own when it runs the full grid.
_map_axes(ax::SearchAxes{<:Any, <:FullGridAxes}, freqs, times, opts) = ax
_map_axes(ax::SearchAxes{T}, freqs, times, opts) where {T} = _search_axes(freqs, times, opts, complex(T), FullGrid())

# The delay–rate map of the weighted plane `(X, Wm)` and its detection, `pfa`
# over `ncells` trials. The map is always the full grid — the complete sidelobe
# and alias structure is the point of the diagnostic — while the detection is
# that of `opts.algorithm`, read off the map's own plane when that is the full
# grid. On a hierarchical axis the full-grid plane costs far more than the search.
function _fringe_map(X, Wm, freqs, times, f0, t0, opts::FringeSearch, ncells::Real)
    T = real(eltype(X))
    _check_plane(X, Wm, freqs, times)
    ax = _search_axes(freqs, times, opts, eltype(X))
    axf = _map_axes(ax, freqs, times, opts)
    ws = FringeWorkspace(X, Wm, X -> scratch(axf.grid, axf, X))
    Wsum = _transform!(ws.scratch, axf.grid, X, Wm, freqs, times, axf)
    Wsum > 0 || return FringeSearchMap(_snr_map(zeros(T, 0, 0), T[], T[]), _invalid_detection(T), ncells, NaN)
    delay_bins = sort(axf.grid.delay_bins; by = k -> axf.delays[k])
    rate_bins = sort(axf.grid.rate_bins; by = l -> axf.rates[l])
    snr = abs.(view(ws.scratch.D, delay_bins, rate_bins)) .* inv(sqrt(Wsum))
    snrmap = _snr_map(snr, axf.delays[delay_bins], axf.rates[rate_bins])
    peak = ax === axf ? _plane_peak(ws.scratch.D, axf.grid, axf, Wsum) :
        _rough_peak(ax.grid, scratch(ax.grid, ax, X), X, Wm, freqs, times, f0, t0, ax, opts)
    det = _polished_detection(ws, peak, freqs, times, f0, t0, ncells)
    return FringeSearchMap(snrmap, det, ncells, fringe_pfa(det.snr, ncells))
end
