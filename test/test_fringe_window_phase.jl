# ── The fringe closure split by spectral window ──────────────────────────────
#
# Each window of a scan searched on its own, then closed together: a delay and
# phase per window beside a band-wide rate, against a source phase per baseline
# and feed pair shared by the windows.

@isdefined(_build_fringe_ps) || include("synthetic_ps.jl")
@isdefined(search_plane) || include("plane_search.jl")

using StableRNGs: StableRNG
using Statistics: mean
using Logging

_scan_window(ms) = map(l -> (; l..., window = XRadio.spectralwindow(ms)), XRadio.ByScan()(ms))
_window_dets(ps) = reduce(vcat, values(mapsets(g -> fit(FringeSearch(), g), groupby(ps, _scan_window))))

function _window_model(; phase_frequency = PerSpectralWindow(), rel_time = nothing)
    rel = isnothing(rel_time) ? (;) :
        (; rel_delay = GainComponent(Delay(); Ti = rel_time, Frequency = PerSpectralWindow(), Feed = ExceptFeed(1)))
    return GainModel(;
        phase = (;
            delay = GainComponent(Delay(); Ti = PerScan(), Frequency = PerSpectralWindow(), Feed = rel_time === nothing ? PerFeed() : SharedFeeds()),
            rel...,
            rate = GainComponent(Rate(); Ti = PerScan(), Feed = SharedFeeds()),
            phase = GainComponent(ConstantTerm(); Ti = PerScan(), Frequency = phase_frequency, Feed = PerFeed()),
        ),
    )
end

# Per-window station delays and phases, the phases across the whole circle and
# changing from scan to scan, and a source phase per (scan, baseline, product)
# that every window shares. With `fixed_xy`, each station's second feed keeps
# one phase offset per window from its first in every scan.
function _window_ps(; nant = 5, nspw = 4, nchan = 16, nscans = 3, noise = 0.2, seed = 7, fixed_xy = false)
    rng = StableRNG(seed)
    chan_bw, spw_sep, ref_freq = 2.0e6, 1.0e8, 230.0e9
    nfeed = 2
    offset = 2π .* rand(rng, nant, nfeed, nspw, nscans) .- π
    fixed_xy && (offset[:, 2, :, :] .= offset[:, 1, :, :] .+ (2π .* rand(rng, nant, nspw) .- π))
    delay = 6.0e-9 .* (rand(rng, nant, nfeed, nspw) .- 0.5)
    bp = zeros(nant, nfeed, nspw * nchan, nscans)
    for a in 1:nant, f in 1:nfeed, b in 1:nspw, c in 1:nchan, s in 1:nscans
        ν = (c - 1 - (nchan - 1) / 2) * chan_bw
        bp[a, f, (b - 1) * nchan + c, s] = offset[a, f, b, s] + 2π * delay[a, f, b] * ν
    end
    ps, truth = _build_fringe_ps(; nant, nspw, nchan, nscans, noise, chan_bw, spw_sep, ref_freq, bandpass = bp, eltype = ComplexF64, seed)
    source = Dict{Tuple{String, Int}, Matrix{Float64}}()
    for ms in values(ps)
        scan = only(unique(collect(ms[:scan_name])))
        ψ = get!(() -> 2π .* rand(rng, size(ms[:visibility], 1), size(ms[:visibility], 3)) .- π, source, (scan, 0))
        vis = copy(parent(ms[:visibility]))
        for p in axes(vis, 1), bl in axes(vis, 3)
            view(vis, p, :, bl, :) .*= cis(ψ[p, bl])
        end
        ms[:visibility] = rebuild(ms[:visibility], vis)
    end
    return ps, truth
end

# The phase of each (scan, baseline, product, window) after `sol`, from the
# window's mean phasor, and the mean over its times of the coherence across
# channels, `|Σv| / Σ|v|`.
function _window_phasors(sol, ps)
    out = Dict{Tuple{String, Int, Int}, Vector{Tuple{Float64, Float64}}}()
    cal = calibrate(sol, ps; flag_bad = false, apply_flags = false)
    for ms in values(cal)
        scan = only(unique(collect(ms[:scan_name])))
        vis = parent(ms[:visibility])
        a1, a2 = collect(ms[:baseline_antenna1_name]), collect(ms[:baseline_antenna2_name])
        for p in axes(vis, 1), bl in axes(vis, 3)
            a1[bl] == a2[bl] && continue
            v = view(vis, p, :, bl, :)
            coherence = mean(abs(sum(c)) / sum(abs, c) for c in eachcol(v))
            push!(get!(out, (scan, p, bl), Tuple{Float64, Float64}[]), (angle(sum(v)), coherence))
        end
    end
    return out
end

# The largest departure of a window's phase from its baseline and product's
# mean over the windows.
_window_spread(phasors) = maximum(values(phasors)) do ws
    φ = first.(ws)
    maximum(abs, rem2pi.(φ .- angle(sum(cis, φ)), RoundNearest))
end

@testset "fringe closure: delay and phase per spectral window" begin
    ps, _ = _window_ps()
    dets = _window_dets(ps)
    @test length(dets) == 3 * 4
    sol = @test_logs min_level = Logging.Warn fit(FringeClosure(; model = _window_model(), gauge = PinAntenna(1)), dets)
    @test sol.info.nscan == 3
    @test isempty(sol.info.flagged_ant)

    # Every window of a baseline and product ends at one phase, the source's,
    # with the window's delay taken out: each window's phasor is coherent.
    phasors = _window_phasors(sol, ps)
    @test _window_spread(phasors) < 0.02
    @test minimum(minimum(last, ws) for ws in values(phasors)) > 0.99

    # Each station's first feed has phases of zero circular mean over a scan's
    # windows.
    ph = only(c for c in sol.components if last(c.path) === :phase).params
    x = parent(ph[Feed = At(1)])
    @test maximum(abs, angle.(sum(cis.(x); dims = dimnum(ph[Feed = At(1)], Frequency)))) < 1.0e-8

    # An inter-feed delay held over the track couples the scans' delays; their
    # phases are still solved scan by scan.
    coupled = fit(FringeClosure(; model = _window_model(; rel_time = GlobalTime()), gauge = PinAntenna(1)), dets)
    @test _window_spread(_window_phasors(coupled, ps)) < 0.02
end

# Each station's gain phase of its second feed against its first at each
# window's center, from the window's summed channel gains, at an integration in
# the middle of each scan: an array over (window, scan, station).
function _window_xy(sol)
    g = sol.geom
    channels = [findall(==(w), g.spw_of_chan) for w in eachindex(g.spw_names)]
    middles = [(i = findall(==(s), g.scan_of_time); i[cld(length(i), 2)]) for s in eachindex(g.scan_names)]
    xy = map(Iterators.product(channels, middles, g.antennas)) do (cs, ti, a)
        gt = gains(sol; Ti = ti)
        center(f) = sum(c -> gt[Frequency = c, Feed = At(f), AntennaName = At(a)], cs)
        angle(center(2) / center(1))
    end
    return xy
end

@testset "fringe closure: a station's inter-feed phase is the same in every scan" begin
    ps, _ = _window_ps(; nscans = 6, fixed_xy = true)
    sol = fit(FringeClosure(; model = _window_model(), gauge = PinAntenna(1)), _window_dets(ps))
    xy = _window_xy(sol)
    @test maximum(abs, rem2pi.(xy .- xy[:, 1:1, :], RoundNearest)) < 0.1
    # Its circular mean over the windows is zero in every scan.
    @test maximum(abs, angle.(sum(cis.(xy); dims = 1))) < 1.0e-6
end

@testset "fringe closure: a phase across the band is rejected" begin
    ps, _ = _window_ps(; nscans = 1)
    @test_throws "source phase absorbs it" fit(
        FringeClosure(; model = _window_model(; phase_frequency = GlobalFrequency()), gauge = PinAntenna(1)), _window_dets(ps),
    )
end

@testset "fringe closure: a window spanning several segments is rejected" begin
    ps, _ = _window_ps(; nscans = 1)
    @test_throws "frequency segments of the component phase.phase" fit(
        FringeClosure(; model = _window_model(; phase_frequency = ChannelBlocks(2)), gauge = PinAntenna(1)),
        fit(FringeSearch(), ps),
    )
end

@testset "fringe closure: a station's window without fringes is flagged there alone" begin
    ps, _ = _window_ps(; nscans = 1)
    for ms in values(ps)
        XRadio.spectralwindow(ms) == "band_2" || continue
        fl = parent(ms[:flag])
        a1, a2 = collect(ms[:baseline_antenna1_name]), collect(ms[:baseline_antenna2_name])
        for bl in eachindex(a1)
            "A3" in (a1[bl], a2[bl]) && (view(fl, :, :, bl, :) .= true)
        end
    end
    sol = fit(FringeClosure(; model = _window_model(), gauge = PinAntenna(1)), _window_dets(ps))
    flagged = unique(zip(sol.info.flagged_ant, sol.info.flagged_window))
    @test sort(flagged) == [("A3", "band_2")]
end

# A band-wide delay per scan and station, beside per-window delays and phases
# that hold over the track: each window's phase moves with the band-wide delay
# at its center frequency.
function _mbd_ps(; nant = 5, nspw = 4, nchan = 16, nscans = 4, noise = 1.0, seed = 11)
    rng = StableRNG(seed)
    chan_bw, spw_sep, ref_freq = 2.0e6, 1.0e8, 230.0e9
    nfeed = 2
    offset = 2π .* rand(rng, nant, nfeed, nspw) .- π
    slope = 2.0e-9 .* (rand(rng, nant, nfeed, nspw) .- 0.5)
    mbd = 4.0e-9 .* (rand(rng, nant, nscans) .- 0.5)
    freqs = [ref_freq + (b - 1) * spw_sep + (c - 1) * chan_bw for c in 1:nchan, b in 1:nspw]
    f0 = sum(freqs) / length(freqs)
    bp = zeros(nant, nfeed, nspw * nchan, nscans)
    for a in 1:nant, f in 1:nfeed, b in 1:nspw, c in 1:nchan, s in 1:nscans
        ν = (c - 1 - (nchan - 1) / 2) * chan_bw
        bp[a, f, (b - 1) * nchan + c, s] = offset[a, f, b] + 2π * slope[a, f, b] * ν + 2π * mbd[a, s] * (freqs[c, b] - f0)
    end
    ps, truth = _build_fringe_ps(; nant, nspw, nchan, nscans, noise, chan_bw, spw_sep, ref_freq, bandpass = bp, eltype = ComplexF64, seed)
    return ps, (; truth..., mbd)
end

_mbd_model(; window_time = GlobalTime()) = GainModel(;
    phase = (;
        mbd = GainComponent(Delay(); Ti = PerScan(), Feed = SharedFeeds()),
        delay = GainComponent(Delay(); Ti = window_time, Frequency = PerSpectralWindow(), Feed = PerFeed()),
        rate = GainComponent(Rate(); Ti = PerScan(), Feed = SharedFeeds()),
        phase = GainComponent(ConstantTerm(); Ti = window_time, Frequency = PerSpectralWindow(), Feed = PerFeed()),
    ),
)

# Each station's band-wide delay against station 1's, as its change from the
# first scan, less the truth's: the model leaves a constant per station free.
function _mbd_error(sol, truth)
    τ = permutedims(parent(only(c for c in sol.components if last(c.path) === :mbd).params)[1, 1, 1, :, :])
    d = (τ .- τ[:, 1:1]) .- (truth.mbd .- truth.mbd[:, 1:1])
    return maximum(abs, d .- d[1:1, :])
end

@testset "fringe closure: window phases held over the track give the multiband delay" begin
    ps, truth = _mbd_ps()
    dets = _window_dets(ps)
    held = fit(FringeClosure(; model = _mbd_model(), gauge = PinAntenna(1)), dets)
    @test _window_spread(_window_phasors(held, ps)) < 0.1
    # Free per scan, the window phases take the phase change across windows,
    # so the band-wide delay is the in-window delays' alone.
    free = fit(FringeClosure(; model = _mbd_model(; window_time = PerScan()), gauge = PinAntenna(1)), dets)
    @test _window_spread(_window_phasors(free, ps)) < 0.1
    @test _mbd_error(held, truth) < 2.0e-11
    @test _mbd_error(held, truth) < _mbd_error(free, truth) / 5
end

@testset "fringe closure: a component the rows see only beside another" begin
    # A band-wide delay per scan beside per-window delays and phases that are
    # free every scan: the rows see only their sum. Each station's first-feed
    # window delays sum to zero over the windows, the band-wide delay carries
    # the rest, and the calibrated data are the same.
    ps, _ = _window_ps()
    dets = _window_dets(ps)
    model = _window_model()
    both = GainModel(; phase = (; mbd = GainComponent(Delay(); Ti = PerScan(), Feed = SharedFeeds()), model.phase...))
    one = fit(FringeClosure(; model, gauge = PinAntenna(1)), dets)
    two = fit(FringeClosure(; model = both, gauge = PinAntenna(1)), dets)
    a, b = _window_phasors(one, ps), _window_phasors(two, ps)
    @test maximum(k -> maximum(abs, rem2pi.(first.(a[k]) .- first.(b[k]), RoundNearest)), keys(a)) < 1.0e-6
    window = only(c for c in two.components if last(c.path) === :delay).params[Feed = At(1)]
    @test maximum(abs, sum(parent(window); dims = dimnum(window, Frequency))) < 1.0e-18
end

@testset "fringe closure: a feed's band-wide delay beside its window delays and phases" begin
    ps, _ = _mbd_ps()
    dets = _window_dets(ps)
    base = _mbd_model()
    model = GainModel(;
        phase = (; base.phase..., rel_delay = GainComponent(Delay(); Ti = PerScan(), Feed = ExceptFeed(1))),
    )
    sol = fit(FringeClosure(; model, gauge = PinAntenna(1)), dets)
    @test _window_spread(_window_phasors(sol, ps)) < 0.1
end

@testset "fringe closure: window phases in single precision" begin
    ps, _ = _mbd_ps()
    dets = _window_dets(ps)
    sol = fit(FringeClosure(; model = _mbd_model(), gauge = PinAntenna(1), closure = Gustavo.Fring.Stationization(eltype = Float32)), dets)
    @test _window_spread(_window_phasors(sol, ps)) < 0.1
end

# ── The per-window readout at the multiband peak ─────────────────────────────

# One scan whose windows carry the same visibilities, each turned by its own
# per-station phase and delay when `misalign`.
function _readout_ps(; misalign, noise, nant = 4, nspw = 4, nchan = 16, seed = 3)
    rng = StableRNG(seed)
    offset = misalign ? 2π .* rand(rng, nant, 2, nspw) .- π : zeros(nant, 2, nspw)
    delay = misalign ? 4.0e-9 .* (rand(rng, nant, 2, nspw) .- 0.5) : zeros(nant, 2, nspw)
    bp = zeros(nant, 2, nspw * nchan, 1)
    for a in 1:nant, f in 1:2, b in 1:nspw, c in 1:nchan
        ν = (c - 1 - (nchan - 1) / 2) * 2.0e6
        bp[a, f, (b - 1) * nchan + c, 1] = offset[a, f, b] + 2π * delay[a, f, b] * ν
    end
    ps, _ = _build_fringe_ps(; nant, nspw, nchan, noise, bandpass = bp, eltype = ComplexF64, seed = 5)
    return ps
end

_readout_search(ps) = only(fit(FringeSearch(), ps))

# The joint SNR over the windows' SNRs added in quadrature, the SNR a coherent
# sum over the windows reaches.
function _coherent_fraction(det)
    quadrature = vec(sqrt.(sum(abs2, det.window_snr; dims = SpectralWindow)))
    return vec(det.snr) ./ quadrature
end

@testset "fringe search: a window read out at the joint peak is its own search" begin
    ps = _readout_ps(; misalign = true, noise = 0.05)
    joint = _readout_search(ps)
    names = lookup(joint, SpectralWindow)
    @test [w.name for w in metadata(joint).windows] == names
    for (k, single) in pairs(mapsets(g -> only(fit(FringeSearch(), g)), groupby(ps, _scan_window)))
        window = SpectralWindow(At(string(k.window)))
        @test metadata(joint).windows[findfirst(==(string(k.window)), names)].f0 ≈ metadata(single).freq_mean
        @test joint.window_delay[window] ≈ single.delay atol = 1.0e-12
        @test maximum(abs, rem2pi.(joint.window_phase[window] .- single.phase, RoundNearest)) < 1.0e-4
        @test joint.window_snr[window] ≈ single.snr rtol = 1.0e-4
    end
    hierarchical = only(fit(FringeSearch(; algorithm = Gustavo.Fring.HierarchicalMBD()), ps))
    @test hierarchical.window_delay ≈ joint.window_delay atol = 1.0e-15
    @test maximum(abs, rem2pi.(hierarchical.window_phase .- joint.window_phase, RoundNearest)) < 1.0e-6
end

@testset "fringe search: aligned windows add coherently at the joint peak" begin
    misaligned = _readout_search(_readout_ps(; misalign = true, noise = 0.05))
    @test minimum(_coherent_fraction(misaligned)) < 0.8
    aligned = _readout_search(_readout_ps(; misalign = false, noise = 0.5))
    @test all(>(0.999), _coherent_fraction(aligned))
    nspw = length(lookup(aligned, SpectralWindow))
    @test vec(aligned.snr) ≈ sqrt(nspw) .* vec(mean(aligned.window_snr; dims = SpectralWindow)) rtol = 1.0e-3
end

@testset "fringe search: a scan of one spectral window keeps the joint detection alone" begin
    det = only(fit(FringeSearch(), _readout_ps(; misalign = false, noise = 0.5, nspw = 1)))
    @test keys(det) == (:delay, :rate, :phase, :amp, :snr, :pfa, :valid)
    @test isnothing(metadata(det).windows)
end

@testset "fringe search: a steered cell reads its windows out at the predicted point" begin
    ps = _readout_ps(; misalign = true, noise = 0.05)
    group = only(values(groupby(ps, XRadio.ByScan())))
    geom = Gustavo.Calibration.DataGeometry(group)
    gc = Gustavo.Fring.GroupCells(group, geom)
    search = FringeSearch()
    res = scan_search(gc, geom, search)
    cell = (AntennaPair(At(("A1", "A2"))), FeedPair(At((1, 1))))
    # Station terms predicting the blind peak for that cell.
    delay, rate = map(1:2) do _
        DimArray(zeros(4, 2), (AntennaName(["A1", "A2", "A3", "A4"]), Feed(1:2)))
    end
    delay[AntennaName(At("A1")), Feed(1)] = res[:delay][cell...]
    rate[AntennaName(At("A1")), Feed(1)] = res[:rate][cell...]
    s = scan_steer(gc, geom, search, (; delay, rate))
    for layer in (:window_delay, :window_amp, :window_snr)
        @test s[layer][cell...] ≈ res[layer][cell...] rtol = 1.0e-6
    end
    @test maximum(abs, rem2pi.(s[:window_phase][cell...] .- res[:window_phase][cell...], RoundNearest)) < 1.0e-6
    @test s[:snr][cell...] ≈ res[:snr][cell...] rtol = 1.0e-6
    # A feed without a prediction leaves every cell it is in unmeasured.
    delay[AntennaName(At("A4")), Feed(2)] = NaN
    unpredicted = scan_steer(gc, geom, search, (; delay, rate))
    a4 = [(p, f) for p in lookup(unpredicted, AntennaPair), f in lookup(unpredicted, FeedPair) if (p[1] == "A4" && f[1] == 2) || (p[2] == "A4" && f[2] == 2)]
    @test !isempty(a4)
    @test all(c -> !unpredicted[:valid][AntennaPair(At(c[1])), FeedPair(At(c[2]))], a4)
    @test all(c -> all(isnan, unpredicted[:window_snr][AntennaPair(At(c[1])), FeedPair(At(c[2]))]), a4)
    @test count(unpredicted[:valid]) == length(unpredicted[:valid]) - length(a4)
end

# ── The closure from windows read out at the multiband peak ──────────────────

# Aligned windows under a band-wide delay per station and scan, turning the
# phase by several turns across the band.
function _weak_ps(; noise, nant = 4, nspw = 4, nchan = 16, nscans = 3, seed = 13)
    rng = StableRNG(seed)
    chan_bw, spw_sep, ref_freq = 2.0e6, 1.0e8, 230.0e9
    mbd = 2.0e-8 .* (rand(rng, nant, nscans) .- 0.5)
    freqs = [ref_freq + (b - 1) * spw_sep + (c - 1) * chan_bw for c in 1:nchan, b in 1:nspw]
    f0 = sum(freqs) / length(freqs)
    bp = zeros(nant, 2, nspw * nchan, nscans)
    for a in 1:nant, f in 1:2, b in 1:nspw, c in 1:nchan, s in 1:nscans
        bp[a, f, (b - 1) * nchan + c, s] = 2π * mbd[a, s] * (freqs[c, b] - f0)
    end
    ps, truth = _build_fringe_ps(; nant, nspw, nchan, nscans, noise, chan_bw, spw_sep, ref_freq, bandpass = bp, eltype = ComplexF64, seed)
    return ps, (; truth..., mbd)
end

_detected_fraction(dets) = mean(d -> mean(<=(1.0e-4), parent(d.pfa)), dets)

@testset "fringe closure: windows too weak alone enter at the multiband peak" begin
    ps, truth = _weak_ps(; noise = 12.0)
    readout = fit(FringeSearch(), ps)
    windows = _window_dets(ps)
    @test _detected_fraction(windows) < 0.1
    @test _detected_fraction(readout) > 0.95
    closure = FringeClosure(; model = _mbd_model(), gauge = PinAntenna(1))
    joint = fit(closure, readout)
    @test isempty(joint.info.flagged_ant)
    @test _mbd_error(joint, truth) < 5.0e-10
    alone = with_logger(NullLogger()) do
        fit(closure, windows)
    end
    @test !isempty(alone.info.flagged_ant)
end

@testset "fringe closure: a model unsplit in frequency reads the joint peak" begin
    ps, _ = _weak_ps(; noise = 1.0)
    dets = fit(FringeSearch(), ps)
    @test all(d -> haskey(d, :window_delay), dets)
    joint_only = map(dets) do d
        DimensionalData.rebuild(d[(:delay, :rate, :phase, :amp, :snr, :pfa, :valid)]; metadata = merge(metadata(d), (; windows = nothing)))
    end
    closure = FringeClosure(; model = default_fringe_model(), gauge = PinAntenna(1))
    @test fit(closure, dets).components == fit(closure, joint_only).components
end
