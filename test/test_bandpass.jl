# ── Bandpass ──────────────────────────────────────────────────────────────────
#
# - The bandpass fit after the fringe fit solves only its own
#   per-channel blocks, and θ is bit-deterministic across group concurrency (the
#   per-scan accumulator contributions fold in group-index order).
# - A bandpass solution is portable: `calibrate!` applies it same-set
#   (index-aligned) and cross-set (station-name-mapped, channel-layout-validated,
#   time-constant only).

@isdefined(_build_fringe_ps) || include("synthetic_ps.jl")

_bpc(freq; prior = CAL.IIDPrior(10.0), Ti = CAL.GlobalTime()) =
    CAL.GainComponent(CAL.ConstantTerm(); Ti, Frequency = freq, Feed = CAL.PerFeed(), prior)
_bpmodel(; phase = CAL.IIDPrior(10.0), amp = CAL.IIDPrior(10.0), freq = CAL.ChannelBlocks(1)) = GainModel(;
    phase = (; bandpass = _bpc(freq; prior = phase)), logamp = (; bandpass = _bpc(freq; prior = amp)),
)

# The parameters of the one component of `sol` under `path` (`:phase, :bandpass`).
_bp_params(sol, path...) = only(sol[path...].components).params

# The bandpass solution's own components, reached by the names its model gives them.
_bp_phase(sol) = _bp_params(sol, :phase, :bandpass)
_bp_amp(sol) = _bp_params(sol, :logamp, :bandpass)

# The components of one grouped (station-specific) component as blocks: each
# group's stations, by index into the geometry's, and its parameters.
_bp_antenna_blocks(sol, path...) = [
    (; antennas = [findfirst(==(s), sol.geom.antennas) for s in lookup(c.params, AntennaName)], θ = parent(c.params))
        for c in sol[path...].components
]

# A bandpass leaf's values over `(Frequency, Feed, Ti, AntennaName)`, its unit `:param`
# axis dropped.
_by_channel(p) = permutedims(dropdims(parent(p); dims = 1), (2, 1, 3, 4))

@testset "Bandpass" begin
    nant, nspw, nchan = 4, 2, 8
    rng = MersenneTwister(11)
    nglob = nspw * nchan
    bp_true = 0.5 .* randn(rng, nant, 2, nglob)
    abp_true = 0.2 .* randn(rng, nant, 2, nglob)
    ps, _ = _build_fringe_ps(;
        nant, nspw, nchan, bandpass = bp_true, amp_bandpass = abp_true,
    )
    fm = default_fringe_model()

    fr_n, bp_n = _fit_chain(
        (FringeClosure(; model = fm, gauge = PinAntenna(1)), Bandpass(; model = _bandpass_model(), gauge = PinAntenna(1))),
        ps; exec = ExecutionConfig(),
    )

    @testset "the bandpass solver solves only its own components" begin
        @test length(fr_n.components) == 3
        @test any(!=(0), _bp_phase(bp_n))
        @test any(!=(0), _bp_amp(bp_n))
        @test [c.path for c in bp_n.components] == [(:phase, :bandpass), (:logamp, :bandpass)]
        @test bp_n.info.nscans == length(XRadio.groupby(ps, XRadio.ByScan()))
        @test bp_n.info.t_pass > 0
    end

    @testset "the fold is deterministic across ntasks" begin
        sols4 = _fit_chain(
            (FringeClosure(; model = fm, gauge = PinAntenna(1)), Bandpass(; model = _bandpass_model(), gauge = PinAntenna(1))),
            ps; exec = ExecutionConfig(),
        )
        @test [c for s in sols4 for c in s.components] == vcat(fr_n.components, bp_n.components)
    end

    @testset "fits run in any order" begin
        # Adhoc solves for a fringe-corrected residual, but that is an
        # assumption of its own solve kernel, not a checked precondition: fit
        # before the fringe fit, it fits the UNCORRECTED residual instead and
        # completes without error — a quietly worse fit, not a rejection.
        solts = _fit_chain((Adhoc(; gauge = PinAntenna(1)), FringeClosure(; model = fm, gauge = PinAntenna(1))), ps)
        @test all(s -> s isa CAL.CalibrationSolution, solts)
        # Bandpass's model is self-contained, so bandpass-before-fringe is legal.
        solbf = _fit_chain((Bandpass(; model = _bandpass_model(), gauge = PinAntenna(1)), FringeClosure(; model = fm, gauge = PinAntenna(1))), ps)
        @test all(s -> s isa CAL.CalibrationSolution, solbf)
    end

    @testset "the leaf holds one frequency segment per channel" begin
        @test size(_bp_phase(bp_n)) == (1, 2, nglob, 1, nant)
        @test collect(lookup(_bp_phase(bp_n), AntennaName)) == bp_n.geom.antennas
    end

    @testset "source terms integrated out" begin
        data = _precal(fr_n, ps)
        power = source_power([source_power_statistics(g) for g in values(XRadio.groupby(data, XRadio.ByScan()))])
        strategy = MarginalizeSource()
        # At this signal-to-noise the prior barely matters, even with the power
        # five times too small: the fit is the profiled one's. The prior is on
        # the source at the gains' level, so it does not pull the amplitudes.
        for scale in (1, 0.2)
            scaled = Dict(k => scale .* v for (k, v) in power)
            bp_m = fit(Bandpass(; model = _bandpass_model(), gauge = PinAntenna(1), source = ConstantSource(scaled), strategy), data)
            @test maximum(abs, _bp_phase(bp_m) .- _bp_phase(bp_n)) < 1.0e-3
            @test maximum(abs, _bp_amp(bp_m) .- _bp_amp(bp_n)) < 1.0e-2
        end
        other = ConstantSource(Dict("OTHER" => only(values(power))))
        @test_throws "no entry for source" fit(Bandpass(; model = _bandpass_model(), gauge = PinAntenna(1), source = other, strategy), data)
        # At their maximum a posteriori under the prior, too.
        bp_map = fit(Bandpass(; model = _bandpass_model(), gauge = PinAntenna(1), source = ConstantSource(power), strategy = MAPSource()), data)
        @test maximum(abs, _bp_phase(bp_map) .- _bp_phase(bp_n)) < 1.0e-3
        @test maximum(abs, _bp_amp(bp_map) .- _bp_amp(bp_n)) < 1.0e-2
        @test_throws "MarginalizeSource without a prior on the source terms is not implemented" Bandpass(; model = _bandpass_model(), strategy)
    end

    @testset "path selection" begin
        bpp = bp_n[:phase, :bandpass]
        @test [c.path for c in bpp.components] == [(:phase, :bandpass)]
        @test _bp_phase(bpp) == _bp_phase(bp_n)
        @test bpp.geom.antennas == bp_n.geom.antennas
        # A solution with no bandpass component refuses the selection.
        sol_f = _fringe_fit(ps, FringeClosure(; model = fm, gauge = PinAntenna(1)))
        @test_throws ArgumentError sol_f[:phase, :bandpass]
        @test_throws "holds no component under phase.bandpass" sol_f[:phase, :bandpass]
    end

    @testset "portable calibrate!: same-set + cross-set by antenna name" begin
        bps = bp_n
        correct(sol, ps) = collect(values(calibrate!(sol, deepcopy(ps); flag_bad = false, apply_flags = false)))
        # `ms` with the gains `g[c, t, antenna, feed]` divided out, stations by
        # position in the solution's antenna names.
        function divided(ms, g; tconst = false)
            V = DimensionalData.modify(Array, ms[:visibility])
            W = DimensionalData.modify(Array, ms[:weight])
            index = Dict(n => i for (i, n) in pairs(bps.geom.antennas))
            feeds = Gustavo.feed_pairs(ms)
            for (bi, (na, nb)) in pairs(collect(XRadio.baselines(ms))), p in axes(feeds, 1)
                a, b = index[String(na)], index[String(nb)]
                fa, fb = feeds[p, bi]
                Vp = Gustavo._cell_plane(V, bi, p); Wp = Gustavo._cell_plane(W, bi, p)
                for t in axes(Vp, 2), c in axes(Vp, 1)
                    tg = tconst ? 1 : t
                    den = g[c, tg, a, fa] * conj(g[c, tg, b, fb])
                    (isfinite(den) && abs2(den) > 0) || continue
                    Vp[c, t] /= den
                    Wp[c, t] *= abs2(den)
                end
            end
            return V, W
        end

        # Same set (identical geometry): index-aligned division.
        for (ms, out) in zip(values(ps), correct(bps, ps))
            win = CAL.GeometryWindow(bps.geom, ms)
            V, W = divided(ms, parent(gains(bps, win)))
            @test isequal(parent(out[:visibility]), parent(V)) && isequal(parent(out[:weight]), parent(W))
        end

        # Cross-set: a different track (fewer times) with a station subset —
        # the time-constant bandpass ports, stations matched by name.
        uvsub, _ = _build_fringe_ps(; nant = 3, nspw, nchan, ntime = 5)
        @test CAL.DataGeometry(uvsub).times != bps.geom.times
        for (ms, out) in zip(values(uvsub), correct(bps, uvsub))
            chan = CAL.GeometryWindow(bps.geom, ms).chan_idx
            V, W = divided(ms, parent(gains(bps, CAL.GeometryWindow(bps.geom, chan, 1:1))); tconst = true)
            @test isequal(parent(out[:visibility]), parent(V)) && isequal(parent(out[:weight]), parent(W))
        end

        # A station the solution never saw is named in a warning.
        uvbig, _ = _build_fringe_ps(; nant = 5, nspw, nchan, ntime = 5)
        @test_logs (:warn, r"A5") match_mode = :any correct(bps, uvbig)

        # A time-VARYING solution ports the same way: `fr_n`'s fringe terms are
        # per scan, and `uvsub` is the same scan sampled over fewer APs, so every
        # target sample places in the scan it belongs to.
        @test all(ms -> ms isa XRadio.MeasurementSet, correct(fr_n, uvsub))

        # A bandpass segments the solve's channels: a set holding some of them
        # takes their segments, matched by frequency…
        uvnc, _ = _build_fringe_ps(; nant = 3, nspw, nchan = 4, ntime = 5)
        for (ms, out) in zip(values(uvnc), correct(bps, uvnc))
            chan = CAL.GeometryWindow(bps.geom, ms).chan_idx
            V, W = divided(ms, parent(gains(bps, CAL.GeometryWindow(bps.geom, chan, 1:1))); tconst = true)
            @test isequal(parent(out[:visibility]), parent(V)) && isequal(parent(out[:weight]), parent(W))
        end
        # …while wider channels on the same centers, or channels between the
        # solve's, cross a solve channel's edge…
        uvwide, _ = _build_fringe_ps(; nant = 3, nspw, nchan = 4, ntime = 5, chan_bw = 4.0e6)
        @test_throws "extends beyond the solution's" correct(bps, uvwide)
        uvoff, _ = _build_fringe_ps(; nant = 3, nspw, nchan, ntime = 5, ref_freq = 230.0e9 + 1.0e6)
        @test_throws "extends beyond the solution's" correct(bps, uvoff)
        # …and a scan the solve never saw is refused, not served by a neighbour.
        uv2, _ = _build_fringe_ps(; nant = 3, nspw, nchan, ntime = 5, nscans = 2)
        @test_throws "is not in the solution" correct(fr_n, uv2)
        # Stations are matched by name; a solution sharing none is refused.
        g = bps.geom
        others = ["Q$i" for i in eachindex(g.antennas)]
        strangers = CAL.CalibrationSolution(
            CAL.DataGeometry(
                g.times, g.scan_of_time, g.channel_freqs, g.spw_of_chan, g.channel_widths, g.t0, g.f0,
                g.scan_names, g.spw_names, others, g.nfeed,
            ),
            [
                CAL.ComponentFit(c.path, c.component, DimArray(parent(c.params), (dims(c.params)[1:4]..., AntennaName(others))))
                    for c in bps.components
            ],
            bps.info,
        )
        @test_throws "shares no antenna with this data" correct(strangers, uvsub)
    end

end

@testset "Bandpass: a prior on both observables, broken at its segments" begin
    nant, nspw, nchan = 4, 2, 8
    rng = MersenneTwister(11)
    nglob = nspw * nchan
    ps, _ = _build_fringe_ps(;
        nant, nspw, nchan, antenna_gains = false,
        bandpass = 0.5 .* randn(rng, nant, 2, nglob), amp_bandpass = 0.2 .* randn(rng, nant, 2, nglob),
    )
    # One (feed, station) phase track over the solve's channels.
    phase_track(sol, a, f) = _by_channel(_bp_phase(sol))[:, f, 1, a]
    curvature(trk) = maximum(abs, diff(diff(CAL.unwrap_phase_track(trk))))
    run(model) = fit(Bandpass(; model, gauge = PinAntenna(1)), ps)

    # A stiff second-order walk on the PHASE leaves only its null space — a
    # straight line in frequency within each spectral window, each with its own
    # level and slope.
    # σ per channel converted to rad/Hz^(3/2): an order-2 walk's second difference
    # over an even step h has variance (2/3)σ²h³.
    # The start is weak: 10 rad, and 10 rad over a spectral window's 16 MHz.
    start = MvNormal(zeros(2), Diagonal([10.0^2, (10.0 / 16.0e6)^2]))
    per_channel(σ) = CAL.RandomWalkPrior(; order = 2, σ = σ * sqrt(3 / (2 * 2.0e6^3)), init = start)
    stiff = per_channel(1.0e-6)
    sol_stiff = run(_bpmodel(; phase = stiff, amp = per_channel(0.01)))
    sol_free = run(_bpmodel())
    spws = [((s - 1) * nchan + 1):(s * nchan) for s in 1:nspw]
    for a in 1:nant, f in 1:2, cs in spws
        @test curvature(phase_track(sol_stiff, a, f)[cs]) < 1.0e-3
    end
    # ...the free fit is genuinely rougher, so the flatness above is the prior
    # acting rather than a featureless track...
    @test maximum(curvature(phase_track(sol_free, a, f)[cs]) for a in 2:nant, f in 1:2, cs in spws) > 0.1
    # ...and the spectral windows are separate pieces: across the boundary the
    # track is not one line.
    @test maximum(curvature(phase_track(sol_stiff, a, f)) for a in 2:nant, f in 1:2) > 0.1
    # A chain's segment is the unit its prior runs along, so one straddling two
    # windows is refused.
    @test_throws "straddles a spectral-window boundary" run(_bpmodel(; phase = stiff, freq = CAL.FreqGroups([1:4, 5:12, 13:16])))

    # Stations differing only in prior share the layout; each fits under its own.
    # The pin reports every station relative to the reference, so the reference
    # takes the stiff prior too.
    stiff_phase = (; bandpass = _bpc(CAL.ChannelBlocks(1); prior = stiff))
    mixed = with_antenna(with_antenna(_bpmodel(), "A1"; phase = stiff_phase), "A3"; phase = stiff_phase)
    sol_mixed = run(mixed)
    @test size(_bp_phase(sol_mixed)) == size(_bp_phase(sol_free))
    pri = sol_mixed.info.phase_priors
    @test all(==(stiff), pri[[1, 3], :, :]) && all(p -> p isa CAL.IIDPrior, pri[[2, 4], :, :])
    for f in 1:2, cs in spws
        @test curvature(phase_track(sol_mixed, 3, f)[cs]) < 1.0e-3
    end
    @test maximum(curvature(phase_track(sol_mixed, a, f)[cs]) for a in (2, 4), f in 1:2, cs in spws) > 0.1

end

@testset "Bandpass: model vetting" begin
    nant, nspw, nchan = 4, 2, 8
    rng = MersenneTwister(11)
    nglob = nspw * nchan
    bp_true = 0.5 .* randn(rng, nant, 2, nglob)
    abp_true = 0.2 .* randn(rng, nant, 2, nglob)
    ps, _ = _build_fringe_ps(;
        nant, nspw, nchan, bandpass = bp_true, amp_bandpass = abp_true,
    )

    @testset "compile-time model vetting (can_fit / validate_model)" begin
        phase_only = GainModel(; phase = _bandpass_model().phase)
        # An empty tree compiles no component at all, so the solver would
        # accumulate every scan and write nowhere — rejected at compile time,
        # before any data is read.
        @test_throws ArgumentError fit(Bandpass(; model = GainModel(), gauge = PinAntenna(1)), ps)
        @test_throws "fits nothing" fit(Bandpass(; model = GainModel(), gauge = PinAntenna(1)), ps)
        @test fit(Bandpass(; model = phase_only, gauge = PinAntenna(1)), ps) isa CAL.CalibrationSolution
        # The two observables may segment frequency differently.
        mixed = GainModel(;
            phase = (; bandpass = _bpc(CAL.ChannelBlocks(1))),
            logamp = (; bandpass = _bpc(CAL.ChannelBlocks(2))),
        )
        @test Gustavo.solver_model(Bandpass(; model = mixed, gauge = PinAntenna(1)), nothing) isa CAL.GainModel
        pair(; kw...) = Gustavo.solver_model(Bandpass(; model = GainModel(; phase = (; kw...)), gauge = PinAntenna(1)), nothing)
        # Every fitted component takes a prior, and `can_fit` rejects one
        # without, naming the component.
        @test_throws "cannot fit the component" pair(; bandpass = _bpc(CAL.ChannelBlocks(1); prior = nothing))
        @test_throws "prior = <an IIDPrior" pair(; bandpass = _bpc(CAL.ChannelBlocks(1); prior = nothing))
        # A state-space prior along frequency needs a proper start.
        @test_throws "cannot fit the component" pair(;
            bandpass = _bpc(CAL.ChannelBlocks(1); prior = CAL.RandomWalkPrior(; σ = 0.1)),
        )
        @test pair(;
            bandpass = _bpc(CAL.ChannelBlocks(1); prior = CAL.RandomWalkPrior(; σ = 0.1, init = Normal(0.0, 0.3))),
        ) isa CAL.GainModel
        # Any term fits under a prior: a shape beside a level and a delay.
        ou = CAL.OUPrior(; scale = 1.0e7, σ = 0.1)
        shape = _bpc(CAL.ChannelBlocks(1); prior = ou)
        level = _bpc(CAL.PerSpectralWindow())
        delay = CAL.GainComponent(CAL.Delay(); Ti = CAL.GlobalTime(), Feed = CAL.PerFeed(), prior = CAL.IIDPrior(1.0e-9))
        @test pair(; level, delay, shape) isa CAL.GainModel
        @test pair(; delay) isa CAL.GainModel
        @test_throws "cannot fit the component" pair(;
            shape, delay = CAL.GainComponent(CAL.Delay(); Ti = CAL.GlobalTime(), Feed = CAL.PerFeed()),
        )
        # At most one component per observable takes a prior along frequency.
        @test_throws "at most one takes one" pair(; shape, again = _bpc(CAL.ChannelBlocks(2); prior = ou))
        # An `antennas` entry is vetted like the base, with the can_fit error
        # naming the station whose entry carries the unfittable component.
        bad_entry = with_antenna(
            _bandpass_model(), "A1";
            phase = (; bandpass = _bpc(CAL.ChannelBlocks(1); prior = nothing)),
        )
        @test_throws "antenna :A1 entry" Gustavo.solver_model(
            Bandpass(; model = bad_entry, gauge = PinAntenna(1)), nothing,
        )

        # The joint solve loops over the layout's station blocks, so it takes a
        # model that differs across stations.
        @test Gustavo.supports_antenna_heterogeneity(Bandpass(; model = _bandpass_model(), gauge = PinAntenna(1)))
        het = with_antenna(
            _bandpass_model(), "A1";
            phase = (; bandpass = _bpc(CAL.ChannelBlocks(2))),
            logamp = (; bandpass = _bpc(CAL.ChannelBlocks(2))),
        )
        @test Gustavo.solver_model(Bandpass(; model = het, gauge = PinAntenna(1)), nothing) isa CAL.GainModel
        @test fit(Bandpass(; model = het, gauge = PinAntenna(1)), ps) isa CAL.CalibrationSolution
    end

    @testset "observables are located by name, not plan-list position" begin
        anames = ["A1", "A2", "A3"]
        geom = CAL.DataGeometry(;
            nfeed = 2,
            times = [0.0, 1.0], scan_of_time = [1, 1],
            channel_freqs = collect(1.0e9 .+ (0:3) .* 1.0e6), spw_of_chan = ones(Int, 4),
            scan_names = ["No001"], spw_names = ["A"],
        )
        _setup(layout) = (;
            layout,
            paths = (;
                phase = FP._bandpass_paths(layout.plantree, :phase),
                logamp = FP._bandpass_paths(layout.plantree, :logamp),
            ),
        )

        lu = CAL.plan_parameters(_bandpass_model(), anames, geom)
        @test FP._bandpass_paths(lu.plantree, :phase) == (; fitted = [(:phase, :bandpass)], chained = nothing)
        @test only(only(FP._bandpass_components(_setup(lu), zeros(lu.nθ), :phase))).antennas == 1:3

        # The path is a NAME descent, so it reaches a component the user nested
        # under names of their own.
        nested = CAL.GainModel(
            phase = (; inst = (; bp = _bpc(CAL.ChannelBlocks(1)))),
        )
        @test FP._bandpass_paths(CAL.plan_parameters(nested, anames, geom).plantree, :phase).fitted ==
            [(:phase, :inst, :bp)]

        # The chained component is the one with a prior along frequency,
        # whatever the names and their order.
        ou = CAL.OUPrior(; scale = 1.0e7, σ = 0.1)
        leveled = CAL.GainModel(
            phase = (; spw = _bpc(CAL.PerSpectralWindow()), chan = (; c = _bpc(CAL.ChannelBlocks(1); prior = ou))),
        )
        ll = CAL.plan_parameters(leveled, anames, geom)
        @test FP._bandpass_paths(ll.plantree, :phase) ==
            (; fitted = [(:phase, :spw), (:phase, :chan, :c)], chained = (:phase, :chan, :c))
        delayed = CAL.GainModel(
            phase = (;
                τ = CAL.GainComponent(CAL.Delay(); Ti = CAL.GlobalTime(), Feed = CAL.PerFeed(), prior = CAL.IIDPrior(1.0e-9)),
                chan = (; c = _bpc(CAL.ChannelBlocks(1); prior = ou)),
            ),
        )
        @test FP._bandpass_paths(CAL.plan_parameters(delayed, anames, geom).plantree, :phase) ==
            (; fitted = [(:phase, :τ), (:phase, :chan, :c)], chained = (:phase, :chan, :c))
        @test only(first(FP._bandpass_components(_setup(ll), zeros(ll.nθ), :phase))).plan.fseg isa CAL.PerSpectralWindow

        # A model differing across stations puts one plan per signature group on
        # the flat `plans` list, so its positions no longer name the two
        # observables — the blocks still resolve, one per signature group.
        mh = with_antenna(
            _bandpass_model(), "A1";
            phase = (; bandpass = _bpc(CAL.ChannelBlocks(2))),
            logamp = (; bandpass = _bpc(CAL.ChannelBlocks(2))),
        )
        lh = CAL.plan_parameters(mh, anames, geom)
        @test lh.nphase == 2 && length(lh.plans) == 4
        for group in (:phase, :logamp)
            @test [b.antennas for b in only(FP._bandpass_components(_setup(lh), zeros(lh.nθ), group))] ==
                [[1], [2, 3]]
        end

        # An observable the model omits resolves to no path and no components.
        lp = CAL.plan_parameters(
            CAL.GainModel(; phase = _bandpass_model().phase), anames, geom,
        )
        @test FP._bandpass_paths(lp.plantree, :logamp) == (; fitted = Tuple[], chained = nothing)
        @test isempty(FP._bandpass_components(_setup(lp), zeros(lp.nθ), :logamp))
    end

end

# ── Per-track outcome reporting and phase branches ───────────────────────────
#
# θ records an unfitted bandpass track as unit gain and a starved one as a
# constant, neither distinguishable there from a genuinely flat response. These
# cover the record that makes the difference visible, and the choice of a phase
# track's 2π branches under a prior.

# The curvature of `½Σ w·(x − y)²` with the weighted mean of `x − y` profiled
# out: the joint solve's source term absorbs one constant over a chain, so its
# data see a track only up to that constant.
_blind_to_constant(w) = FP.sparse(Diagonal(w) .- w * w' ./ sum(w))

# One track fit the way the joint solve fits each of its chains: the prior's
# hyperparameters by type-II MAP on the observations `y` (weights `w`), for a
# phase the branches chosen, and the MAP of the chain's posterior system, which
# for this quadratic likelihood is one solve. Each sample is its own station
# gain, seen by the data up to the track's constant.
function _fit_one_track(y, w, x, pieces, prior; phase = false, flat_span = 0.01)
    n = length(y)
    known = isfinite.(y) .& (w .> 0)
    t = (; gains = collect(1:n), x, pieces, constants = ones(Int, length(pieces)), prior)
    yk, wk = ifelse.(known, y, NaN), ifelse.(known, w, 0.0)
    values = fill(NaN, n)
    if any(known)
        resolved = FP._seed_prior(t, yk, wk; phase)
        x0 = ifelse.(known, y, 0.0)
        phase && FP._choose_branches!(x0, t, resolved, yk, wk, known)
        H = _blind_to_constant(wk)
        sys = FP._posterior_system(H, H * x0, FP.sparse(1.0FP.I, n, n), zeros(n), [t], x)
        K, h, _ = FP._reduce!(sys, FP._assemble!(sys.layout, [resolved]), 0.0)
        z = FP._factor(K, sys.key) \ h
        values[known] .= z[1:n][known]
    else
        resolved = prior
    end
    status = [FP._band_track_status(values[p], flat_span) for p in pieces]
    return (; values, status, prior = resolved)
end

@testset "Bandpass: a station gain takes the branch nearest the fitted track" begin
    n = 128
    pieces = [1:n]
    x = collect(range(8.6e10, 8.6e10 + 6.4e7; length = n))
    # A weak start: 10 rad, and 100 rad over the band.
    init = MvNormal(zeros(2), Diagonal([10.0^2, (100 / 6.4e7)^2]))
    prior = CAL.RandomWalkPrior(; order = 2, σ = 0.01 * sqrt(3 / (2 * (x[2] - x[1])^3)), init)
    known = trues(n)
    t = (; gains = collect(1:n), x, pieces, constants = [1], prior)

    # A stiff track; gain k barely measured, its value 0.2 off the track and its
    # estimate π + 0.1 from the track, so the estimate's most probable branch is
    # one turn below it while the value already sits on the track's branch.
    track = collect(0.02 .* (1:n))
    k = 70
    φ = copy(track)
    φ[k] += 0.2
    y = copy(φ)
    y[k] = φ[k] + π - 0.1
    w = fill(1.0e4, n)
    w[k] = 0.3
    @test all(iszero, FP._choose_branches!(φ, t, prior, y, w, known))
    @test φ[k] == track[k] + 0.2

    # A well-measured track left wrapped is unwrapped onto the fitted track.
    steep = collect(0.5 .* (1:n))
    wrapped = rem2pi.(steep, RoundNearest)
    φ = copy(wrapped)
    FP._choose_branches!(φ, t, prior, wrapped, fill(1.0e4, n), known)
    @test φ .- φ[1] ≈ steep .- steep[1]
end

@testset "Bandpass: per-piece outcome codes" begin
    nband, nchan = 4, 32
    pieces = [((b - 1) * nchan + 1):(b * nchan) for b in 1:nband]
    x = collect(range(8.6e10, 8.6e10 + 1.28e8; length = nband * nchan))
    prior = CAL.OUPrior(; scale = LogNormal(log(1.6e7), 1.0), σ = LogNormal(log(0.3), 1.0))
    fit(y, w; kw...) = _fit_one_track(y, w, x, pieces, prior; phase = true, kw...)

    # A clean, structured track: every piece solved.
    smooth = 0.3 .* sin.(range(0, 6π; length = nband * nchan))
    w = fill(1.0e4, nband * nchan)
    f = fit(smooth, w)
    @test all(==(FP.TrackSolved), f.status)
    # The resolved prior: hyperpriors become the fitted values.
    @test CAL.is_fixed_hyper(f.prior.scale) && CAL.is_fixed_hyper(f.prior.σ)

    # A piece with no usable channel estimates nothing and says so.
    gappy = copy(smooth)
    wg = copy(w)
    gappy[1:nchan] .= NaN
    wg[1:nchan] .= 0
    f = fit(gappy, wg)
    @test f.status[1] == FP.TrackNoData
    @test all(isnan, f.values[1:nchan])

    # A constant piece is fit, but carries no shape — reported as flat rather
    # than passed off as a measured response.
    @test all(==(FP.TrackFlat), fit(fill(0.2, nband * nchan), w).status)
    # What counts as flat is the smoother's `flat_span`.
    @test all(==(FP.TrackFlat), fit(smooth, w; flat_span = 1.0).status)

    # A track with no data keeps the prior it was given.
    @test fit(fill(NaN, nband * nchan), w).prior === prior
end

@testset "Bandpass: a phase track's branches at low SNR" begin
    # A smooth track under a second-order random walk with 0.9 rad of phase noise
    # per channel: stepping from channel to channel slips 2π on most tracks, while
    # choosing every channel's branch under the prior recovers them.
    rng = MersenneTwister(1017)
    n, σn, sq = 64, 0.9, 0.02
    x = collect(1.0:n)
    # A weak start: 10 rad, and 1 rad per channel.
    prior = CAL.RandomWalkPrior(; order = 2, σ = sq / sqrt(2 / 3), init = MvNormal(zeros(2), Diagonal([10.0^2, 1.0^2])))
    w = fill(1 / σn^2, n)
    function slipped(track, truth)
        e = rem2pi.(track .- truth, RoundNearest)
        return maximum(abs, rem2pi.(e .- angle(sum(cis, e)), RoundNearest)) > π / 2
    end
    nwalk = nfilter = 0
    for _ in 1:20
        truth = cumsum(cumsum(sq .* randn(rng, n))) .+ 0.4 * (2rand(rng) - 1) .* x
        θ = rem2pi.(truth .+ σn .* randn(rng, n), RoundNearest)
        nwalk += slipped(FP._estimate_map(prior, CAL.unwrap_phase_track(θ; weights = w), w, x), truth)
        nfilter += slipped(_fit_one_track(θ, w, x, [1:n], prior; phase = true).values, truth)
    end
    @test nwalk >= 8
    @test nfilter <= 1

    # With one branch history the summed likelihood is that history's own, as the
    # filter computes it on the lifted track. A flat start leaves the first
    # sample's branch free, so a clean track has one history.
    truth = cumsum(cumsum(sq .* randn(rng, n))) .+ 0.3 .* x
    wclean = fill(1.0e4, n)
    θ = rem2pi.(truth .+ randn(rng, n) ./ 100, RoundNearest)
    flat = CAL.RandomWalkPrior(; order = 2, σ = sq / sqrt(2 / 3))
    model, ym, r, u = FP._filter_inputs(flat, θ, wclean, x)
    bf = FP._branch_filter(model, ym, r, u)
    @test length(bf.histories) == 1
    @test bf.loglik ≈ bf.best ≈ FP._kalman_loglik(model, only(bf.histories).lift, r, u)
    @test maximum(abs, diff(only(bf.histories).lift .- truth)) < 0.1
end

@testset "Bandpass: EM's fixed point is the type-II MAP" begin
    rng = MersenneTwister(2022)

    # The selected inverse is the inverse on the system's pattern, from a
    # simplicial factor and from a supernodal one.
    for n in (40, 400)
        A = FP.sparse(randn(rng, n, n) .* (rand(rng, n, n) .< 4 / n))
        A = A * A' + 5I
        F = FP._factor(A, rand(rng, n))
        Σ = FP.SelectedInverse(F, A)
        pattern = [(i, j) for j in 1:n for i in FP.rowvals(A)[FP.nzrange(A, j)]]
        @test maximum(((a, b),) -> abs(Σ(a, b) - inv(Matrix(A))[a, b]), pattern) < 1.0e-12
        outside = first((a, b) for a in 1:n, b in 1:n if !((a, b) in pattern))
        @test_throws "not on the system's sparsity pattern" Σ(outside...)
    end

    # One track whose station gains are measured independently: its posterior is
    # Gaussian, so one EM map from the type-II MAP of the Kalman marginal
    # (`_estimate_hypers`) returns it.
    m = 64
    xf = collect(range(1.0e9, 1.0e9 + 63.0e6; length = m))
    y = 0.3 .* sin.(range(0, 3π; length = m)) .+ randn(rng, m) ./ 20
    w = fill(400.0, m)
    # With `constant`, the data see the track up to its constant, as in the
    # joint solve, which matches the type-II MAP with that constant integrated out.
    function moments(spec, resolved; constant = false)
        t = (; gains = collect(1:m), x = xf, pieces = [1:m], constants = [1], prior = spec)
        H = constant ? _blind_to_constant(w) : FP.spdiagm(w)
        sys = FP._posterior_system(H, H * y, FP.sparse(1.0FP.I, m, m), zeros(m), [t], xf)
        K, h, _ = FP._reduce!(sys, FP._assemble!(sys.layout, [resolved]), 0.0)
        G = FP._factor(K, sys.key)
        chains = only(sys.chains)
        return chains, FP._chain_moments(chains, G \ h, FP.SelectedInverse(G, K), first(chains).dim)
    end
    em_map(spec, resolved; constant = false) = first(FP._m_step(spec, resolved, moments(spec, resolved; constant)...))
    # The Fisher identity's gradient of the log evidence over the log
    # hyperparameters, which vanishes at the type-II MAP.
    hyper_gradient(spec, resolved; constant = false) =
        first(FP._hyper_gradient(spec, FP._log_hypers(spec, resolved), moments(spec, resolved; constant)...))
    rw = CAL.RandomWalkPrior(; order = 2, σ = LogNormal(log(1.0e-12), 2.0))
    σ̂ = FP._estimate_hypers(rw, [y], [w], [xf]).σ
    @test em_map(rw, CAL.RandomWalkPrior(; order = 2, σ = σ̂)).σ ≈ σ̂ rtol = 1.0e-3
    @test abs(only(hyper_gradient(rw, CAL.RandomWalkPrior(; order = 2, σ = σ̂)))) < 1.0e-2
    @test only(hyper_gradient(rw, CAL.RandomWalkPrior(; order = 2, σ = 3σ̂))) < -1

    # An OU prior, both hyperparameters, its band constant integrated out.
    ou = CAL.OUPrior(; scale = LogNormal(log(1.0e7), 1.0), σ = LogNormal(log(0.3), 1.0))
    ref = FP._estimate_hypers(ou, [y], [w], [xf]; mean = [1])
    next = em_map(ou, ref; constant = true)
    @test next.scale ≈ ref.scale rtol = 1.0e-3
    @test next.σ ≈ ref.σ rtol = 1.0e-3
    # Away from it, the map moves toward it.
    start = CAL.OUPrior(; scale = 3 * ref.scale, σ = ref.σ / 2)
    next = em_map(ou, start; constant = true)
    @test abs(log(next.scale / ref.scale)) < abs(log(start.scale / ref.scale))
    @test abs(log(next.σ / ref.σ)) < abs(log(start.σ / ref.σ))
    @test maximum(abs, hyper_gradient(ou, ref; constant = true)) < 1.0e-2
    g = hyper_gradient(ou, start; constant = true)
    @test g[1] < 0 && g[2] > 0

    # A CARMA prior with a moving-average root, whose latent states change with
    # the hyperparameters: EM's fixed point is still the type-II MAP.
    carma = CAL.CARMAPrior(;
        ar = (CAL.ComplexRoots(; period = LogNormal(log(2.0e7), 1.0), scale = 3.0e7),),
        ma = (CAL.RealRoot(; scale = LogNormal(log(5.0e5), 1.0)),), σ = LogNormal(log(0.3), 1.0),
    )
    ref = FP._estimate_hypers(carma, [y], [w], [xf]; mean = [1])
    @test FP._log_hypers(carma, em_map(carma, ref; constant = true)) ≈ FP._log_hypers(carma, ref) atol = 1.0e-3
    # Its MA scale rests on its support's lower bound, one sample spacing, so
    # there the gradient points out of the support and vanishes along the rest.
    g = hyper_gradient(carma, ref; constant = true)
    @test FP._log_hypers(carma, ref)[2] ≈ log(xf[2] - xf[1])
    @test g[2] < 0 && abs(g[1]) < 1.0e-2 && abs(g[3]) < 1.0e-2
end

@testset "_bandpass_track_report: counts and the unfitted observable" begin
    ph = [FP.TrackSolved FP.TrackFlat; FP.TrackNoData FP.TrackNoData]
    phase_status = reshape(ph, 2, 2, 1)
    rep = FP._bandpass_track_report(phase_status, nothing)
    @test (rep.n_solved, rep.n_flat, rep.n_nodata) == (1, 1, 2)
    @test !haskey(rep, :band_ids)
    # An observable that was not fit is an EMPTY status, not a missing one: the
    # record is serialized with the solution and every field must carry a value.
    @test rep.amp_status isa AbstractArray && isempty(rep.amp_status)
    @test rep.phase_status === phase_status
    @test rep.phase_priors isa AbstractArray && isempty(rep.phase_priors)
    # Per-block arrays are counted together.
    blocks = FP._bandpass_track_report((g1 = phase_status, g2 = phase_status), nothing)
    @test (blocks.n_solved, blocks.n_flat, blocks.n_nodata) == (2, 2, 4)
    # Three of four pieces measured nothing; the smoother's `warn_fraction` decides
    # whether that warns.
    @test_logs (:warn, r"75.0% of") FP._warn_degenerate_bandpass(rep, 0.5)
    @test_logs FP._warn_degenerate_bandpass(rep, 0.8)
end

@testset "Bandpass: the solve publishes its per-track record" begin
    nant, nspw, nchan, ntime, nscans = 4, 2, 8, 6, 4
    rng = MersenneTwister(777)
    nglob = nspw * nchan
    ps, _ = _build_fringe_ps(;
        nant, nspw, nchan, ntime, nscans,
        bandpass = 0.3 .* randn(rng, nant, 2, nglob),
        amp_bandpass = 0.1 .* randn(rng, nant, 2, nglob),
        seed = 5,
    )
    prior = OUPrior(; scale = 1.0e7, σ = 1.0)
    _, sol = _fit_chain((FringeClosure(; gauge = PinAntenna(1)), Bandpass(; model = _bandpass_model(; prior), gauge = PinAntenna(1))), ps)
    info = sol.info
    # (AntennaName, Feed, frequency segment, time segment): the chains' pieces
    # are the spectral windows, and a time-stable bandpass is one time segment.
    @test size(info.phase_status) == (nant, 2, nspw, 1)
    @test size(info.amp_status) == (nant, 2, nspw, 1)
    @test dims(info.phase_status) == dims(info.amp_status)
    total = info.n_solved + info.n_flat + info.n_nodata
    @test total == 2 * nant * 2 * nspw
    # High-SNR synthetic data with real injected structure: the tracks are
    # measured, not placeholders.
    @test info.n_solved > total ÷ 2
    # No hyperparameter to resolve: every track records the component's own prior.
    @test size(info.phase_priors) == (nant, 2, 1)
    @test all(==(prior), info.phase_priors) && all(==(prior), info.amp_priors)
end

# ── Break segmentation: a bandpass that changes at named epochs ───────────────
#
# Both smoothers pool the scans of a time segment and solve that stretch as a
# unit, so a segmentation whose segments each span several scans (`InstrumentScans`,
# `TimeBlocks`) is solved one segment at a time.

@testset "bandpass break segmentation" begin
    nant, nchan, nscans = 4, 8, 6
    ps, _ = _build_fringe_ps(; nant, nspw = 1, nchan, nscans, ntime = 8, seed = 7)
    geom = CAL.DataGeometry(ps)
    t, sot = geom.times, geom.scan_of_time
    # Three scans on each side of the break.
    boundary = (maximum(t[sot .== 3]) + minimum(t[sot .== 4])) / 2
    seg = InstrumentScans([boundary])

    # A station phase bandpass present only in the second half.
    Δ = [0.5 * sin(4π * (c - 1) / nchan + a) for a in 1:nant, c in 1:nchan]
    broken = deepcopy(ps)
    for ms in values(broken)
        only(XRadio.scans(ms)) in ("4", "5", "6") || continue
        index = Dict(n => i for (i, n) in pairs(geom.antennas))
        pairs_ = [(index[String(a)], index[String(b)]) for (a, b) in XRadio.baselines(ms)]
        vis = copy(parent(ms[:visibility]))
        V = DimArray(vis, dims(ms[:visibility]))
        for (bi, (a, b)) in enumerate(pairs_), p in axes(V, XRadio.Polarization)
            plane = Gustavo._cell_plane(V, bi, p)
            for c in axes(plane, 1)
                plane[c, :] .*= cis(Δ[a, c] - Δ[b, c])
            end
        end
        ms[:visibility] = rebuild(ms[:visibility], vis)
    end

    bp(ti; prior = IIDPrior(10.0)) = GainComponent(ConstantTerm(); Ti = ti, Frequency = ChannelBlocks(1), Feed = PerFeed(), prior)
    model(ti; kw...) = GainModel(phase = (; bandpass = bp(ti; kw...)), logamp = (; bandpass = bp(ti; kw...)))
    # The record holds the chains of the component with a prior along frequency.
    ou = (; Frequency = OUPrior(; scale = 1.0e7, σ = 1.0))

    @testset "θ carries one block per time segment" begin
        sol = fit(Bandpass(; model = model(seg), gauge = PinAntenna(1)), broken)
        leaf = _by_channel(_bp_phase(sol))
        @test size(leaf, 3) == 2                       # (Frequency, Feed, Ti, AntennaName)
        # Each segment is solved from its own scans, so the halves disagree —
        # they would be one block under `GlobalTime`.
        @test any(!iszero, leaf[:, 1, 1, :])
        @test any(!iszero, leaf[:, 1, 2, :])
        @test !isapprox(leaf[:, 1, 1, :], leaf[:, 1, 2, :]; atol = 1.0e-3)
    end

    @testset "a break tracks the data a time-global fit cannot" begin
        # Per-scan spread of the corrected phase about the track median — the
        # same diagnostic the M87 evolution check uses. A time-global template
        # must average the two halves; a break follows both.
        # The injected shape has two cycles across the band, so it is orthogonal
        # to a constant and to a delay ramp. Removing both from each scan's track
        # leaves only what a bandpass owns — otherwise the fixture's own per-scan
        # delays, which no bandpass model here removes, dominate the comparison.
        function detrend(v)
            x = collect(1.0:length(v)); x .-= sum(x) / length(x)
            y = v .- sum(v) / length(v)
            return y .- (sum(x .* y) / sum(abs2, x)) .* x
        end
        function scan_spread(sol)
            corr = calibrate(sol, broken)
            tracks = [
                detrend(angle.(vec(sum(Gustavo._cell_plane(ms[:visibility], 1, 1); dims = 2))))
                    for ms in values(corr)
            ]
            med = [median([tr[c] for tr in tracks]) for c in 1:nchan]
            return sqrt(mean(abs2, reduce(vcat, [tr .- med for tr in tracks])))
        end
        s_glob = scan_spread(fit(Bandpass(; model = model(GlobalTime()), gauge = PinAntenna(1)), broken))
        s_brk = scan_spread(fit(Bandpass(; model = model(seg), gauge = PinAntenna(1)), broken))
        @test s_brk < 0.5 * s_glob
    end

    @testset "the record is labeled like θ" begin
        sol = fit(Bandpass(; model = model(seg; prior = ou), gauge = PinAntenna(1)), broken)
        st = sol.info.phase_status
        leaf = _bp_phase(sol)
        @test lookup(st, Ti) == lookup(leaf, Ti)
        @test DimensionalData.intervalbounds(st, Ti) == DimensionalData.intervalbounds(leaf, Ti)
        @test length(lookup(st, Ti)) == 2
        @test lookup(st, AntennaName) == geom.antennas
        @test only(DimensionalData.intervalbounds(st, Frequency)) == extrema(geom.channel_freqs)
        (_, first_end), (second_start, _) = DimensionalData.intervalbounds(st, Ti)
        @test st[Ti(Contains(second_start))] == st[Ti(2)]
        @test_throws "No interval contains" st[Ti(Contains((first_end + second_start) / 2))]
    end

    @testset "the joint record is labeled like θ, one array per block" begin
        # The first station breaks at the boundary and the rest hold one gain
        # over the track, so the model compiles two station blocks.
        st1 = Symbol(first(geom.antennas))
        het = GainModel(;
            phase = (; bandpass = bp(GlobalTime(); prior = ou)), logamp = (; bandpass = bp(GlobalTime(); prior = ou)),
            antennas = NamedTuple{(st1,)}(((; phase = (; bandpass = bp(seg; prior = ou)), logamp = (; bandpass = bp(seg; prior = ou))),)),
        )
        sol = fit(Bandpass(; model = het, smoother = FP.JointSmoother(), gauge = PinAntenna(1)), broken)
        info = sol.info
        for obs in (:phase, :logamp)
            leaves = NamedTuple(last(c.path) => c.params for c in sol[obs, :bandpass].components)
            st = getproperty(info, obs === :phase ? :phase_status : :amp_status)
            @test keys(st) == keys(leaves) == (:g1, :g2)
            for k in keys(st)
                @test collect(lookup(st[k], AntennaName)) == collect(lookup(leaves[k], AntennaName))
                @test lookup(st[k], Ti) == lookup(leaves[k], Ti)
                @test DimensionalData.intervalbounds(st[k], Ti) == DimensionalData.intervalbounds(leaves[k], Ti)
            end
            @test [size(st[k], Ti) for k in keys(st)] == [2, 1]
        end
        @test info.n_nodata + info.n_solved + info.n_flat == 2 * 2 * (2 + nant - 1)
        @test !haskey(info, :n_na)
    end

    @testset "a per-scan bandpass takes a prior" begin
        @test_throws "cannot fit the component" fit(Bandpass(; model = model(PerScan(); prior = nothing), gauge = PinAntenna(1)), broken)
        @test_throws "PerScan, GlobalTime, InstrumentScans or TimeBlocks" fit(Bandpass(; model = model(PerScan(); prior = nothing), gauge = PinAntenna(1)), broken)
    end
end

# ── A per-station bandpass time segmentation, end to end ─────────────────────
#
# `JointSmoother` solves its gains as a loop over the layout's station blocks,
# so `Bandpass` forwards `supports_antenna_heterogeneity` to it and a model that
# gives one station its own time segmentation reaches the solver. The saving is
# the point: the nine stations that hold one bandpass over the track carry one
# time segment of θ, not two, and the gauge measures the tenth station's break
# against them rather than gauging it away.

@testset "Bandpass(smoother = JointSmoother()): a per-antenna time segmentation" begin
    nant, nspw, nchan, ntime, nscans = 10, 1, 8, 6, 2
    nglob = nspw * nchan

    rng = MersenneTwister(20260908)
    bp_true = zeros(nant, 2, nglob, nscans)
    for a in 1:nant, f in 1:2
        base = 0.5 .* randn(rng, nglob)
        bp_true[a, f, :, 1] .= base
        bp_true[a, f, :, 2] .= base
    end
    # Only station 1 changes across the gap.
    brk = [0.6 .* randn(rng, nglob) for _ in 1:2]
    for f in 1:2
        bp_true[1, f, :, 2] .+= brk[f]
    end

    # `antenna_gains = false` leaves the bandpass as the only station gain, so
    # the solved θ is comparable to the injected track channel by channel. With
    # a fringe stage in front, the delay-like part of each station's bandpass
    # would already have been absorbed into its delay and the comparison would
    # be against something the fixture does not state.
    # Parallel hands only: a cross-hand correlation joins the two feeds' nodes in
    # the gauge graph, which makes the feeds one component carrying one constant
    # between them, and every feed-2 track is then referenced to feed 1. That is
    # correct — with cross-hands the inter-feed phase is measured — but it is not
    # what this test is about.
    uvset, _ = _build_fringe_ps(;
        nant, nspw, nchan, ntime, nscans, bandpass = bp_true, antenna_gains = false,
        polarizations = ["XX", "YY"],
    )
    # The segmentation boundary sits inside the inter-scan gap: after the last
    # AP of scan 1 and before the first of scan 2.
    ts = CAL.DataGeometry(uvset).times
    t_break = (ts[ntime] + ts[ntime + 1]) / 2

    bpc(ti) = GainComponent(
        ConstantTerm(); Ti = ti, Frequency = ChannelBlocks(1), Feed = PerFeed(), prior = IIDPrior(10.0),
    )
    het = GainModel(;
        phase = (; bandpass = bpc(GlobalTime())),
        logamp = (; bandpass = bpc(GlobalTime())),
        antennas = (
            A1 = (;
                phase = (; bandpass = bpc(InstrumentScans([t_break]))),
                logamp = (; bandpass = bpc(InstrumentScans([t_break]))),
            ),
        ),
    )

    # The solve converges slowly on this model, so it runs far below the default
    # tolerance to resolve the break to 1e-6 rad.
    sol = fit(
        Bandpass(;
            model = het,
            smoother = FP.JointSmoother(max_iterations = 400, tolerance = 1.0e-6),
            gauge = PinAntenna(1),
        ),
        uvset,
    )
    pb = _bp_antenna_blocks(sol, :phase, :bandpass)

    @testset "the uniform antennas carry one time segment, not two" begin
        @test [b.antennas for b in pb] == [[1], collect(2:nant)]
        # A block's θ is (param, feed node, frequency segment, time segment, station).
        @test size(pb[1].θ, 4) == 2
        @test size(pb[2].θ, 4) == 1
    end

    @testset "the break is measured against the antennas that span it" begin
        # Each (station, feed, time segment) track is compared up to the
        # constant over its scans that the source term absorbs.
        cdemean(v) = rem2pi.(v .- angle(sum(cis, v)), RoundNearest)
        for f in 1:2
            # Station 1 is the gauge reference and the broken station both, so
            # the pin holds its FIRST segment and its second carries the break.
            @test maximum(abs, pb[1].θ[1, f, :, 1, 1]) < 1.0e-12
            @test maximum(abs, cdemean(pb[1].θ[1, f, :, 2, 1]) .- cdemean(brk[f])) < 1.0e-6
            # The other nine hold one bandpass across the gap, and it is the one
            # they really have — station 1's break leaks into none of them.
            for (ai, a) in pairs(pb[2].antennas)
                want = cdemean(bp_true[a, f, :, 1] .- bp_true[1, f, :, 1])
                @test maximum(abs, cdemean(pb[2].θ[1, f, :, 1, ai]) .- want) < 1.0e-6
            end
        end
    end

    @testset "a heterogeneous solution round-trips through save/load" begin
        mktempdir() do dir
            path = joinpath(dir, "het.zarr")
            save_solution(path, sol)
            back = load_solution(path)
            @test back.components == sol.components
            qb = _bp_antenna_blocks(back, :phase, :bandpass)
            @test [b.antennas for b in qb] == [b.antennas for b in pb]
            @test [size(b.θ) for b in qb] == [size(b.θ) for b in pb]
            for (x, y) in zip(qb, pb)
                @test x.θ == y.θ
            end
        end
    end
end
