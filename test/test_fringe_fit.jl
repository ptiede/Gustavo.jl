# ── The fringe fit: a search of every scan, then the closure ─────────────────
#
# Tested here: the closure's gauges and capabilities, the opt-in cross-feed
# rate solve, fit-on-subset cross-hand masking, and corrections applied before
# the fit.

@isdefined(_build_fringe_ps) || include("synthetic_ps.jl")

@testset "antenna gauge: every scan pinned, undetermined columns throw" begin
    ps, _ = _build_fringe_ps(; nant = 4, nscans = 3, noise = 0.3, eltype = ComplexF64)
    at_ref(sol, key) = only(c for c in sol.components if last(c.path) === key).params[AntennaName(At("A1"))]
    # The fit, and whether it warned that a fringe group's feeds are not linked.
    function fit_unlinked(closure, data)
        logs, sol = Test.collect_test_logs(() -> _fringe_fit(data, closure))
        return sol, any(l -> occursin("offset between its feeds is not measured", string(l.message)), logs)
    end

    # A track-global inter-feed delay couples the scans without moving the gauge.
    glob = FringeClosure(; model = FP.default_fringe_model(; rel_time = CAL.GlobalTime()), gauge = PinAntenna(1))
    sol, warned = fit_unlinked(glob, ps)
    @test all(iszero, at_ref(sol, :mbd))
    @test !warned

    # Without detections relating different feeds the reference's feed-2 delay
    # offset is a gauge too, and the fit says so.
    psp, _ = _build_fringe_ps(; nant = 4, nscans = 2, noise = 0.3, eltype = ComplexF64, polarizations = ["RR", "LL"])
    sol, warned = fit_unlinked(FringeClosure(; gauge = PinAntenna(1)), psp)
    @test all(iszero, at_ref(sol, :rel_delay))
    @test warned

    # Likewise for a station whose feed order differs from the reference's: the
    # free offset is pinned whichever feed index carries it.
    for order in (["R", "L"], ["L", "R"])
        pso, truth = _build_fringe_ps(;
            nant = 4, noise = 0.3, eltype = ComplexF64, polarizations = ["RR", "LL"],
            receptor_order = Dict("A2" => order),
        )
        sol, warned = fit_unlinked(FringeClosure(; gauge = PinAntenna(1)), pso)
        d = parent(FP.fringe_antenna_solutions(sol).delay)[1, :, :]
        @test maximum(abs, (d .- d[1:1, :]) .- (truth.delay .- truth.delay[1:1, :])) < 5.0e-11
        @test warned
    end

    # Two feed-2 delays that every detection sees only as their sum: the fit
    # splits it between them, and calibrates the data as one of them does.
    twice = merge(
        FP.default_fringe_model();
        phase = (; rel_delay_global = CAL.GainComponent(CAL.Delay(); Ti = CAL.GlobalTime(), Feed = CAL.SingleFeed(2))),
    )
    one = _precal(_fringe_fit(ps, FringeClosure(; gauge = PinAntenna(1))), ps)
    two = _precal(_fringe_fit(ps, FringeClosure(; model = twice, gauge = PinAntenna(1))), ps)
    @test all(k -> parent(one[k][:visibility]) ≈ parent(two[k][:visibility]), keys(one))
end

@testset "a rate needs two times per scan" begin
    ps, _ = _build_fringe_ps(; nant = 4, nscans = 2, ntime = 1, noise = 0.3, eltype = ComplexF64)
    @test_throws "has one time, and a rate needs at least two" _fringe_fit(ps, FringeClosure(; gauge = PinAntenna(1)))
end

# Station 1's delays read `value` rather than zero.
struct DelayOffset{T} <: CAL.AbstractGauge
    value::T
end
function CAL.gauge_constraint(g::DelayOffset, f::CAL.GaugeFreedom)
    row, _ = CAL.gauge_constraint(PinAntenna(1), f)
    return row, all(==(:delay), f.observable) ? g.value : zero(g.value)
end

@testset "custom gauges drive the antenna solve" begin
    ps, _ = _build_fringe_ps(; nant = 4, nscans = 3, noise = 0.3, eltype = ComplexF64)
    params(sol, key) = only(c for c in sol.components if last(c.path) === key).params
    at(sol, key, name) = params(sol, key)[AntennaName(At(name))]
    # Every station's value less station `i`'s: invariant under the gauge.
    rel(sol, key, i) = (p = parent(params(sol, key)); p .- p[:, :, :, :, i:i])
    pinned = _fringe_fit(ps, FringeClosure(; gauge = PinAntenna(1)))

    by_path = _fringe_fit(ps, FringeClosure(; gauge = ByComponent((; rate = PinAntenna("A2")); default = PinAntenna("A1"))))
    @test all(iszero, at(by_path, :rate, "A2"))
    @test all(iszero, at(by_path, :mbd, "A1"))
    @test rel(by_path, :rate, 2) ≈ rel(pinned, :rate, 2)
    @test params(by_path, :mbd) == params(pinned, :mbd)
    @test_throws "no component rat in the gauged model; the components are mbd, rel_delay, rate" FringeClosure(;
        gauge = ByComponent((; rat = PinAntenna(2)); default = PinAntenna(1)),
    )

    # The closure fixes free directions by a reference station or a zero sum,
    # not by a gauge's own constraint rows.
    @test_throws "phase.mbd has DelayOffset" FringeClosure(; gauge = DelayOffset(2.0e-9))
    @test_throws "phase.rate has DelayOffset" FringeClosure(; gauge = ByComponent((; rate = DelayOffset(1.0)); default = PinAntenna(1)))
end

@testset "each fit applies its own gauge" begin
    ps, _ = _build_fringe_ps(; nant = 4, nscans = 2, noise = 0.3, eltype = ComplexF64)
    fr, ad = _fit_chain((FringeClosure(; gauge = PinAntenna("A1")), Adhoc(; gauge = PinAntenna("A2"))), ps)
    at(c, name) = c.params[AntennaName(At(name))]
    mbd = only(c for c in fr.components if last(c.path) === :mbd)
    adhoc = only(ad[:phase, :adhoc].components)
    @test all(iszero, at(mbd, "A1"))
    @test maximum(abs, at(adhoc, "A2")) < 1.0e-12
    @test !all(iszero, at(adhoc, "A1"))
    @test occursin("PinAntenna{String}(\"A1\")", fr.spec)
    @test occursin("PinAntenna{String}(\"A2\")", ad.spec)

    by_name = ByComponent((; adhoc = PinAntenna("A2")); default = PinAntenna("A1"))
    _, ad2 = _fit_chain((FringeClosure(; gauge = PinAntenna("A1")), Adhoc(; gauge = by_name)), ps)
    @test all(obs -> only(ad2[obs, :adhoc].components).params == only(ad[obs, :adhoc].components).params, (:phase, :logamp))
end

@testset "fringe fit" begin
    @testset "a fringe-only solution" begin
        ps, _ = _build_fringe_ps()
        sol = _fringe_fit(ps, FringeClosure(; gauge = PinAntenna(1)))
        fr = sol.components
        @test length(fr) == 3
        @test sol.name === :fringe

        # `ncells` is the false-alarm family each recorded `pfa` was computed over.
        dets = fit(FringeSearch(), _build_fringe_ps(; nscans = 3, noise = 0.5)[1])
        @test length(dets) == 3
        for d in dets
            v = parent(d.valid)
            @test parent(d.pfa)[v] ≈ FP.fringe_pfa.(parent(d.snr)[v], metadata(d).ncells)
        end

        # A gauge naming a station code resolves identically.
        sol_code = _fringe_fit(ps, FringeClosure(; gauge = PinAntenna("A1")))
        @test sol_code.components == fr

        # Path selection and filtering keep every component of a fringe-only solution.
        @test filter(c -> first(c.path) === :phase, sol)[:phase].components == fr

        # A fringe-only solution applies cleanly.
        @test calibrate(sol, ps) isa XRadio.ProcessingSet
    end

    @testset "a scan the reference sits out still calibrates" begin
        # The reference antenna is in the table but observes no baseline. The
        # stations that DID observe are constrained by their own closure, so none
        # of them is flagged and their data is calibrated rather than blanked.
        ps, _ = _build_fringe_ps(nant = 4, omit_antenna = 4)
        model = default_fringe_model()

        sol = _fringe_fit(ps, FringeClosure(; model, gauge = PinAntenna("A4")))
        @test isempty(sol.info.flagged_ant)
        @test !any(FP.fringe_antenna_flags(sol))
        @test calibrate(sol, ps) isa XRadio.ProcessingSet

        # The flags do not depend on which station holds the gauge.
        present = _fringe_fit(ps, FringeClosure(; model, gauge = PinAntenna("A1")))
        @test present.info.flagged_ant == sol.info.flagged_ant
        @test present.info.flagged_scan == sol.info.flagged_scan
    end

    @testset "opt-in cross-feed rate (a feed-2 Rate list element)" begin
        inj = [0.0, 2.0e-4, -1.0e-4, 5.0e-5]
        ps, _ = _build_fringe_ps(rel_rate = inj)
        # A solvable inter-feed rate is ADDED to the term list — a feed-specific Rate
        # component; the estimator detects it structurally and includes the
        # cross-hand rows in the rate system.
        rel_terms = merge(
            default_fringe_model();
            phase = (; rel_rate = CAL.GainComponent(CAL.Rate(); Ti = CAL.GlobalTime(), Feed = CAL.SingleFeed(2))),
        )

        sol = _fringe_fit(ps, FringeClosure(; model = rel_terms, gauge = PinAntenna(1)))
        @test count(c -> first(c.path) === :phase, sol.components) == 4
        solved = only(sol[:phase, :rel_rate].components).params
        @test vec(parent(solved)) ≈ inj .- inj[1] atol = 1.0e-7

        # Null case: no injected feed-rate offset → solved offsets ≈ 0.
        ps0, _ = _build_fringe_ps()
        sol0 = _fringe_fit(ps0, FringeClosure(; model = rel_terms, gauge = PinAntenna(1)))
        @test maximum(abs, only(sol0[:phase, :rel_rate].components).params) < 1.0e-7

        # No feed-specific Rate element: the component does not exist — the
        # The inter-feed rate is tied ≡ 0.
        sold = _fringe_fit(ps, FringeClosure(; gauge = PinAntenna(1)))
        @test length(sold.components) == 3
    end

    @testset "corrections before the fit, including a function" begin
        ps, _ = _build_fringe_ps()
        ws = Dict("A1" => 1.0, "A2" => 0.5, "A3" => 1.0, "A4" => 2.0)
        # Weight scale: on noiseless data every baseline's delay and rate are
        # exact, so re-weighting baselines leaves the fringe θ where it was.
        scaled = Gustavo.materialize(ps)
        foreach(ms -> scale_weights!(ms, ws), values(scaled))
        sol_ws = _fringe_fit(scaled, FringeClosure(; gauge = PinAntenna(1)))
        sol = _fringe_fit(ps, FringeClosure(; gauge = PinAntenna(1)))
        @test all(
            isapprox(parent(a.params), parent(b.params); rtol = 1.0e-4)
                for (a, b) in zip(sol_ws.components, sol.components)
        )

        # Flagging one baseline before the fit keeps it flagged in the
        # calibrated output.
        is12(a, b) = Set((a, b)) == Set(("A1", "A2"))
        function kill12(ms)
            for (bi, (a, b)) in pairs(collect(XRadio.baselines(ms)))
                is12(a, b) && (view(ms[:flag], BaselineID(bi)) .= true)
            end
            return ms
        end
        killed = Gustavo.materialize(ps)
        foreach(kill12, values(killed))
        sol_cf = _fringe_fit(killed, FringeClosure(; gauge = PinAntenna(1)))
        calibrated = calibrate(sol_cf, killed)
        for ms in values(calibrated), (bi, (a, b)) in pairs(collect(XRadio.baselines(ms)))
            is12(a, b) && @test all(view(ms[:flag], BaselineID(bi)))
        end
    end

    @testset "a solve uses samples whose input flags are cleared" begin
        ps, _ = _build_fringe_ps(; noise = 0.3)
        closure = FringeClosure(; gauge = PinAntenna(1))
        params(sol) = [parent(c.params) for c in sol.components]
        reference = params(_fringe_fit(ps, closure))
        data = Gustavo.materialize(ps)
        function set_flags!(value)
            for ms in values(data), (bi, pair) in pairs(collect(XRadio.baselines(ms)))
                pair == ("A1", "A2") || continue
                view(ms[:flag], BaselineID(bi), Ti(1:(length(XRadio.times(ms)) ÷ 2))) .= value
            end
            return data
        end
        flagged = params(_fringe_fit(set_flags!(true), closure))
        @test !all(isapprox.(flagged, reference; rtol = 1.0e-6))
        @test all(isapprox.(params(_fringe_fit(set_flags!(false), closure)), reference; rtol = 1.0e-10))
    end

    @testset "model validation + option coverage ahead of later fits" begin
        ps, _ = _build_fringe_ps()
        # The model is the component tree alone, and the gauge a field of its own —
        # no per-effect fields or keywords on FringeClosure.
        @test fieldnames(typeof(FringeClosure(; gauge = PinAntenna(1)))) == (:model, :closure, :gauge)

        # A custom Stationization and the inter-feed rate opt-in run ahead of
        # the bandpass and adhoc solvers.
        gauge = PinAntenna(1)
        sols_full = _fit_chain(
            (
                FringeClosure(;
                    model = merge(
                        default_fringe_model();
                        phase = (; rel_rate = CAL.GainComponent(CAL.Rate(); Ti = CAL.GlobalTime(), Feed = CAL.SingleFeed(2))),
                    ),
                    closure = FP.Stationization(pfa_max = 1.0e-2),
                    gauge,
                ),
                Bandpass(; model = _bandpass_model(), gauge), Adhoc(; gauge),
            ),
            ps; exec = ExecutionConfig(),
        )
        @test [s.name for s in sols_full] == [:fringe, :bandpass, :adhoc]
        # Bandpass after the fringe fit alone still solves a :bandpass stage.
        _, sol_fb = _fit_chain((FringeClosure(; gauge), Bandpass(; model = _bandpass_model(), gauge)), ps)
        @test sol_fb.name === :bandpass && !isempty(sol_fb.components)

        # Any real `steer_cells`, and a Float32 station solve, agreeing with the default.
        @test FringeSearch(; steer_cells = 9).steer_cells === 9.0
        sol64 = _fringe_fit(ps, FringeClosure(; gauge = PinAntenna(1)))
        sol32 = _fringe_fit(ps, FringeClosure(; closure = FP.Stationization(eltype = Float32), gauge = PinAntenna(1)))
        for (c32, c64) in zip(sol32.components, sol64.components)
            @test c32.params ≈ c64.params atol = 1.0e-6
        end
        @test sol32.info.flagged_ant == sol64.info.flagged_ant
    end

    @testset "model compilation: order, gating, duplicate rejection" begin
        ps, _ = _build_fringe_ps()   # 2 band groups; narrow fractional bandwidth
        geom = CAL.DataGeometry(ps)
        fringe_phase(model) =
            Gustavo._vetted_model(FringeClosure(; model, gauge = PinAntenna(1)), geom).phase
        sig(tc) = (
            typeof(tc.term), typeof(tc.Ti),
            typeof(tc.Frequency), typeof(tc.Feed),
        )

        # The default model compiles in order to the standard sequence, with no
        # constant phase (see `default_fringe_model`).
        comps = fringe_phase(default_fringe_model())
        @test collect(map(sig, CAL._flatten_components(comps))) == [
            (CAL.Delay, CAL.PerScan, CAL.GlobalFrequency, CAL.SharedFeeds),
            (CAL.Delay, CAL.PerScan, CAL.GlobalFrequency, CAL.ExceptFeed),
            (CAL.Rate, CAL.PerScan, CAL.GlobalFrequency, CAL.SharedFeeds),
        ]

        # `rel_time` moves the inter-feed delay onto a track-global column.
        gcomps = fringe_phase(default_fringe_model(rel_time = CAL.GlobalTime()))
        @test collect(map(sig, CAL._flatten_components(gcomps))) == [
            (CAL.Delay, CAL.PerScan, CAL.GlobalFrequency, CAL.SharedFeeds),
            (CAL.Delay, CAL.GlobalTime, CAL.GlobalFrequency, CAL.ExceptFeed),
            (CAL.Rate, CAL.PerScan, CAL.GlobalFrequency, CAL.SharedFeeds),
        ]

        # Exact duplicate components are rejected by message.
        dup = merge(
            default_fringe_model();
            phase = (; mbd2 = CAL.GainComponent(CAL.Delay(); Ti = CAL.PerScan(), Feed = CAL.SharedFeeds())),
        )
        @test_throws "two identical components" fringe_phase(dup)

        # A second component matching a findfirst router's signature — without
        # being an exact duplicate — is rejected naming the signature.
        collide = merge(
            default_fringe_model();
            phase = (; mbd_tb = CAL.GainComponent(CAL.Delay(); Ti = CAL.TimeBlocks(1.0e6), Feed = CAL.SharedFeeds())),
        )
        @test_throws "per-scan feed-common delay signature" fringe_phase(collide)

        withphase(; kw...) = merge(default_fringe_model(); phase = NamedTuple(kw))

        # A constant phase and a per-band-group delay compile; the closure
        # checks them against the detections (test_fringe_window_phase.jl).
        @test length(
            fringe_phase(
                withphase(
                    atmos = CAL.GainComponent(CAL.ConstantTerm(); Ti = CAL.PerScan(), Frequency = CAL.PerSpectralWindow(), Feed = CAL.SharedFeeds()),
                    sbd2 = CAL.GainComponent(CAL.Delay(); Ti = CAL.PerScan(), Frequency = CAL.FreqGroups([1:1, 2:length(geom.channel_freqs)]), Feed = CAL.SharedFeeds()),
                ),
            ),
        ) == 5

        # Dispersion is rejected: the search measures no curvature in frequency.
        @test_throws "It fits no dispersion" fringe_phase(
            withphase(dtec2 = CAL.GainComponent(CAL.Dispersion(); Ti = CAL.PerScan(), Feed = CAL.SharedFeeds())),
        )

        # The fringe closure fits phase only.
        @test_throws "`logamp` group must be empty" fringe_phase(
            merge(default_fringe_model(); logamp = (; a = CAL.GainComponent(CAL.Delay(); Ti = CAL.PerScan(), Feed = CAL.SharedFeeds()))),
        )
    end
end

# ── What the fringe closure can fit ──────────────────────────────────────────

@testset "fringe closure capability" begin
    ps, _ = _build_fringe_ps()
    model = default_fringe_model()

    @testset "the detections record the search configuration" begin
        @test metadata(only(fit(FringeSearch(), ps))).search == FringeSearch()
        sol = _fringe_fit(ps, FringeClosure(; model, gauge = PinAntenna(1)))
        @test haskey(sol.info, :flagged_ant) && haskey(sol.info, :flagged_scan)
    end

    @testset "a term the fringe closure cannot fit is rejected by name" begin
        # A polynomial-in-frequency phase is a legitimate gain term that the
        # matched filter has no observable for: its θ block would stay at zero
        # while the solution looked fitted.
        poly = CAL.GainComponent(CAL.PolynomialFreq(2); Ti = CAL.PerScan(), Feed = CAL.SharedFeeds())
        @test_throws "FringeClosure cannot fit the component" _fringe_fit(
            ps, FringeClosure(; model = merge(default_fringe_model(); phase = (; poly)), gauge = PinAntenna(1)),
        )
    end

    @testset "a model missing a term the fringe closure requires is rejected by name" begin
        # The kind is missing outright: nothing to write the rate search into.
        norate = GainModel(; phase = Base.structdiff(default_fringe_model().phase, (; rate = nothing)))
        @test_throws "requires a rate component" _fringe_fit(ps, FringeClosure(; model = norate, gauge = PinAntenna(1)))

    end

    @testset "per-scan antenna solutions need a per-scan feed-common delay" begin
        globaldelay = map(default_fringe_model().phase) do t
            FP._is_perscan_delay(t) ?
                CAL.GainComponent(t.term; Ti = CAL.GlobalTime(), Frequency = t.Frequency, Feed = t.Feed) : t
        end
        sol = _fringe_fit(ps, FringeClosure(; model = GainModel(; phase = globaldelay), gauge = PinAntenna(1)))
        @test_throws "no per-scan (feed-common) delay component" FP.fringe_antenna_solutions(sol)
    end

    @testset "a time segmentation finer than a scan is rejected, not half-solved" begin
        # One search per scan group measures one delay, rate and phase per scan.
        # A segmentation splitting a scan asks for columns nothing writes: the
        # scan's first segment would be solved and the rest left at identity
        # gain while `calibrate` places each sample in its own segment's column.
        # `_build_fringe_ps` gives one 330 s scan, so 150 s blocks split it.
        subscan = map(
            t -> CAL.GainComponent(t.term; Ti = CAL.TimeBlocks(150.0), Frequency = t.Frequency, Feed = t.Feed),
            default_fringe_model().phase,
        )
        @test_throws "FringeClosure cannot fit the component" _fringe_fit(
            ps, FringeClosure(; model = GainModel(; phase = subscan), gauge = PinAntenna(1)),
        )
        @test_throws "a segmentation that splits a scan" _fringe_fit(
            ps, FringeClosure(; model = GainModel(; phase = subscan), gauge = PinAntenna(1)),
        )

        geom = CAL.DataGeometry(ps)
        mbd(Ti) = CAL.GainComponent(CAL.Delay(); Ti, Frequency = CAL.GlobalFrequency(), Feed = CAL.SharedFeeds())

        # The same boundary expressed as an instrument scan edge, and the
        # per-integration limit the classifier used to special-case.
        @test !FP.can_fit(FringeClosure(; gauge = PinAntenna(1)), mbd(CAL.InstrumentScans([geom.times[1] + 150.0])), geom)
        @test !FP.can_fit(FringeClosure(; gauge = PinAntenna(1)), mbd(CAL.PerIntegration()), geom)

        # Coarser than a scan is fitted: one column several scans share is
        # written by all of them. The rule is the segmentation against the
        # geometry, not the segmentation alone — 3600 s blocks do not split a
        # 330 s scan.
        @test FP.can_fit(FringeClosure(; gauge = PinAntenna(1)), mbd(CAL.PerScan()), geom)
        @test FP.can_fit(FringeClosure(; gauge = PinAntenna(1)), mbd(CAL.GlobalTime()), geom)
        @test FP.can_fit(FringeClosure(; gauge = PinAntenna(1)), mbd(CAL.TimeBlocks(3600.0)), geom)
    end

    @testset "the matched filter's kind vocabulary stays private" begin
        # `matched_kind` answers "what does the matched filter do with this
        # component", an implementation detail of the fringe fit.
        @test !(:matched_kind in names(Gustavo.Fring))
        @test !(:matched_kind in names(Gustavo))
        @test :can_fit in names(Gustavo.Fring)
        @test :validate_model in names(Gustavo.Fring)
    end

end

@testset "antennas with one or three receptors" begin
    gauge = PinAntenna(1)
    for receptors in (("R",), ("R", "L", "X"))
        n = length(receptors)
        products = [a * b for a in receptors for b in receptors]
        ps, truth = _build_fringe_ps(; polarizations = products, receptors, noise = 0.3, eltype = ComplexF64)
        fr = _fringe_fit(ps, FringeClosure(; gauge))
        st = FP.fringe_antenna_solutions(fr)
        @test lookup(st, Gustavo.Feed) == 1:n
        @test !any(FP.fringe_antenna_flags(fr))
        d = parent(st.delay)[1, :, :]
        @test maximum(abs, (d .- d[1:1, :]) .- (truth.delay .- truth.delay[1:1, :])) < 5.0e-11

        # The bandpass flattens every product's spectrum.
        bp = 0.5 .* randn(MersenneTwister(0x0268), 4, n, 2 * 8)
        bp[1, :, :] .= 0
        ps, _ = _build_fringe_ps(; polarizations = products, receptors, noise = 0.3, eltype = ComplexF64, bandpass = bp)
        fr = _fringe_fit(ps, FringeClosure(; gauge))
        bp_sol = fit(Bandpass(; model = _bandpass_model(), gauge), _precal(fr, ps))
        @test lookup(only(bp_sol[:phase, :bandpass].components).params, Gustavo.Feed) == 1:n
        out = _calibrate_chain([fr, bp_sol], ps; flag_bad = false, apply_flags = false)
        coh = [
            abs(sum(z)) / sum(abs, z)
                for ms in values(out) for z in eachslice(dropdims(sum(parent(ms[:visibility]); dims = 4); dims = 4); dims = (1, 3))
        ]
        @test minimum(coh) > 0.97
    end
end

@testset "a prior along time ties a component across scans" begin
    ps, truth = _build_fringe_ps(; nscans = 5, noise = 1.0, eltype = ComplexF64)
    dets = fit(FringeSearch(), ps)
    level = GainComponent(Delay(); Ti = GlobalTime(), Feed = ExceptFeed(1))
    drifting(prior) = merge(
        default_fringe_model();
        phase = (; rel_delay = level, rel_drift = GainComponent(Delay(); Ti = PerScan(), Feed = ExceptFeed(1), prior)),
    )
    ou = drifting(OUPrior(; scale = 3600.0, σ = 3.0e-11))
    @test !Gustavo._closes_per_scan(ou)
    rel(sol) = (d = parent(FP.fringe_antenna_solutions(sol).delay); d[:, :, 2] .- d[:, :, 1])
    err(sol) = (r = rel(sol) .- (truth.delay[:, 2] .- truth.delay[:, 1])'; r .- r[:, 1:1])
    rms(x) = sqrt(sum(abs2, x) / length(x))

    # The prior pools the scans: the inter-feed delays scatter less about the
    # truth than scan-by-scan ones do.
    per_scan = fit(FringeClosure(; gauge = PinAntenna(1)), dets)
    pooled = fit(FringeClosure(; model = ou, gauge = PinAntenna(1)), dets)
    @test rms(err(pooled)) < rms(err(per_scan)) / 2

    # CARMA with one real root is the OU process.
    carma = drifting(CARMAPrior(; ar = (RealRoot(; scale = 3600.0),), σ = 3.0e-11))
    @test rel(fit(FringeClosure(; model = carma, gauge = PinAntenna(1)), dets)) ≈ rel(pooled) rtol = 1.0e-8

    # A flat walk has no mean of its own, so it stands without a level.
    walk = merge(
        default_fringe_model();
        phase = (; rel_delay = GainComponent(Delay(); Ti = PerScan(), Feed = ExceptFeed(1), prior = RandomWalkPrior(; order = 1, σ = 1.0e-13))),
    )
    @test rms(err(fit(FringeClosure(; model = walk, gauge = PinAntenna(1)), dets))) < rms(err(per_scan)) / 2
end

@testset "a feed the detections leave weak takes the prior's value" begin
    ps, truth = _build_fringe_ps(; nscans = 5, noise = 1.0, eltype = ComplexF64)
    data = Gustavo.materialize(ps)
    # Scan 3's products on A3's feed 2 keep their data at a millionth of the weight.
    for ms in values(data)
        only(unique(ms[:scan_name])) == "3" || continue
        feeds = feed_pairs(ms)
        for (bi, (a, b)) in pairs(collect(XRadio.baselines(ms))), p in axes(feeds, 1)
            fa, fb = feeds[p, bi]
            ((a == "A3" && fa == 2) || (b == "A3" && fb == 2)) || continue
            view(ms[:weight], Polarization(p), BaselineID(bi)) .*= 1.0e-6
        end
    end
    dets = fit(FringeSearch(), data)
    model = merge(
        default_fringe_model();
        phase = (;
            rel_delay = GainComponent(Delay(); Ti = GlobalTime(), Feed = ExceptFeed(1)),
            rel_drift = GainComponent(Delay(); Ti = PerScan(), Feed = ExceptFeed(1), prior = OUPrior(; scale = 3600.0, σ = 3.0e-11)),
        ),
    )
    flagged(sol) = Set(zip(sol.info.flagged_ant, sol.info.flagged_feed, sol.info.flagged_scan))
    @test ("A3", 2, 3) in flagged(fit(FringeClosure(; gauge = PinAntenna(1)), dets))
    sol = fit(FringeClosure(; model, gauge = PinAntenna(1)), dets)
    @test !(("A3", 2, 3) in flagged(sol))
    d = parent(FP.fringe_antenna_solutions(sol).delay)
    @test d[3, 3, 2] - d[3, 3, 1] ≈ truth.delay[3, 2] - truth.delay[3, 1] atol = 1.0e-10
end

@testset "the gauge fixes only what the data and the prior leave free" begin
    # Without products relating the feeds, one inter-feed level per track is
    # free; the drift under its prior is not, so its values do not depend on
    # the gauge's reference.
    ps, _ = _build_fringe_ps(; nscans = 4, noise = 1.0, eltype = ComplexF64, polarizations = ["RR", "LL"])
    dets = fit(FringeSearch(), ps)
    model = merge(
        default_fringe_model();
        phase = (;
            rel_delay = GainComponent(Delay(); Ti = GlobalTime(), Feed = ExceptFeed(1)),
            rel_drift = GainComponent(Delay(); Ti = PerScan(), Feed = ExceptFeed(1), prior = OUPrior(; scale = 3600.0, σ = 3.0e-11)),
        ),
    )
    rel(sol) = (d = parent(FP.fringe_antenna_solutions(sol).delay); d[:, :, 2] .- d[:, :, 1])
    a = rel(fit(FringeClosure(; model, gauge = PinAntenna(1)), dets))
    b = rel(fit(FringeClosure(; model, gauge = PinAntenna(2)), dets))
    @test a .- a[:, 1:1] ≈ b .- b[:, 1:1] atol = 1.0e-15
    drift(gauge) = parent(only(fit(FringeClosure(; model, gauge), dets)[:phase, :rel_drift].components).params)
    @test drift(PinAntenna(1)) ≈ drift(PinAntenna(2)) atol = 1.0e-15
end

# Detections of a fringe search with every cross-hand cell replaced by the
# delay a solution predicts, at a tenth of the parallel hands' SNR, those on
# `leaky`'s feed 1 offset by `offset`, as a leaked fringe would sit.
function _with_cross_hands(dets, sol; leaky, offset)
    st = FP.fringe_antenna_solutions(sol).delay
    return map(dets) do d
        d = deepcopy(d)
        scan = metadata(d).scan
        τ(a, f) = st[Gustavo.Scan(At(scan)), AntennaName(At(a)), Feed(At(f))]
        for (a, b) in lookup(d, AntennaPair), (fa, fb) in lookup(d, FeedPair)
            fa == fb && continue
            cell = (AntennaPair(At((a, b))), FeedPair(At((fa, fb))))
            leaked = (a == leaky && fa == 1) || (b == leaky && fb == 1)
            d.delay[cell...] = τ(a, fa) - τ(b, fb) + (leaked ? (a == leaky ? offset : -offset) : 0.0)
            d.snr[cell...] = minimum(d.snr[FeedPair(At((fa, fa)))]) / 10
            d.pfa[cell...] = 1.0e-30
            d.valid[cell...] = true
        end
        d
    end
end

@testset "OutlierMixture separates leaked cross-hand fringes" begin
    ps, _ = _build_fringe_ps(; nscans = 4, noise = 1.0, eltype = ComplexF64)
    dets = fit(FringeSearch(), ps)
    reference = fit(FringeClosure(; gauge = PinAntenna(1)), dets)
    clean = _with_cross_hands(dets, reference; leaky = "A3", offset = 0.0)
    leaky = _with_cross_hands(dets, reference; leaky = "A3", offset = 7.0e-9)
    rel(sol) = (d = parent(FP.fringe_antenna_solutions(sol).delay); d[:, :, 2] .- d[:, :, 1])
    lsq = Stationization(; loss = FP.LeastSquares())
    truth = rel(fit(FringeClosure(; gauge = PinAntenna(1), closure = lsq), clean))

    # Least squares spreads the leaked fringes over the inter-feed delays.
    @test maximum(abs, rel(fit(FringeClosure(; gauge = PinAntenna(1), closure = lsq), leaky)) .- truth) > 1.0e-10

    mixture = Stationization(; loss = OutlierMixture())
    sol = @test_logs (:warn, r"A3 feed 1, different-feed detections: 12 of 12 unexplained, median offset (6\.9|7\.0)\d* ns") match_mode = :any fit(
        FringeClosure(; gauge = PinAntenna(1), closure = mixture), leaky,
    )
    @test maximum(abs, rel(sol) .- truth) < 3.0e-11
    @test sol.info.mixture.delay.different_feed.outlier_fraction ≈ 12 / 48 atol = 0.02
    @test sol.info.em_iterations.delay < mixture.max_em_iterations

    # Only unexplained detections at or below `pfa_max` are reported.
    unexplained(accepted) = Dict(
        :delay => (; converged = true, outliers = [(; type = :delay, sta_a = 1, feed_a = 1, sta_b = 2, feed_b = 2, scan = 1, residual = 7.0e-9, probability = 0.9, accepted)]),
    )
    geom = (; antennas = ["A1", "A2"])
    @test_logs (:warn, r"A1 feed 1, different-feed detections: 1 of \d+ unexplained") Gustavo._warn_em(unexplained(true), geom, leaky, mixture.pfa_max)
    @test_logs Gustavo._warn_em(unexplained(false), geom, leaky, mixture.pfa_max)
end

@testset "OutlierMixture weights explained detections as least squares does" begin
    ps, _ = _build_fringe_ps(; nscans = 4, noise = 1.0, eltype = ComplexF64)
    dets = fit(FringeSearch(), ps)
    # Every detection is off by 0.02 ns that no station delay fits, and A1-A2
    # is 30 times stronger than the rest, far beyond that error's reach.
    rng = Random.MersenneTwister(7)
    for d in dets, (a, b) in lookup(d, AntennaPair), f in lookup(d, FeedPair)
        cell = (AntennaPair(At((a, b))), FeedPair(At(f)))
        d.valid[cell...] || continue
        d.delay[cell...] += 2.0e-11 * randn(rng)
        (a, b) == ("A1", "A2") && (d.snr[cell...] *= 30)
    end
    solve(loss) = fit(FringeClosure(; gauge = PinAntenna(1), closure = Stationization(; loss)), dets)
    delay(sol) = parent(FP.fringe_antenna_solutions(sol).delay)
    mixture = solve(OutlierMixture())
    @test mixture.info.mixture.delay.same_feed.floor > 1.0e-11
    @test maximum(abs, delay(mixture) .- delay(solve(FP.LeastSquares()))) < 1.0e-15
end

@testset "a station whose detections are all unexplained is unflagged and uncorrected" begin
    ps, _ = _build_fringe_ps(; nscans = 4, noise = 1.0, eltype = ComplexF64)
    dets = fit(FringeSearch(), ps)
    # In scan 2, A4's accepted detections sit 6 ns off on either side, and
    # only its rejected ones agree with the other stations.
    d = dets[2]
    for (a, b) in lookup(d, AntennaPair), f in lookup(d, FeedPair)
        "A4" in (a, b) || continue
        other = a == "A4" ? b : a
        off = Dict("A1" => 6.0e-9, "A2" => -6.0e-9, "A3" => 0.0)[other] * (f[1] == 2 ? -1 : 1)
        cell = (AntennaPair(At((a, b))), FeedPair(At(f)))
        d.delay[cell...] += a == "A4" ? off : -off
        other == "A3" && (d.pfa[cell...] = 1.0)
    end
    sol = fit(FringeClosure(; gauge = PinAntenna(1), closure = Stationization(; loss = OutlierMixture())), dets)
    @test isempty(sol.info.flagged_ant)
    delay = FP.fringe_antenna_solutions(sol).delay
    @test all(iszero, delay[Gustavo.Scan(At(metadata(d).scan)), AntennaName(At("A4"))])
    @test !any(iszero, delay[Gustavo.Scan(At(metadata(d).scan)), AntennaName(At("A2"))])
end

@testset "EM estimates a drift prior's hyperparameters per station" begin
    ps, _ = _build_fringe_ps(; nscans = 8, noise = 1.0, eltype = ComplexF64, scan_gap = 1800.0)
    dets = fit(FringeSearch(), ps)
    # A2's feed-2 delays drift by 0.1 ns per scan.
    for (k, d) in pairs(dets), (a, b) in lookup(d, AntennaPair), (fa, fb) in lookup(d, FeedPair)
        shift = (a == "A2" && fa == 2 ? 1 : 0) - (b == "A2" && fb == 2 ? 1 : 0)
        shift == 0 || (d.delay[AntennaPair(At((a, b))), FeedPair(At((fa, fb)))] += shift * 1.0e-10 * k)
    end
    model = merge(
        default_fringe_model();
        phase = (;
            rel_delay = GainComponent(Delay(); Ti = GlobalTime(), Feed = ExceptFeed(1)),
            rel_drift = GainComponent(
                Delay(); Ti = PerScan(), Feed = ExceptFeed(1),
                prior = OUPrior(; scale = LogNormal(log(3600.0), 1.0), σ = LogNormal(log(3.0e-11), 2.0))
            ),
        ),
    )
    sol = fit(FringeClosure(; model, gauge = PinAntenna(1)), dets)
    priors = sol.info.priors.rel_drift
    @test dims(priors) == (AntennaName(["A1", "A2", "A3", "A4"]), Gustavo.FeedNode([1]))
    σ = [p.σ for p in parent(priors)[:, 1]]
    @test σ[2] > 5 * maximum(σ[[1, 3, 4]])
    @test sol.info.em_iterations.delay < Stationization().max_em_iterations

    path = tempname()
    save_solution(path, sol)
    @test load_solution(path).info.priors.rel_drift == priors
end

@testset "peak-height densities" begin
    FR = Gustavo.Fring
    trapz(f, xs) = sum((f(xs[i]) + f(xs[i + 1])) / 2 * (xs[i + 1] - xs[i]) for i in firstindex(xs):(lastindex(xs) - 1))
    for n in (1.0, 9.0, 696.0)
        p0(s) = exp(FR._log_noise_peak_density(s, n))
        @test trapz(p0, range(1.0e-6, 12.0; length = 120_001)) ≈ 1 atol = 1.0e-6
        for s in (3.0, 5.0, 6.5)
            @test trapz(p0, range(s, 14.0; length = 100_001)) ≈ 1 - (1 - exp(-s^2 / 2))^n rtol = 1.0e-6
        end
    end
    for ρmax in (3.0, 50.0)
        p1(s) = exp(FR._log_signal_peak_density(s, ρmax))
        @test trapz(p1, range(1.0e-6, ρmax + 15; length = 20_001)) ≈ 1 atol = 1.0e-4
    end
    @test_throws "trial count of at least 1, got 0.5" FR._log_noise_peak_density(5.0, 0.5)
    @test_throws "peak SNR must be positive and finite, got 0.0" FR._log_noise_peak_density(0.0, 10.0)
    @test_throws "upper bound above 1, got 1.0" FR._log_signal_peak_density(0.5, 1.0)
    @test_throws "below the largest detection SNR in the system, 8.0" FR._peak_log_densities([5.0, 8.0], [10.0, 10.0], 7.0)
end

# The detections `dets` with the layers of each cell `edit(k, d, a, b, f)`
# names, for scan `k`'s stack `d`, set to its values, and a new `snr`'s `pfa`
# that of its search.
function _with_cells(edit, dets)
    edited = deepcopy(dets)
    for (k, d) in pairs(edited), (a, b) in lookup(d, AntennaPair), f in lookup(d, FeedPair)
        new = edit(k, d, a, b, f)
        isnothing(new) && continue
        cell = (AntennaPair(At((a, b))), FeedPair(At(f)))
        for (layer, v) in pairs(new)
            d[layer][cell...] = v
        end
        haskey(new, :snr) && (d.pfa[cell...] = Gustavo.Fring.fringe_pfa(new.snr, metadata(d).ncells))
    end
    return edited
end

_fringe_delays(sol) = parent(FP.fringe_antenna_solutions(sol).delay)

@testset "a peak-height mixture classes noise peaks as noise" begin
    ps, _ = _build_fringe_ps(; nscans = 4, noise = 1.0, eltype = ComplexF64)
    dets = fit(FringeSearch(), ps)
    for d in dets
        m = metadata(d)
        @test m.search_cells * length(lookup(d, AntennaPair)) * length(lookup(d, FeedPair)) == m.ncells
    end
    rng = StableRNG(7)
    # Half the cross-hand cells hold a noise peak anywhere in the windows, its
    # SNR the largest of its search's cells under noise.
    noisy = Set(
        (k, a, b, f) for (k, d) in pairs(dets) for (a, b) in lookup(d, AntennaPair) for f in lookup(d, FeedPair)
            if f[1] != f[2] && rand(rng) < 0.5
    )
    anywhere(rng, (lo, hi)) = lo + (hi - lo) * rand(rng)
    noise_peak(rng, n) = sqrt(-2 * log(-expm1(log(rand(rng)) / n)))
    peaks = _with_cells(dets) do k, d, a, b, f
        (k, a, b, f) in noisy || return nothing
        m = metadata(d)
        (; delay = anywhere(rng, m.search.delay_window), rate = anywhere(rng, m.search.rate_window), snr = noise_peak(rng, m.search_cells))
    end
    dropped = _with_cells((k, d, a, b, f) -> (k, a, b, f) in noisy ? (; valid = false) : nothing, dets)
    closure = Stationization(; loss = OutlierMixture(; peak_height = true))
    @test all(d -> all(>(closure.pfa_max), d.pfa[d.snr .< 6]), peaks)
    sol = fit(FringeClosure(; gauge = PinAntenna(1), closure), peaks)
    clean = fit(FringeClosure(; gauge = PinAntenna(1), closure), dropped)
    @test isempty(sol.info.faults.scan)
    ndifferent = sum(d -> count(f -> f[1] != f[2], lookup(d, FeedPair)) * length(lookup(d, AntennaPair)), dets)
    @test sol.info.mixture.delay.different_feed.noise_fraction ≈ length(noisy) / ndifferent atol = 0.01
    @test _fringe_delays(sol) ≈ _fringe_delays(clean) atol = 1.0e-12
end

@testset "a peak-height mixture measures with weak detections" begin
    ps, _ = _build_fringe_ps(; nscans = 4, noise = 1.0, eltype = ComplexF64)
    dets = fit(FringeSearch(), ps)
    mbd = FP.fringe_antenna_solutions(fit(FringeClosure(; gauge = PinAntenna(1)), dets)).delay
    # Feed 2 sits `offset` from feed 1 for the whole track. Every detection
    # on A3's feed 2 is weak but one, which errs by 3σ.
    offset = Dict("A1" => 0.0, "A2" => 1.0e-9, "A3" => 2.0e-9, "A4" => -1.0e-9)
    τ(k, a, f) = mbd[Gustavo.Scan(k), AntennaName(At(a)), Feed(At(1))] + (f == 2 ? offset[a] : 0.0)
    σ(d, snr) = Gustavo.Fring._sigma_stat(:delay, snr, metadata(d).freq_rms, metadata(d).time_rms)
    rng = StableRNG(11)
    anchor = (1, ("A1", "A3"), (2, 2))
    weak = _with_cells(dets) do k, d, a, b, f
        delay = τ(k, a, f[1]) - τ(k, b, f[2])
        ((a == "A3" && f[1] == 2) || (b == "A3" && f[2] == 2)) || return (; delay, snr = d.snr[AntennaPair(At((a, b))), FeedPair(At(f))])
        (k, (a, b), f) == anchor && return (; delay = delay + 3 * σ(d, 7.0), snr = 7.0)
        snr = 4.5 + rand(rng)
        (; delay = delay + σ(d, snr) * randn(rng), snr)
    end
    dropped = _with_cells(weak) do k, d, a, b, f
        d.pfa[AntennaPair(At((a, b))), FeedPair(At(f))] > Stationization().pfa_max ? (; valid = false) : nothing
    end
    @test sum(d -> count(>(Stationization().pfa_max), d.pfa), weak) == 4 * 3 * 2 - 1
    model = default_fringe_model(; rel_time = GlobalTime())
    err(closure, dets) = (d = _fringe_delays(fit(FringeClosure(; model, gauge = PinAntenna(1), closure), dets)); d[1, 3, 2] - d[1, 3, 1] - offset["A3"])
    peak = abs(err(Stationization(; loss = OutlierMixture(; peak_height = true)), weak))
    default = abs(err(Stationization(; loss = OutlierMixture()), weak))
    alone = abs(err(Stationization(; loss = OutlierMixture(; peak_height = true)), dropped))
    @test peak < σ(dets[1], 7.0)
    @test peak < default / 3
    @test peak < alone / 3
end

@testset "a peak-height mixture reports a faulty baseline" begin
    ps, _ = _build_fringe_ps(; nscans = 4, noise = 1.0, eltype = ComplexF64)
    dets = fit(FringeSearch(), ps)
    # Every detection on A2–A3 sits 5 ns off.
    faulty = _with_cells(dets) do k, d, a, b, f
        (a, b) == ("A2", "A3") || return nothing
        (; delay = d.delay[AntennaPair(At((a, b))), FeedPair(At(f))] + 5.0e-9)
    end
    dropped = _with_cells((k, d, a, b, f) -> (a, b) == ("A2", "A3") ? (; valid = false) : nothing, dets)
    closure = Stationization(; loss = OutlierMixture(; peak_height = true))
    sol = @test_logs (:warn, r"detections the delay solution finds faulty:[\s\S]*A2 feed 1, same-feed detections: 4 of 12 faults, median offset (4\.9|5\.0)\d* ns") match_mode = :any fit(
        FringeClosure(; gauge = PinAntenna(1), closure), faulty,
    )
    faults = sol.info.faults
    delay = faults.type .=== :delay
    @test count(delay) == 16
    @test all(==(("A2", "A3")), zip(faults.antenna_a[delay], faults.antenna_b[delay]))
    @test sort!(unique(faults.scan[delay])) == ["1", "2", "3", "4"]
    @test all(>(1 / 2), faults.probability)
    @test all(r -> abs(r - 5.0e-9) < 3.0e-10, faults.residual[delay])
    @test sol.info.mixture.delay.same_feed.fault_fraction ≈ 8 / 48 atol = 0.01
    @test sol.info.mixture.delay.same_feed.outlier_fraction ≈ 8 / 48 atol = 0.01
    clean = fit(FringeClosure(; gauge = PinAntenna(1), closure), dropped)
    @test _fringe_delays(sol) ≈ _fringe_delays(clean) atol = 1.0e-12

    path = tempname()
    save_solution(path, sol)
    @test load_solution(path).info.faults == faults

    uncounted = [DimensionalData.rebuild(d; metadata = Base.structdiff(metadata(d), NamedTuple{(:search_cells,)})) for d in faulty]
    @test_throws "records no `search_cells`" fit(FringeClosure(; gauge = PinAntenna(1), closure), uncounted)
end

@testset "a row whose weight underflows to zero still has its variance read" begin
    # Along the chain A1–A2–A3–A4–A5 the factor has no fill, so only the A2–A5
    # detections, 0.5 µs off and so at weight zero, relate A2 and A5.
    ps, _ = _build_fringe_ps(; nant = 5, nscans = 2, noise = 1.0, eltype = ComplexF64)
    dets = fit(FringeSearch(), ps)
    chain = [("A1", "A2"), ("A2", "A3"), ("A3", "A4"), ("A4", "A5")]
    far = _with_cells(dets) do k, d, a, b, f
        (a, b) == ("A2", "A5") && return (; delay = d.delay[AntennaPair(At((a, b))), FeedPair(At(f))] + 5.0e-7)
        (a, b) in chain ? nothing : (; valid = false)
    end
    for loss in (OutlierMixture(), OutlierMixture(; peak_height = true))
        sol = fit(FringeClosure(; gauge = PinAntenna(1), closure = Stationization(; loss)), far)
        @test all(isfinite, _fringe_delays(sol))
    end
end
