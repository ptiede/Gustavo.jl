# ── A scan group's sums, and the solvers that read it ────────────────────────
#
# The bandpass and adhoc kernels sum each member of a scan group by label; each
# solver fits once per group.

@isdefined(_build_fringe_ps) || include("synthetic_ps.jl")
@isdefined(CAL) || const CAL = Gustavo.Calibration
@isdefined(FP) || const FP = Gustavo.Fring

function _swap_baselines(ms)
    a1, a2 = ms[:baseline_antenna1_name], ms[:baseline_antenna2_name]
    ms[:baseline_antenna1_name] = a2
    ms[:baseline_antenna2_name] = a1
    return ms
end

@testset "weighted_sums reduces named dimensions" begin
    rng = MersenneTwister(21)
    axs = (
        Polarization(["RR", "RL", "LR", "LL"]), Frequency([1.0e9, 1.1e9, 1.2e9]),
        BaselineID(0:4), Ti([0.0, 10.0]),
    )
    V = DimArray(randn(rng, ComplexF32, 4, 3, 5, 2), axs)
    W = DimArray(rand(rng, Float32, 4, 3, 5, 2), axs)
    F = DimArray(rand(rng, 4, 3, 5, 2) .< 0.2, axs)
    W[1, 1, 1, 1] = 0
    V[2, 2, 2, 2] = NaN
    ok = @. !F & (W > 0) & isfinite(V)
    for d in (Frequency, Ti, (Frequency, Ti))
        wv, ws = FP.weighted_sums(V, W, F; dims = d)
        @test dims(wv) == DimensionalData.otherdims(V, d)
        @test eltype(wv) == ComplexF32 && eltype(ws) == Float32
        @test parent(wv) ≈ dropdims(sum(ifelse.(parent(ok), parent(W) .* parent(V), 0); dims = DimensionalData.dimnum(V, d)); dims = DimensionalData.dimnum(V, d))
        @test parent(ws) ≈ dropdims(sum(ifelse.(parent(ok), parent(W), 0); dims = DimensionalData.dimnum(V, d)); dims = DimensionalData.dimnum(V, d))
    end
    # Layers are read by name, so their storage order is free.
    Wp = permutedims(W, (Ti, BaselineID, Frequency, Polarization))
    @test FP.weighted_sums(V, Wp, F; dims = Frequency) == FP.weighted_sums(V, W, F; dims = Frequency)
    @test_throws DimensionMismatch FP.weighted_sums(V, set(W, Ti => [0.0, 20.0]), F; dims = Frequency)
    @test_throws "a layer has 3 dimensions" FP.weighted_sums(V, W[Ti = 1], F; dims = Frequency)

    # The per-cell loop is compiled for the reduced dimensions: a call allocates
    # its outputs, not a dispatch per cell.
    big = (
        Polarization(["RR", "RL", "LR", "LL"]), Frequency(1.0e9 .+ (0:31) .* 1.0e6),
        BaselineID(0:9), Ti(0.0:10.0:190.0),
    )
    Vb = DimArray(randn(rng, ComplexF32, 4, 32, 10, 20), big)
    Wb = DimArray(rand(rng, Float32, 4, 32, 10, 20), big)
    Fb = DimArray(falses(4, 32, 10, 20), big)
    for d in (Frequency, Ti)
        FP.weighted_sums(Vb, Wb, Fb; dims = d)
        @test @allocated(FP.weighted_sums(Vb, Wb, Fb; dims = d)) < sizeof(parent(Vb))
    end
end

@testset "per-AP sums by label" begin
    ps, _ = _build_fringe_ps(; nant = 4, nspw = 3, nchan = 4, ntime = 5, nscans = 2)
    geom = CAL.DataGeometry(ps)
    group = first(values(DimensionalData.groupby(ps, XRadio.ByScan())))
    exec = SerialScheduler()
    s = FP._ap_sums(group, geom; executor = exec)
    index = Dict(n => i for (i, n) in pairs(geom.antennas))
    @test issorted(lookup(s.rbar, FP.AntennaPair); by = ((a, b),) -> (index[a], index[b]))
    @test lookup(s.rbar, FP.FeedPair) == [(1, 1), (1, 2), (2, 1), (2, 2)]
    @test lookup(s.rbar, Ti) == geom.times[s.ti]
    @test eltype(s.rbar) == ComplexF32 && eltype(s.wbar) == Float32

    # Each member's sums land on its own labels: the group total over members
    # equals the per-member totals.
    tot = sum(FP.weighted_sums(FP._member_layers(ms)...; dims = Frequency)[1] |> sum for ms in values(group))
    @test sum(s.rbar) ≈ tot

    # The order members are stored in does not change the sums.
    rev = XRadio.ProcessingSet(OrderedDict(reverse(collect(pairs(group)))), DimensionalData.metadata(group))
    @test FP._ap_sums(rev, geom; executor = exec).rbar == s.rbar

    members = OrderedDict(pairs(group))
    k = first(keys(members))
    members[k] = _swap_baselines(read(members[k]))
    swapped = XRadio.ProcessingSet(members, DimensionalData.metadata(group))
    @test_throws "stored in both orders" FP._ap_sums(swapped, geom; executor = exec)
    @test_throws "holds no Measurement Sets" FP._ap_sums(
        XRadio.ProcessingSet(OrderedDict{Symbol, XRadio.MeasurementSet}()), geom; executor = exec,
    )
end

@testset "per-group solvers on a ProcessingSet" begin
    rng = MersenneTwister(5)
    nant, nspw, nchan = 4, 2, 8
    bp = 0.3 .* randn(rng, nant, 2, nspw * nchan)
    ps, _ = _build_fringe_ps(; nant, nspw, nchan, ntime = 6, nscans = 3, bandpass = bp, seed = 3)
    serial = ExecutionConfig(inner_executor = SerialScheduler())
    wide = ExecutionConfig(outer_executor = DynamicScheduler(), inner_executor = DynamicScheduler(; nchunks = 4))
    gauge = PinAntenna(1)
    # The adhoc fit stops within a tenth of a standard error (about 1e-3 rad
    # here), and the executors' summation orders move where.
    for (solver, atol) in ((Bandpass(; model = _bandpass_model(), gauge), 1.0e-12), (Adhoc(; gauge), 1.0e-3))
        a = fit(solver, ps; exec = serial)
        b = fit(solver, ps; exec = wide)
        @test map(c -> (c.path, c.component), a.components) == map(c -> (c.path, c.component), b.components)
        @test all(zip(a.components, b.components)) do (ca, cb)
            all(isapprox.(parent(ca.params), parent(cb.params); rtol = 1.0e-8, atol, nans = true))
        end
        @test a.info.nscans == 3
    end
    @test fit(Bandpass(; model = _bandpass_model(), gauge), ps).info.sources == ["SRC1"]

    # The adhoc solver reports each track's resolved priors, per observable,
    # one `Ti` per scan.
    info = fit(Adhoc(; gauge, strategy = MAPSource()), ps).info
    @test keys(info.priors) == (:phase, :logamp)
    for pr in values(info.priors)
        @test DimensionalData.name(dims(pr)) == (:AntennaName, :Feed, :Ti)
        @test size(pr, Ti) == 3 && issorted(lookup(pr, Ti))
        fitted = filter(!isnothing, vec(parent(pr)))
        @test !isempty(fitted)
        @test all(p -> p isa OUPrior && CAL.is_fixed_hyper(p.scale) && CAL.is_fixed_hyper(p.σ), fitted)
        # Feed-common model: both feeds of a station share one track and its prior.
        @test isequal(parent(pr[Feed = 1]), parent(pr[Feed = 2]))
    end
end

# Each scan's visibilities rotated by its own phase per baseline, as a source
# phase that changes from scan to scan.
function _offset_scans(ps, seed)
    rng = MersenneTwister(seed)
    members = OrderedDict{Symbol, XRadio.MeasurementSet}()
    for group in values(DimensionalData.groupby(ps, XRadio.ByScan()))
        φ = 2π .* rand(rng, length(XRadio.baselines(first(values(group)))))
        for (k, ms) in pairs(group)
            m = read(ms)
            V = copy(m[:visibility])
            for bi in axes(V, BaselineID)
                view(V, BaselineID(bi)) .*= cis(Float32(φ[bi]))
            end
            m[:visibility] = V
            members[k] = m
        end
    end
    return XRadio.ProcessingSet(members, DimensionalData.metadata(ps))
end

@testset "Bandpass is unchanged by a per-scan phase offset" begin
    rng = MersenneTwister(5)
    ps, _ = _build_fringe_ps(;
        nant = 4, nspw = 2, nchan = 8, ntime = 6, nscans = 3,
        bandpass = 0.3 .* randn(rng, 4, 2, 16), seed = 3,
    )
    solver = Bandpass(; model = _bandpass_model(), gauge = PinAntenna(1))
    solved_θ(sol) = vcat((vec(parent(c.params)) for c in sol.components)...)
    θ = solved_θ(fit(solver, ps))
    θoff = solved_θ(fit(solver, _offset_scans(ps, 4)))
    @test maximum(abs, θoff .- θ) < 1.0e-6
end

@testset "bandpass sums by label" begin
    rng = MersenneTwister(5)
    ps, _ = _build_fringe_ps(;
        nant = 4, nspw = 2, nchan = 8, ntime = 6, nscans = 3,
        bandpass = 0.3 .* randn(rng, 4, 2, 16), seed = 3,
    )
    geom = CAL.DataGeometry(ps)
    groups = collect(values(DimensionalData.groupby(ps, XRadio.ByScan())))
    members = [ms for g in groups for ms in values(g)]
    cross = [p for ms in members for p in FP._member_antenna_pairs(ms) if p[1] != p[2]]
    antennas = FP._canonical_antenna_pairs(cross, geom)
    feeds = sort!(unique!([f for ms in members for f in feed_pairs(ms)]))
    exec = SerialScheduler()

    rl, wl = FP.accumulate_bandpass(first(groups), geom, antennas, feeds; executor = exec)
    @test lookup(rl, FP.AntennaPair) == antennas
    @test lookup(rl, FP.FeedPair) == feeds
    @test lookup(rl, Frequency) == geom.channel_freqs
    @test eltype(rl) == ComplexF32 && eltype(wl) == Float32
    tot = sum(first(groups)) do ms
        wv, _ = FP.weighted_sums(FP._member_layers(ms)...; dims = Ti)
        autos = [a == b for (a, b) in FP._member_antenna_pairs(ms)]
        sum(wv[BaselineID = .!autos])
    end
    @test sum(rl) ≈ tot

    # A scan holding only the parallel hands lines up with the full set's labels:
    # its cross-hand rows stay empty and the rest are unchanged.
    parallel = XRadio.ProcessingSet(
        OrderedDict(k => read(ms)[Polarization = At(["RR", "LL"])] for (k, ms) in pairs(first(groups))),
        DimensionalData.metadata(first(groups)),
    )
    rp, wp = FP.accumulate_bandpass(parallel, geom, antennas, feeds; executor = exec)
    @test dims(rp) == dims(rl)
    @test all(iszero, wp[FeedPair = At([(1, 2), (2, 1)])])
    @test rp[FeedPair = At([(1, 1), (2, 2)])] == rl[FeedPair = At([(1, 1), (2, 2)])]

    # The same signal stored with every window running down in frequency gives
    # the same sums on the same sorted channel axis.
    kw = (; nant = 4, nspw = 2, nchan = 8, ntime = 6, nscans = 1, seed = 5)
    up, _ = _build_fringe_ps(; kw..., spw_origins = [230.0e9, 230.1e9], chan_bw = 2.0e6)
    down, _ = _build_fringe_ps(; kw..., spw_origins = [230.014e9, 230.114e9], chan_bw = -2.0e6)
    function group_sums(data)
        g = CAL.DataGeometry(data)
        ms = collect(values(data))
        pairs = FP._canonical_antenna_pairs([p for m in ms for p in FP._member_antenna_pairs(m) if p[1] != p[2]], g)
        fps = sort!(unique!([f for m in ms for f in feed_pairs(m)]))
        r, w = FP.accumulate_bandpass(data, g, pairs, fps; executor = exec)
        return (; g, r, w, ap = FP._ap_sums(data, g; executor = exec))
    end
    su, sd = group_sums(up), group_sums(down)
    @test all(m -> issorted(XRadio.frequencies(m); rev = true), values(down))
    @test sd.g.channel_freqs ≈ su.g.channel_freqs
    @test issorted(sd.g.channel_freqs)
    @test parent(sd.r) ≈ parent(su.r)
    @test parent(sd.w) ≈ parent(su.w)
    @test parent(sd.ap.rbar) ≈ parent(su.ap.rbar)
    @test parent(sd.ap.wbar) ≈ parent(su.ap.wbar)

    @test_throws "stored in both orders" FP._canonical_antenna_pairs([("A1", "A2"), ("A2", "A1")], geom)
    @test_throws "not among the geometry's antennas" FP._canonical_antenna_pairs([("A1", "Z9")], geom)
end
