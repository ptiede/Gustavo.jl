# The adhoc solve with the station phases integrated out (`MarginalizePhases`).
# Standalone-runnable and included from runtests.jl.

using Gustavo
using Test
using Random
using Statistics: mean, std
using Gustavo.DimensionalData: At, DimArray, Ti, dims, lookup
using Distributions: LogNormal, Normal

@isdefined(adhoc_sums) || include("test_adhoc.jl")
@isdefined(_build_fringe_ps) || include("synthetic_ps.jl")

const WALK = RandomWalkPrior(; σ = LogNormal(log(0.17), 1.0))
phase_only(; feed = SharedFeeds(), phase = WALK) = FRa.default_adhoc_model(; feed, phase, logamp = nothing)
marginal_adhoc(r, w, names; gauge = PinAntenna(1), model = phase_only(), source = ConstantSource(ScanPower()), strategy = MarginalizePhases(), kw...) =
    FRa.solve_adhoc(r, w, names; gauge, model, source, strategy, kw...)

# The fraction of the amplitude of feed pair `(f, f)` that the solved phases
# leave on a scan average, over the APs both stations have data.
function amplitude_kept(sol, screen; f = 1)
    φ = parent(sol.phase)[:, f, :]
    return map(all_bl_a(size(screen, 1))) do (a, b)
        left = filter(isfinite, (screen[a, f, :] .- screen[b, f, :]) .- (φ[a, :] .- φ[b, :]))
        abs(mean(cis, left))
    end
end

# The smoother of a phase's random walk on a grid of `n` phases, exact as `n`
# grows: `E[e^{iφ}]` per sample and the log normalizer.
function grid_smoother(y, v, n = 720)
    φ = 2π .* (0:(n - 1)) ./ n
    kernel(v) = [sum(exp(-(φ[i] - φ[j] + 2π * k)^2 / 2v) for k in -4:4) / sqrt(2π * v) * 2π / n for i in 1:n, j in 1:n]
    like = [exp(real(conj(y[t]) * cis(φ[i]))) for i in 1:n, t in eachindex(y)]
    forward = similar(like)
    p, logZ = fill(1 / n, n), 0.0
    for t in eachindex(y)
        t > 1 && (p = kernel(v[t - 1]) * p)
        p = p .* like[:, t]
        logZ += log(sum(p))
        p ./= sum(p)
        forward[:, t] = p
    end
    back, m = ones(n), zeros(ComplexF64, length(y))
    for t in reverse(eachindex(y))
        q = forward[:, t] .* back
        m[t] = sum(q .* cis.(φ)) / sum(q)
        t > 1 && (back = kernel(v[t - 1]) * (back .* like[:, t]); back ./= sum(back))
    end
    return m, logZ
end

@testset "von Mises random-walk step" begin
    A = FRa._resultant_length
    for κ in (1.0e-6, 1.0e-2, 0.5, 3.0, 40.0, 999.0, 1001.0, 1.0e6), v in (1.0e-6, 1.0e-2, 0.5, 4.0)
        η = FRa._random_walk_step(κ * cis(0.7), v)
        @test angle(η) ≈ 0.7
        @test A(abs(η)) ≈ A(κ) * exp(-v / 2) rtol = 1.0e-6
    end
    @test FRa._random_walk_step(3.0 + 0im, 0.0) == 3
    @test FRa._random_walk_step(0.0im, 0.1) == 0
    @test FRa._random_walk_step(3.0 + 0im, 1.0e4) == 0
end

@testset "von Mises smoother against an exact phase grid, snr $snr" for snr in (0.3, 1.0, 3.0)
    rng = Xoshiro(3)
    nt, σ = 60, 0.3
    Δt = fill(1.0, nt - 1)
    Δt[30] = 10.0
    φ = cumsum([1.0; σ .* sqrt.(Δt) .* randn(rng, nt - 1)])
    y = snr .* (snr .* cis.(φ) .+ complex.(randn(rng, nt), randn(rng, nt)))
    y[40:45] .= 0
    α, m = zeros(ComplexF64, nt), zeros(ComplexF64, nt)
    logZ = FRa._phase_filter!(α, y, Δt, σ)
    FRa._phase_smoother!(m, α, y, Δt, σ)
    exact, logZ_exact = grid_smoother(y, σ^2 .* Δt)
    @test maximum(abs, m .- exact) < 0.1
    @test logZ ≈ logZ_exact atol = 0.02 * nt
end

@testset "MarginalizePhases keeps the signal and adds none" begin
    # An unpolarized source: the cross-hands hold noise alone. Started from zero
    # phases, the walks turn through many radians over the scan.
    nant, nap, step = 6, 400, 0.17
    kept, cross = Float64[], Float64[]
    for seed in 1:4
        rng = Xoshiro(seed)
        screen = walk_screen(rng, nant, nap; step)
        r, w, names = adhoc_sums(screen; σ = 2.0, rng, x = 2π .* rand(rng, 15, 4), feed_amp = [1.0, 0.0, 0.0, 1.0])
        sol = marginal_adhoc(r, w, names)
        append!(kept, amplitude_kept(sol, screen))
        φ = parent(sol.phase)[:, 1, :]
        for (bi, (a, b)) in pairs(all_bl_a(nant)), p in 2:3
            N, W = sum(r[bi, p, :] .* cis.(φ[b, :] .- φ[a, :])), sum(w[bi, p, :])
            push!(cross, abs2(N) / 2W)
        end
        @test maximum(sol.power[:, 2:3]) < 0.01
        @test all(0.1 .< sol.power[:, [1, 4]] .< 2)
    end
    @test minimum(kept) > 0.9
    # `|N|²/2W` of noise alone is exponential with mean 1.
    @test mean(cross) ≈ 1 atol = 4 / sqrt(length(cross))
end

@testset "MarginalizePhases: the corrected data do not depend on the gauge" begin
    rng = Xoshiro(8)
    screen = walk_screen(rng, 5, 60)
    r, w, names = adhoc_sums(screen; σ = 0.5, rng)
    pinned, other, centered = (marginal_adhoc(r, w, names; gauge) for gauge in (PinAntenna(1), PinAntenna(3), ZeroSumPhase()))
    φ = parent(pinned.phase)
    @test maximum(abs, φ[1, :, :]) < 1.0e-12
    @test maximum(abs, parent(other.phase)[3, :, :]) < 1.0e-12
    @test maximum(abs, sum(parent(centered.phase)[:, 1, :]; dims = 1)) < 1.0e-10
    for sol in (other, centered)
        ψ = parent(sol.phase)
        @test maximum(abs, (φ .- φ[1:1, :, :]) .- (ψ .- ψ[1:1, :, :])) < 1.0e-10
    end
end

@testset "MarginalizePhases: hyperparameters and report" begin
    rng = Xoshiro(9)
    screen = walk_screen(rng, 5, 300)
    r, w, names = adhoc_sums(screen; σ = 0.2, rng)
    sol = marginal_adhoc(r, w, names)
    @test all(p -> 0.07 < p.σ < 0.13, sol.phase_prior)
    @test all(isnothing, sol.logamp_prior)
    @test all(x -> 0.9 < x <= 1, sol.resultant)
    fixed = marginal_adhoc(r, w, names; model = phase_only(; phase = RandomWalkPrior(; σ = 0.1)))
    @test all(p -> p.σ ≈ 0.1, fixed.phase_prior)
    @test minimum(amplitude_kept(fixed, screen)) > 0.98

    # A table of source powers is used as given; a term of zero power drops out.
    table = power_table(r, fp -> fp[1] == fp[2] ? 0.5 : 0.0)
    given = marginal_adhoc(r, w, names; source = ConstantSource(table), field = "SRC")
    @test parent(given.power) == parent(table["SRC"])
    parallel = [1, 4]
    alone = marginal_adhoc(r[:, parallel, :], w[:, parallel, :], names; source = ConstantSource(table), field = "SRC")
    @test maximum(abs, parent(given.phase) .- parent(alone.phase)) < 1.0e-8
    @test_throws "no entry for source OTHER" marginal_adhoc(r, w, names; source = ConstantSource(table), field = "OTHER")
end

@testset "MarginalizePhases: no signal" begin
    r, w, names = adhoc_sums(zeros(4, 2, 100); amp = 0.0, σ = 1.0, rng = Xoshiro(10))
    sol = marginal_adhoc(r, w, names)
    @test maximum(sol.power) < 0.05
    @test maximum(sol.resultant) < 0.5
    @test all(isfinite, sol.phase)
end

@testset "MarginalizePhases: source powers by receptor type" begin
    # Station 1 observes linear feeds and the others circular ones; the products
    # of station 1 hold another power than the others' parallel hands.
    rng = Xoshiro(12)
    screen = walk_screen(rng, 5, 200)
    r, w, names = adhoc_sums(screen; σ = 0.5, rng)
    receptors = [a == 1 ? ("X", "Y")[f] : ("R", "L")[f] for f in 1:2, a in 1:5]
    P = marginal_adhoc(r, w, names; receptors).power
    at(a, b, fp) = P[FRa.AntennaPair(At(("S$a", "S$b"))), FRa.FeedPair(At(fp))]
    @test at(2, 3, (1, 2)) == at(3, 4, (2, 1)) == at(2, 5, (1, 2))
    @test at(1, 2, (1, 1)) == at(1, 5, (1, 1))
    @test length(unique(P)) == 7
    # A power does not depend on the order in which a station pair is stored.
    swapped = [(2, 1), (1, 3), (1, 4), (1, 5), (2, 3), (2, 4), (2, 5), (3, 4), (3, 5), (4, 5)]
    rs, ws = copy(r), copy(w)
    for p in 1:4
        q = (1, 3, 2, 4)[p]
        rs[1, q, :] .= conj.(r[1, p, :])
        ws[1, q, :] .= w[1, p, :]
    end
    rename(x) = DimArray(parent(x), (FRa._antenna_pair_dim([("S$a", "S$b") for (a, b) in swapped]), Base.tail(dims(x))...))
    stored = marginal_adhoc(rename(rs), rename(ws), names; receptors)
    plain = marginal_adhoc(r, w, names; receptors)
    @test maximum(abs, parent(stored.phase) .- parent(plain.phase)) < 0.05
    @test sort(unique(stored.power)) ≈ sort(unique(plain.power)) rtol = 0.05
end

# The log-amplitudes of `sol` and the truth `η` over `(station, feed, AP)`, each
# track's mean over the APs taken out.
centered(x) = x .- mean(x; dims = 3)
with_amplitudes(; feed = SharedFeeds(), logamp = FRa.default_adhoc_logamp_prior()) = FRa.default_adhoc_model(; feed, phase = WALK, logamp)

@testset "MarginalizePhases: constant amplitudes stay constant" begin
    for seed in 1:3
        rng = Xoshiro(seed)
        screen = walk_screen(rng, 6, 300; step = 0.17)
        r, w, names = adhoc_sums(screen; σ = 1 / 0.3, rng)
        sol = marginal_adhoc(r, w, names; model = with_amplitudes())
        @test std(centered(parent(sol.logamp))) < 0.03
        alone = marginal_adhoc(r, w, names)
        @test mean(amplitude_kept(sol, screen)) ≈ mean(amplitude_kept(alone, screen)) atol = 0.01
    end
end

@testset "MarginalizePhases: log-amplitudes under every prior" begin
    rng = Xoshiro(21)
    nant, nap = 5, 240
    screen = walk_screen(rng, nant, nap)
    η = [0.3 * sin(2π * t / 80 + a + (f == 2)) for a in 1:nant, f in 1:2, t in 1:nap]
    shared = repeat(η[:, 1:1, :], 1, 2, 1)
    priors = (
        FRa.default_adhoc_logamp_prior(), OUPrior(; scale = 30.0, σ = 0.3), IIDPrior(0.3),
        RandomWalkPrior(; σ = LogNormal(log(0.02), 1.0), init = Normal(0.0, 0.5)),
        CARMAPrior(; ar = (RealRoot(; scale = LogNormal(log(60.0), 1.0)), ComplexRoots(; period = 80.0, scale = 60.0)), σ = 0.3),
    )
    for logamp in priors, (feed, truth) in ((SharedFeeds(), shared), (PerFeed(), η))
        r, w, names = adhoc_sums(screen; σ = 0.2, rng = Xoshiro(22), η = truth)
        sol = marginal_adhoc(r, w, names; model = with_amplitudes(; feed, logamp))
        @test std(centered(parent(sol.logamp)) .- centered(truth)) < 0.1
        @test all(p -> typeof(p).name === typeof(logamp).name, sol.logamp_prior)
        @test minimum(amplitude_kept(sol, screen)) > 0.98
    end
end

@testset "MarginalizePhases: a station off source" begin
    rng = Xoshiro(23)
    screen = walk_screen(rng, 6, 300; step = 0.17)
    η = zeros(size(screen))
    η[2, :, 150:200] .= log(0.1)
    r, w, names = adhoc_sums(screen; σ = 1.0, rng, η)
    sol = marginal_adhoc(r, w, names; model = with_amplitudes())
    ℓ = parent(sol.logamp)[:, 1, :]
    @test mean(ℓ[2, 155:195]) < mean(ℓ[2, 1:140]) - 1
    @test all(a -> abs(mean(ℓ[a, 155:195]) - mean(ℓ[a, 1:140])) < 0.2, [1, 3, 4, 5, 6])
end

@testset "MarginalizePhases: warnings with amplitudes" begin
    r, w, names = adhoc_sums(walk_screen(Xoshiro(1), 4, 50); σ = 0.3)
    model = with_amplitudes()
    @test_logs (:warn, r"log-amplitudes are not fit") (:warn, r"did not converge in 4 sweeps") marginal_adhoc(
        r, w, names; model, strategy = MarginalizePhases(; tolerance = 1.0e-12, max_sweeps = 4),
    )
    r, w, names = adhoc_sums(walk_screen(Xoshiro(2), 2, 50); σ = 0.1)
    @test_logs (:warn, r"no odd loop") match_mode = :any marginal_adhoc(r, w, names; model)
end

@testset "MarginalizePhases: a track per feed" begin
    rng = Xoshiro(13)
    screen = walk_screen(rng, 5, 200; perfeed = true)
    r, w, names = adhoc_sums(screen; σ = 0.3, rng)
    sol = marginal_adhoc(r, w, names; model = phase_only(; feed = PerFeed()))
    @test minimum(amplitude_kept(sol, screen; f = 1)) > 0.97
    @test minimum(amplitude_kept(sol, screen; f = 2)) > 0.97
    @test parent(sol.phase)[2, 1, :] != parent(sol.phase)[2, 2, :]
end

@testset "MarginalizePhases: missing data" begin
    rng = Xoshiro(14)
    screen = walk_screen(rng, 6, 120)
    # Station 2 is off source for a while, and the reference for the end.
    off(a, t) = (a == 2 && 40 <= t <= 60) || (a == 1 && t > 100)
    r, w, names = adhoc_sums(screen; σ = 0.3, rng, drop = off)
    sol = marginal_adhoc(r, w, names)
    @test all(isnan, parent(sol.phase)[2, :, 40:60])
    @test all(isnan, parent(sol.resultant)[2, :, 40:60])
    @test count(isnan, sol.phase) == 2 * (21 + 20)
    @test minimum(amplitude_kept(sol, screen)) > 0.97

    # Two groups of stations that share no baseline are each solved.
    apart = copy(w)
    for (bi, (a, b)) in pairs(all_bl_a(6))
        (a <= 3) == (b <= 3) || (parent(apart)[bi, :, :] .= 0)
    end
    sol = marginal_adhoc(r, apart, names)
    within = [k for (k, (a, b)) in pairs(all_bl_a(6)) if (a <= 3) == (b <= 3)]
    @test minimum(amplitude_kept(sol, screen)[within]) > 0.97
end

@testset "Adhoc defaults follow the strategy" begin
    default = Adhoc()
    @test default.strategy isa MarginalizePhases
    @test default.source == ConstantSource(ScanPower())
    @test default.model == FRa.default_adhoc_model(; strategy = MarginalizePhases())
    @test default.model.phase.adhoc.prior isa RandomWalkPrior
    @test default.hyper_tolerance == 0.1
    profiled = Adhoc(; strategy = MAPSource())
    @test profiled.source == ConstantSource()
    @test profiled.model.phase.adhoc.prior isa OUPrior
    @test profiled.hyper_tolerance == 5.0
end

@testset "MarginalizePhases: refusals" begin
    source, strategy = ConstantSource(ScanPower()), MarginalizePhases()
    model = phase_only()
    @test Adhoc(; model, source, strategy) isa Adhoc
    @test_throws "needs a prior on the source terms" Adhoc(; model, source = ConstantSource(), strategy)
    @test_throws "needs strategy = MarginalizePhases()" Adhoc(; source, strategy = MarginalizeSource())
    @test_throws "needs strategy = MarginalizePhases()" Adhoc(; source, strategy = MAPSource())
    @test_throws "`init` along Ti on the logamp" Adhoc(; model = FRa.default_adhoc_model(; phase = WALK, logamp = WALK), source, strategy)
    for phase in (FRa.default_adhoc_phase_prior(MAPSource()), RandomWalkPrior(; σ = 0.1, init = Normal()), RandomWalkPrior(; order = 2, σ = 0.1), IIDPrior(1.0))
        @test_throws "needs a first-order RandomWalkPrior without an `init`" Adhoc(; model = phase_only(; phase), source, strategy)
    end
    bandpass = GainModel(; phase = (; bandpass = GainComponent(ConstantTerm(); Frequency = ChannelBlocks(1), Ti = PerScan(), prior = IIDPrior(10.0))))
    @test_throws "applies to Adhoc only" Bandpass(; model = bandpass, source, strategy)
    @test_throws "tolerance must be positive" MarginalizePhases(; tolerance = 0)
    @test_throws "max_sweeps must be at least 1" MarginalizePhases(; max_sweeps = 0)
    r, w, names = adhoc_sums(walk_screen(Xoshiro(1), 4, 50); σ = 0.3)
    @test_logs (:warn, r"did not converge in 2 sweeps") marginal_adhoc(r, w, names; strategy = MarginalizePhases(; max_sweeps = 2))
end

@testset "fit(Adhoc(; strategy = MarginalizePhases()), ps)" begin
    ps, truth = _build_fringe_ps(;
        nant = 5, nspw = 2, ntime = 40, nscans = 2, noise = 1.0, feed_common = true, antenna_rate = zeros(5),
        receptor_order = Dict("A2" => ["X", "Y"]),
    )
    flat = _precal(_fringe_fit(ps, FringeClosure(; gauge = PinAntenna(1))), ps)
    sol = fit(Adhoc(; model = phase_only(), source = ConstantSource(ScanPower()), strategy = MarginalizePhases(), gauge = PinAntenna(1)), flat)
    @test sol.info.nscans == 2
    @test size(sol.info.resultant) == (5, 2, 80)
    @test all(x -> 0.9 < x <= 1, sol.info.resultant)
    @test all(p -> p isa RandomWalkPrior, sol.info.priors.phase)
    @test size(sol.info.power) == (10, 4, 2)
    both = fit(Adhoc(; model = with_amplitudes(; feed = PerFeed()), source = ConstantSource(ScanPower()), strategy = MarginalizePhases(), gauge = PinAntenna(1)), flat)
    @test all(p -> p isa OUPrior, both.info.priors.logamp)
    # RR, LL and RL of the circular stations, and four products of A2.
    @test all(k -> length(unique(view(sol.info.power, :, :, k))) == 7, 1:2)
    # The corrected visibilities are steady over each scan.
    corrected = _precal(sol, flat)
    for ms in values(corrected)
        v = dropdims(mean(parent(ms[:visibility]); dims = 2); dims = 2)
        @test minimum(abs.(sum(v; dims = 3)) ./ sum(abs, v; dims = 3)) > 0.95
    end
end
