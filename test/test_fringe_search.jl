# Phase 3 — per-baseline FFT delay/rate fringe search.
# Standalone-runnable and included from runtests.jl.

using Gustavo
using Test
using Random
using Statistics: mean

const FR = Gustavo.Fring
@isdefined(search_plane) || include("plane_search.jl")

# Build a noiseless fringe block V[chan,time] = A·exp(i[φ + 2πτ(f−f0) + 2πṙ(t−t0)]).
function inject_fringe(freqs, times, f0, t0; delay, rate, phase, amp = 1.0)
    V = Matrix{ComplexF64}(undef, length(freqs), length(times))
    for (ti, t) in enumerate(times), (ci, f) in enumerate(freqs)
        V[ci, ti] = amp * cis(phase + 2π * delay * (f - f0) + 2π * rate * (t - t0))
    end
    return V
end

@testset "Fringe search: noiseless delay/rate/phase recovery" begin
    nchan = 64
    Δf = 0.5e6                                  # 0.5 MHz channels
    freqs = 43.0e9 .+ (0:(nchan - 1)) .* Δf
    f0 = mean(freqs)
    nt = 30
    Δt = 1.0                                    # 1 s integrations
    times = (0:(nt - 1)) .* Δt
    t0 = mean(times)

    # Choose injected values well inside the (resolvable, unaliased) windows.
    τ_true = 12.0e-9                            # 12 ns
    ṙ_true = 8.0e-3                             # 8 mHz
    φ_true = 0.7

    V = inject_fringe(freqs, times, f0, t0; delay = τ_true, rate = ṙ_true, phase = φ_true)
    W = ones(size(V))
    det = search_plane(V, W, freqs, times, f0, t0)

    @test det.valid
    # Bin spacing sets the tolerance; quadratic interp pushes well below it.
    @test isapprox(det.delay, τ_true; atol = 1.0e-9)
    @test isapprox(det.rate, ṙ_true; atol = 5.0e-4)
    @test isapprox(rem2pi(det.phase - φ_true, RoundNearest), 0.0; atol = 1.0e-2)
    @test isapprox(det.amp, 1.0; rtol = 1.0e-2)
end

@testset "Fringe search: phase reference at (f0, t0)" begin
    nchan, nt = 48, 20
    Δf, Δt = 1.0e6, 2.0
    freqs = 86.0e9 .+ (0:(nchan - 1)) .* Δf
    times = (0:(nt - 1)) .* Δt
    # Reference at the band edge / first time (NOT the grid center) to exercise
    # the phase rotation from grid origin to (f0, t0).
    f0, t0 = freqs[1], times[1]
    τ, ṙ, φ = -20.0e-9, -6.0e-3, -1.3
    V = inject_fringe(freqs, times, f0, t0; delay = τ, rate = ṙ, phase = φ)
    det = search_plane(V, ones(size(V)), freqs, times, f0, t0)
    @test isapprox(det.delay, τ; atol = 1.0e-9)
    @test isapprox(det.rate, ṙ; atol = 5.0e-4)
    @test isapprox(rem2pi(det.phase - φ, RoundNearest), 0.0; atol = 2.0e-2)
end

@testset "Fringe search: degenerate axes" begin
    # Single time → delay-only (rate must be 0).
    nchan = 64
    freqs = 43.0e9 .+ (0:(nchan - 1)) .* 0.5e6
    f0 = mean(freqs)
    Vmat = inject_fringe(freqs, [0.0], f0, 0.0; delay = 15.0e-9, rate = 0.0, phase = 0.4)
    det = search_plane(Vmat, ones(size(Vmat)), freqs, [0.0], f0, 0.0)
    @test det.rate == 0.0
    @test isapprox(det.delay, 15.0e-9; atol = 1.0e-9)
    @test isapprox(rem2pi(det.phase - 0.4, RoundNearest), 0.0; atol = 2.0e-2)

    # Single channel → rate-only (delay must be 0).
    nt = 40
    times = (0:(nt - 1)) .* 0.5
    t0 = mean(times)
    Vmat2 = inject_fringe([43.0e9], times, 43.0e9, t0; delay = 0.0, rate = 10.0e-3, phase = -0.2)
    det2 = search_plane(Vmat2, ones(size(Vmat2)), [43.0e9], times, 43.0e9, t0)
    @test det2.delay == 0.0
    @test isapprox(det2.rate, 10.0e-3; atol = 5.0e-4)
end

@testset "Fringe search: shape validation" begin
    nchan, nt = 8, 4
    freqs = 43.0e9 .+ (0:(nchan - 1)) .* 0.5e6
    times = collect(0:(nt - 1)) .* 0.5
    V = ones(ComplexF64, nchan, nt)

    f0, t0 = first(freqs), first(times)
    @test_throws DimensionMismatch search_plane(V, ones(nchan, nt - 1), freqs, times, f0, t0)
    @test_throws DimensionMismatch search_plane(V, ones(nchan, nt), freqs, times, f0, t0; flags = falses(nchan, nt - 1))
    @test_throws "a coordinate vector has axes" search_plane(V, ones(nchan, nt), freqs[1:(end - 1)], times, f0, t0)
    @test_throws "a coordinate vector has axes" search_plane(V, ones(nchan, nt), freqs, times[1:(end - 1)], f0, t0)
end

@testset "Fringe search: multi-band gapped frequency axis" begin
    # Two 32-channel bands separated by a gap larger than a band → the search
    # must grid onto a common Δf and still recover the (wide-band) delay.
    Δf = 0.5e6
    band1 = 43.0e9 .+ (0:31) .* Δf
    band2 = 43.0e9 .+ 256 .* Δf .+ (0:31) .* Δf      # gap of ~224 channels
    freqs = vcat(band1, band2)
    f0 = mean(freqs)
    nt = 16
    times = (0:(nt - 1)) .* 1.0
    t0 = mean(times)
    τ, ṙ, φ = 5.0e-9, 4.0e-3, 0.9
    V = inject_fringe(freqs, times, f0, t0; delay = τ, rate = ṙ, phase = φ)
    det = search_plane(V, ones(size(V)), freqs, times, f0, t0)
    @test det.valid
    @test isapprox(det.delay, τ; atol = 1.0e-9)
    @test isapprox(det.rate, ṙ; atol = 5.0e-4)
end

@testset "Fringe search: flagged samples ignored, all-flagged invalid" begin
    nchan, nt = 64, 20
    freqs = 43.0e9 .+ (0:(nchan - 1)) .* 0.5e6
    f0 = mean(freqs)
    times = (0:(nt - 1)) .* 1.0
    t0 = mean(times)
    V = inject_fringe(freqs, times, f0, t0; delay = 9.0e-9, rate = 5.0e-3, phase = 0.1)
    W = ones(size(V))
    # Flag half the channels (and inject garbage there) — result must be unchanged.
    W[1:2:end, :] .= 0.0
    V[1:2:end, :] .= 1.0e6 .* cis(2.3)
    det = search_plane(V, W, freqs, times, f0, t0)
    @test det.valid
    @test isapprox(det.delay, 9.0e-9; atol = 1.5e-9)

    # All flagged → invalid, zeroed detection.
    det0 = search_plane(V, zeros(size(V)), freqs, times, f0, t0)
    @test !det0.valid
    @test det0.snr == 0.0
end

@testset "Fringe search: SNR scaling and threshold" begin
    rng = MersenneTwister(0xF1)
    nchan, nt = 128, 60
    freqs = 43.0e9 .+ (0:(nchan - 1)) .* 0.5e6
    f0 = mean(freqs)
    times = (0:(nt - 1)) .* 1.0
    t0 = mean(times)
    τ, ṙ = 7.0e-9, 3.0e-3

    # Per-sample noise σ; weights = 1/σ². Expected SNR ≈ A·√(N/σ²) = A·√(Σw).
    σ = 0.5
    nsamp = nchan * nt
    A = 1.0
    expected_snr = A * sqrt(nsamp / σ^2)

    snrs = Float64[]
    for trial in 1:8
        V = inject_fringe(freqs, times, f0, t0; delay = τ, rate = ṙ, phase = 0.0, amp = A)
        V .+= σ .* (randn(rng, size(V)) .+ im .* randn(rng, size(V))) ./ sqrt(2)
        W = fill(1 / σ^2, size(V))
        det = search_plane(V, W, freqs, times, f0, t0)
        push!(snrs, det.snr)
        @test det.valid
        @test det.pfa < 1.0e-4
        @test isapprox(det.delay, τ; atol = 2.0e-9)
    end
    # Measured SNR should track the matched-filter prediction within ~15%.
    @test isapprox(mean(snrs), expected_snr; rtol = 0.15)

    # Pure noise (no fringe): still MEASURED — the search reports the best peak it
    # found and leaves the verdict to `pfa`, which here is nowhere near a detection.
    Vn = σ .* (randn(rng, nchan, nt) .+ im .* randn(rng, nchan, nt)) ./ sqrt(2)
    detn = search_plane(Vn, fill(1 / σ^2, nchan, nt), freqs, times, f0, t0)
    @test detn.valid
    @test detn.pfa > 1.0e-4
end

@testset "Fringe search map + PFA" begin
    nchan, nt = 64, 30
    freqs = 43.0e9 .+ (0:(nchan - 1)) .* 0.5e6
    f0 = mean(freqs)
    times = (0:(nt - 1)) .* 1.0
    t0 = mean(times)
    τ, ṙ, φ = 12.0e-9, 8.0e-3, 0.7
    V = inject_fringe(freqs, times, f0, t0; delay = τ, rate = ṙ, phase = φ)
    W = ones(size(V))

    m = map_plane(V, W, freqs, times, f0, t0)
    @test m isa FR.FringeSearchMap
    delays, rates = lookup(m.snr, FR.FringeDelay), lookup(m.snr, FR.FringeRate)
    @test size(m.snr) == (length(delays), length(rates))
    @test issorted(delays) && issorted(rates)
    opts = FR.FringeSearch()
    @test all(d -> opts.delay_window[1] <= d <= opts.delay_window[2], delays)
    @test all(r -> opts.rate_window[1] <= r <= opts.rate_window[2], rates)

    # The embedded detection is what the standalone search returns (≈ only
    # because the two calls plan separate FFTW MEASURE transforms).
    det = search_plane(V, W, freqs, times, f0, t0)
    @test isapprox(m.detection.delay, det.delay; rtol = 1.0e-10, atol = 1.0e-20)
    @test isapprox(m.detection.rate, det.rate; rtol = 1.0e-10, atol = 1.0e-15)
    @test isapprox(m.detection.snr, det.snr; rtol = 1.0e-10)
    @test m.detection.valid

    # The map's discrete peak sits at the injected (delay, rate) — within a grid
    # bin (quad refinement of the detection goes below the bin; the map does not).
    pk = argmax(m.snr)
    dbin = delays[2] - delays[1]
    rbin = rates[2] - rates[1]
    @test isapprox(delays[pk[1]], τ; atol = dbin)
    @test isapprox(rates[pk[2]], ṙ; atol = rbin)
    # ...and its height matches the refined detection SNR to within the grid's
    # scalloping loss. A peak falling between cells is read low by up to
    # sinc(1/2oversample) on each axis, so the bound follows each axis's factor
    # rather than being a fixed tolerance; the exact re-evaluated peak is never
    # below the discrete one.
    osf = FR._resolve_oversample(opts.oversample, FR._uniform_axis(freqs), nchan)
    ost = FR._resolve_oversample(opts.oversample, FR._uniform_axis(times), nt)
    @test maximum(m.snr) >= det.snr * sinc(1 / 2osf) * sinc(1 / 2ost)
    @test maximum(m.snr) <= det.snr * (1 + 1.0e-9)

    # A strong fringe is a secure detection.
    @test m.ncells >= 1
    @test m.pfa < 1.0e-10

    # Pure noise: the peak is consistent with the sidelobe forest (PFA not small).
    rng = MersenneTwister(0x000FA15E)
    Vn = (randn(rng, nchan, nt) .+ im .* randn(rng, nchan, nt)) ./ sqrt(2)
    mn = map_plane(Vn, W, freqs, times, f0, t0)
    @test mn.detection.valid                 # measured, not accepted
    @test mn.detection.pfa > 1.0e-3
    @test mn.pfa > 1.0e-3

    # All-flagged block → empty map, invalid detection.
    m0 = map_plane(V, zeros(size(V)), freqs, times, f0, t0)
    @test isempty(m0.snr)
    @test !m0.detection.valid
    @test isnan(m0.pfa)

    # fringe_pfa: bounds, monotonicity, small-p linearization, edge cases.
    @test FR.fringe_pfa(0.0, 1.0e6) == 1.0
    @test FR.fringe_pfa(8.0, 1.0e6) < 1.0e-6
    @test FR.fringe_pfa(6.0, 1.0e6) > FR.fringe_pfa(7.0, 1.0e6)      # ↓ in snr
    @test FR.fringe_pfa(6.0, 1.0e8) > FR.fringe_pfa(6.0, 1.0e6)      # ↑ in ncells
    @test isapprox(FR.fringe_pfa(7.0, 1.0e3), 1.0e3 * exp(-24.5); rtol = 1.0e-6)
    @test isapprox(FR.fringe_snr_cut(FR.fringe_pfa(5.5, 1.0e4), 1.0e4), 5.5; rtol = 1.0e-9)
    @test FR.fringe_pfa(100.0, 1.0e12) == 0.0                        # underflow → secure
    @test isnan(FR.fringe_pfa(NaN, 10.0))
    @test 0.0 <= FR.fringe_pfa(2.0, 1.0e4) <= 1.0
end

@testset "Oversample resolved from band sparsity" begin
    # `oversample` is the number of grid cells across the delay main lobe, and
    # `:auto` raises it as the channels sparsify into separated bands, where a
    # scalloped main lobe can be reported below an alias peak. The thresholds
    # sit at sparsity (common grid bins / real channels) 2 and 3.
    nchan_b, nt = 16, 24
    Δt = 1.0
    times = (0:(nt - 1)) .* Δt
    t0 = mean(times)
    bands(sep, nb = 4) = reduce(
        vcat, [8.0e9 + b * sep .+ (0:(nchan_b - 1)) .* 1.0e6 for b in 0:(nb - 1)],
    )
    osof(freqs) = FR._resolve_oversample(:auto, FR._uniform_axis(freqs), length(freqs))

    @test osof(bands(16.0e6)) == 2          # contiguous: sparsity 1
    @test osof(bands(48.0e6)) == 4          # sparsity 2.5
    @test osof(bands(80.0e6)) == 8          # sparsity 4, the HierarchicalMBD crossover
    # A single channel has no delay axis to resolve.
    @test FR._resolve_oversample(:auto, FR._uniform_axis([8.0e9]), 1) == 2

    # An explicit factor overrides, and both spellings are checked rather than
    # silently accepted.
    @test FR._resolve_oversample(4, FR._uniform_axis(bands(80.0e6)), 64) == 4
    @test_throws "oversample must be :auto or a positive Int" FR._resolve_oversample(
        :fine, FR._uniform_axis(bands(16.0e6)), 64,
    )
    @test_throws "oversample must be ≥ 1" FR._resolve_oversample(
        0, FR._uniform_axis(bands(16.0e6)), 64,
    )

    # Each axis is padded by its own resolved factor: gapped bands need 4, the
    # contiguous integrations 2, and an explicit factor pads both.
    freqs = bands(48.0e6)
    fax = FR._uniform_axis(freqs)
    ax = FR._search_axes(freqs, times, FR.FringeSearch(), ComplexF64)
    @test ax.nf_pad == FR._fast_fft_size(4 * fax.n)
    @test ax.nt_pad == FR._fast_fft_size(2 * nt)
    ax3 = FR._search_axes(freqs, times, FR.FringeSearch(oversample = 3), ComplexF64)
    @test (ax3.nf_pad, ax3.nt_pad) == (FR._fast_fft_size(3 * fax.n), FR._fast_fft_size(3 * nt))
    # Two halves of a scan with a hole as long as both (sparsity 2) need 4.
    split = vcat(times, times .+ 3 * (times[end] - times[begin] + step(times)))
    @test FR._resolve_oversample(:auto, FR._uniform_axis(split), length(split)) == 4

    # Identifying the right lobe is what the grid buys: on separated bands a
    # one-cell grid reports an alias, while `:auto` (4 here) recovers the delay.
    # The alias spacing is 1/48 MHz = 20.8 ns.
    f0 = mean(freqs)
    τ, ṙ, φ = 4.0e-9, 6.0e-3, 0.3
    V = inject_fringe(freqs, times, f0, t0; delay = τ, rate = ṙ, phase = φ)
    W = ones(size(V))
    d_auto = search_plane(V, W, freqs, times, f0, t0)
    d_one = search_plane(V, W, freqs, times, f0, t0; opts = FR.FringeSearch(oversample = 1))
    @test isapprox(d_auto.delay, τ; atol = 0.5e-9)
    @test abs(d_one.delay - τ) > 10.0e-9                  # landed on another lobe

    # Bands whose origins share a grid finer than a band's width have an
    # ambiguity wider than a band's delay resolution: the hierarchical search
    # must report the delay the full grid finds, not a branch beside it.
    let mixed = reduce(vcat, [3.0e9 + o * 1.0e6 .+ (0:15) .* 2.0e6 for o in (0, 64, 160, 352, 2048, 2112, 2208, 2400, 5000, 5064, 5160, 5352)]),
            tm = collect((0:59) .* 30.0), rng = MersenneTwister(3)
        fm0, tm0 = mean(mixed), mean(tm)
        σ = sqrt(length(mixed) * length(tm)) / 10
        rw = (-0.95 / 60, 0.95 / 60)
        hier = FR.FringeSearch(rate_window = rw, algorithm = FR.HierarchicalMBD())
        full = FR.FringeSearch(rate_window = rw, algorithm = FR.FullGrid())
        @test FR._search_axes(mixed, tm, hier, ComplexF32).grid.ambig > 1 / 32.0e6
        agree = map(1:12) do _
            τ, ṙ = (2rand(rng) - 1) * 225.0e-9, (2rand(rng) - 1) * 0.8 / 60
            V = [ComplexF32(cis(2π * τ * (f - fm0) + 2π * ṙ * (t - tm0)) + σ * complex(randn(rng), randn(rng))) for f in mixed, t in tm]
            W = fill(Float32(1 / σ^2), size(V))
            dh = search_plane(V, W, mixed, tm, fm0, tm0; opts = hier)
            dg = search_plane(V, W, mixed, tm, fm0, tm0; opts = full)
            abs(dh.delay - dg.delay) < 0.1e-9
        end
        @test all(agree)
    end

    # The hierarchical path floors its band grids at 4, so a coarse request does
    # not degrade its delay.
    vgos = bands(100.0e6, 8)
    fv0 = mean(vgos)
    Vv = inject_fringe(vgos, times, fv0, t0; delay = τ, rate = ṙ, phase = φ)
    Wv = ones(size(Vv))
    @test FR._search_axes(vgos, times, FR.FringeSearch(), ComplexF64).grid isa FR.MBDAxes
    for os in (1, 2, :auto)
        d = search_plane(Vv, Wv, vgos, times, fv0, t0; opts = FR.FringeSearch(oversample = os))
        @test isapprox(d.delay, τ; atol = 0.5e-9)
    end
end

@testset "Hierarchical MBD search (VGOS-style)" begin
    # 8 narrow bands (16 ch × 1 MHz) with origins every 100 MHz: the common-Δf
    # grid would be 716 bins for 128 real channels (>4× → mostly zeros), so
    # :auto picks the hierarchical path. MBD ambiguity A = 1/100 MHz = 10 ns.
    Δf = 1.0e6
    nfreqgroup, nchan_b, nt = 8, 16, 24
    freqs = Float64[]
    for b in 0:(nfreqgroup - 1)
        append!(freqs, 8.0e9 .+ b * 100.0e6 .+ (0:(nchan_b - 1)) .* Δf)
    end
    f0 = mean(freqs)
    times = (0:(nt - 1)) .* 1.0
    t0 = mean(times)

    auto = FR.FringeSearch()
    full = FR.FringeSearch(algorithm = FR.FullGrid())
    mbd = FR.FringeSearch(algorithm = FR.HierarchicalMBD())
    @test FR._search_axes(freqs, times, auto, ComplexF64).grid isa FR.MBDAxes     # auto → hierarchical
    @test FR._search_axes(freqs, times, full, ComplexF64).grid isa FR.FullGridAxes

    # Delay spanning MANY ambiguities (137.3 ns ≈ 8.8 × A) — the arbitration must
    # unfold it; plus a rate and phase.
    τ, ṙ, φ = 137.3e-9, 6.0e-3, -0.9
    V = inject_fringe(freqs, times, f0, t0; delay = τ, rate = ṙ, phase = φ, amp = 0.7)
    W = ones(size(V))

    dm = search_plane(V, W, freqs, times, f0, t0; opts = mbd)
    df = search_plane(V, W, freqs, times, f0, t0; opts = full)
    da = search_plane(V, W, freqs, times, f0, t0; opts = auto)
    @test da.delay == dm.delay                                    # auto took the mbd path
    for d in (dm, df)
        @test d.valid
        @test isapprox(d.delay, τ; atol = 0.5e-9)
        @test isapprox(d.rate, ṙ; atol = 5.0e-4)
        @test isapprox(rem2pi(d.phase - φ, RoundNearest), 0.0; atol = 2.0e-2)
        @test isapprox(d.amp, 0.7; rtol = 2.0e-2)
    end
    # The two algorithms agree with each other (same matched filter; the exact-
    # filter polish makes the mbd delay slightly MORE accurate than the FFT quad).
    @test isapprox(dm.delay, df.delay; atol = 0.5e-9)
    @test isapprox(dm.rate, df.rate; atol = 2.0e-4)

    # With thermal noise the hierarchical path still finds and unfolds the
    # fringe, and the two paths' data-driven SNRs agree (the noise-dominated
    # regime is where the SNR convention is defined).
    rng = MersenneTwister(0x000BEEF5)
    σ = 0.5
    Vn = V .+ σ .* (randn(rng, size(V)) .+ im .* randn(rng, size(V))) ./ sqrt(2)
    Wn = fill(1 / σ^2, size(V))
    dn = search_plane(Vn, Wn, freqs, times, f0, t0; opts = mbd)
    dnf = search_plane(Vn, Wn, freqs, times, f0, t0; opts = full)
    @test dn.valid
    @test isapprox(dn.delay, τ; atol = 1.0e-9)
    @test isapprox(dn.rate, ṙ; atol = 5.0e-4)
    @test isapprox(dn.snr, dnf.snr; rtol = 0.15)

    # Flagged channels (kill two whole bands + garbage) — result unchanged.
    Vf = copy(V); Wf = copy(W)
    Wf[1:(2 * nchan_b), :] .= 0.0
    Vf[1:(2 * nchan_b), :] .= 1.0e6 .* cis(1.1)
    dflag = search_plane(Vf, Wf, freqs, times, f0, t0; opts = mbd)
    @test dflag.valid
    @test isapprox(dflag.delay, τ; atol = 0.5e-9)

    # All flagged → invalid.
    d0 = search_plane(V, zeros(size(V)), freqs, times, f0, t0; opts = mbd)
    @test !d0.valid

    # A CONTIGUOUS band is a single block: an explicit HierarchicalMBD throws,
    # and :auto runs the full path with identical results.
    fc = 43.0e9 .+ (0:63) .* 0.5e6
    @test_throws "1 band block" FR._search_axes(fc, times, mbd, ComplexF64)
    @test FR._search_axes(fc, times, auto, ComplexF64).grid isa FR.FullGridAxes
    Vc = inject_fringe(fc, times, mean(fc), t0; delay = 9.0e-9, rate = 3.0e-3, phase = 0.2)
    d1 = search_plane(Vc, ones(size(Vc)), fc, times, mean(fc), t0; opts = auto)
    d2 = search_plane(Vc, ones(size(Vc)), fc, times, mean(fc), t0; opts = full)
    @test d1.delay == d2.delay && d1.snr == d2.snr

    # Degenerate time axis (one AP): delay-only search through the mbd path.
    V1 = inject_fringe(freqs, [0.0], f0, 0.0; delay = 40.0e-9, rate = 0.0, phase = 0.3)
    dd = search_plane(V1, ones(size(V1)), freqs, [0.0], f0, 0.0; opts = mbd)
    @test dd.rate == 0.0
    @test isapprox(dd.delay, 40.0e-9; atol = 0.5e-9)

    # VGOS-like MIXED origin spacings (64/96/192 MHz, as in real VR2505 data):
    # the common divisor (32 MHz) is not reachable by halving any single spacing
    # — the approximate-GCD grid fit must find it, and the ambiguity follows it.
    fv = Float64[]
    for off in (0.0, 192.0e6, 288.0e6, 352.0e6, 416.0e6)   # diffs 192/96/64/64
        append!(fv, 3.0e9 .+ off .+ (0:15) .* Δf)
    end
    axv = FR._search_axes(fv, times, mbd, ComplexF64)
    @test axv.grid isa FR.MBDAxes
    @test axv.grid.ambig ≈ 1 / 32.0e6 rtol = 1.0e-9           # the true GCD, 32 MHz
    f0v = mean(fv)
    τv = 55.0e-9                                            # ≫ A = 31.25 ns
    Vv = inject_fringe(fv, times, f0v, t0; delay = τv, rate = 2.0e-3, phase = 0.5)
    dv = search_plane(Vv, ones(size(Vv)), fv, times, f0v, t0; opts = mbd)
    dvf = search_plane(Vv, ones(size(Vv)), fv, times, f0v, t0; opts = full)
    @test dv.valid
    @test isapprox(dv.delay, τv; atol = 0.5e-9)
    @test isapprox(dv.delay, dvf.delay; atol = 0.5e-9)

    # Map diagnostic on multi-band data: plane from the full grid, detection from
    # the (auto → mbd) search. On NOISY data (where the data-driven noise
    # estimate is defined) the map peak tracks the detection SNR; the noiseless
    # limit is degenerate (both "noise" estimates measure different sidelobe
    # floors), so compare there.
    m = map_plane(V, W, freqs, times, f0, t0; opts = auto)
    @test m.detection.delay == da.delay                            # detection = solver's search
    mn2 = map_plane(Vn, Wn, freqs, times, f0, t0; opts = auto)
    @test isapprox(mn2.detection.delay, dn.delay; atol = 1.0e-12)
    @test isapprox(maximum(mn2.snr), mn2.detection.snr; rtol = 0.15)
end

@testset "Fringe search: ComplexF32 runs natively (not silently upcast)" begin
    nchan, nt = 64, 30
    freqs = 43.0e9 .+ (0:(nchan - 1)) .* 0.5e6
    f0 = mean(freqs)
    times = (0:(nt - 1)) .* 1.0
    t0 = mean(times)
    τ_true, ṙ_true, φ_true = 12.0e-9, 8.0e-3, 0.7

    V64 = inject_fringe(freqs, times, f0, t0; delay = τ_true, rate = ṙ_true, phase = φ_true)
    V32 = ComplexF32.(V64)
    W32 = ones(Float32, size(V32))

    # The search grid, FFT plan and workspace buffers take their element type
    # from `V`, so a ComplexF32 input is searched in ComplexF32.
    ax = FR._search_axes(freqs, times, FR.FringeSearch(), ComplexF32)
    @test eltype(ax.delays) === Float32
    @test eltype(ax.rates) === Float32

    F = falses(size(V32))
    weigh(V, W, F) = FR._weigh_plane!(similar(V), similar(V, real(eltype(V))), V, W, F)
    ws = FR.FringeWorkspace(weigh(V32, W32, F)..., X -> FR.scratch(ax.grid, ax, X))
    @test eltype(ws.scratch.G) === ComplexF32
    @test eltype(ws.scratch.D) === ComplexF32
    @test eltype(ws.buffers.Y) === ComplexF32
    lik = FR.FringeLikelihood(ws.X, ws.Wm, freqs, times, f0, t0)
    det = @inferred FR._baseline_fringe_search(ws, lik, ax, FR.FringeSearch(), 1.0)
    @test det isa FR.Detection{Float32}

    @test det.valid
    @test isapprox(det.delay, τ_true; atol = 5.0f-9)
    @test isapprox(det.rate, ṙ_true; atol = 5.0f-4)
    @test isapprox(rem2pi(det.phase - φ_true, RoundNearest), 0.0; atol = 2.0f-2)
    @test isapprox(det.amp, 1.0f0; rtol = 2.0f-2)

    # The hierarchical (MBD) path also stays native ComplexF32 in its workspace.
    Δf = 1.0e6
    nfreqgroup, nchan_b = 8, 16
    freqs_m = Float64[]
    for b in 0:(nfreqgroup - 1)
        append!(freqs_m, 8.0e9 .+ b * 100.0e6 .+ (0:(nchan_b - 1)) .* Δf)
    end
    f0m = mean(freqs_m)
    Vm64 = inject_fringe(freqs_m, times, f0m, t0; delay = 137.3e-9, rate = ṙ_true, phase = φ_true, amp = 0.7)
    Vm32 = ComplexF32.(Vm64)
    Wm32 = ones(Float32, size(Vm32))
    mbd = FR.FringeSearch(algorithm = FR.HierarchicalMBD())
    axm = FR._search_axes(freqs_m, times, mbd, ComplexF32)
    wsm = FR.FringeWorkspace(weigh(Vm32, Wm32, falses(size(Vm32)))..., X -> FR.scratch(axm.grid, axm, X))
    @test wsm.scratch isa FR.MBDScratch
    @test eltype(wsm.scratch.Gb) === ComplexF32 && eltype(wsm.scratch.stage1) === ComplexF32
    likm = FR.FringeLikelihood(wsm.X, wsm.Wm, freqs_m, times, f0m, t0)
    detm = @inferred FR._baseline_fringe_search(wsm, likm, axm, mbd, 1.0)
    @test @allocated(FR._baseline_fringe_search(wsm, likm, axm, mbd, 1.0)) < sizeof(wsm.X)
    @test detm isa FR.Detection{Float32}
    @test detm.valid
    @test isapprox(detm.delay, 137.3e-9; atol = 5.0f-9)

    # Sums and refined peaks stay at the compute precision, whatever the weight
    # eltype or the precision of the coordinates passed in.
    X32, _ = @inferred weigh(V32, W32, F)
    @test first(weigh(V32, Float64.(W32), F)) == X32
    lik32 = FR.FringeLikelihood(X32, W32, freqs, times, f0, t0)
    @test @inferred(FR._matched_filter(lik32, τ_true, ṙ_true)) isa ComplexF32
    pk = @inferred FR._mle(ws.buffers, lik32, (; delay = τ_true, rate = ṙ_true, delay_step = 1.0e-9, rate_step = 1.0e-3))
    @test pk.delay isa Float32 && pk.rate isa Float32 && pk.D isa ComplexF32

    # The weighted plane holds w·v and w at usable samples and zero at the rest:
    # flagged, zero or negative weight, non-finite visibility or weight.
    Vb = ComplexF32[1 + 2im NaN; 3 4im]
    Wb = Float32[2 3; 0 Inf]
    Fb = Bool[false false; false false]
    Xb, Wbm = weigh(Vb, Wb, Fb)
    @test Xb == ComplexF32[2 + 4im 0; 0 0] && Wbm == Float32[2 0; 0 0]
    @test first(weigh(Vb, Wb, Bool[true false; false false])) == zeros(ComplexF32, 2, 2)

    # The map is at the compute precision too, including a block with no usable data.
    m32 = map_plane(V32, W32, freqs, times, f0, t0)
    @test eltype(m32.snr) === Float32 && eltype(lookup(m32.snr, FR.FringeDelay)) === Float32
    @test m32.detection isa FR.Detection{Float32}
    empty32 = map_plane(V32, zero(W32), freqs, times, f0, t0)
    @test typeof(empty32) === typeof(m32)
    @test !empty32.detection.valid

    @test_throws "coordinate vector" FR.FringeLikelihood(X32, W32, freqs[2:end], times, f0, t0)
    @test_throws "coordinate vector" FR.FringeLikelihood(X32, W32, freqs, times[2:end], f0, t0)
end

@testset "MLE from a coarse peak" begin
    nchan, nt = 64, 40
    freqs = 43.0e9 .+ (0:(nchan - 1)) .* 0.5e6
    times = collect((0:(nt - 1)) .* 2.0)
    f0, t0 = mean(freqs), mean(times)
    τ, ṙ = 37.3e-9, 0.0123
    X, Wm = weighted_plane(inject_fringe(freqs, times, f0, t0; delay = τ, rate = ṙ, phase = 0.4), ones(nchan, nt))
    lik = FR.FringeLikelihood(X, Wm, freqs, times, f0, t0)
    buf = FR._mle_buffers(X)
    dstep, rstep = 1 / (2 * nchan * 0.5e6), 1 / (2 * nt * 2.0)
    # From anywhere within half a grid step, the maximum and its exact filter.
    for (a, b) in ((0.4, 0.4), (-0.4, 0.3), (0.0, -0.45))
        start = (; delay = τ + a * dstep, rate = ṙ + b * rstep, delay_step = dstep, rate_step = rstep)
        pk = FR._mle(buf, lik, start)
        @test abs(pk.delay - τ) < 1.0e-4 * dstep && abs(pk.rate - ṙ) < 1.0e-4 * rstep
        @test abs(pk.D) / lik.Wsum ≈ 1 rtol = 1.0e-8
        @test angle(pk.D) ≈ 0.4 atol = 1.0e-6
    end
    # A zero step holds that coordinate.
    held = FR._mle(buf, lik, (; delay = τ + 0.3dstep, rate = ṙ + 0.2rstep, delay_step = dstep, rate_step = 0.0))
    @test held.rate == ṙ + 0.2rstep
    mle_allocations(buf, lik, start) = @allocated FR._mle(buf, lik, start)
    start = (; delay = τ, rate = ṙ, delay_step = dstep, rate_step = rstep)
    mle_allocations(buf, lik, start)
    @test mle_allocations(buf, lik, start) == 0
end

@testset "Search algorithm choice" begin
    # A VGOS-style axis: 8 narrow bands spread over a wide span, so :auto
    # resolves to the hierarchical path and the two built-ins differ.
    Δf = 1.0e6
    freqs = Float64[]
    for b in 0:7
        append!(freqs, 8.0e9 .+ b * 100.0e6 .+ (0:15) .* Δf)
    end
    times = (0:23) .* 1.0
    fax = FR._uniform_axis(freqs)

    @test FR._resolve_algorithm(:auto, freqs, fax) isa FR.HierarchicalMBD
    # An explicit algorithm passes through untouched.
    # A contiguous axis has nothing to decompose, so :auto stays on the full grid.
    contig = collect(8.0e9 .+ (0:127) .* Δf)
    @test FR._resolve_algorithm(:auto, contig, FR._uniform_axis(contig)) isa FR.FullGrid

    # An explicit HierarchicalMBD throws where the axis cannot support it; :auto
    # runs the full grid there instead.
    mbd = FR.FringeSearch(algorithm = FR.HierarchicalMBD())
    auto = FR.FringeSearch()
    @test_throws "not at least two" FR._search_axes(contig, times, mbd, ComplexF64)
    overlapping = vcat(freqs, freqs[1:16] .+ 4.0e6)
    @test_throws "overlap in frequency" FR._search_axes(overlapping, times, mbd, ComplexF64)
    @test_throws "no rate falls inside the rate window" FR._search_axes(
        freqs, times, FR.FringeSearch(algorithm = FR.HierarchicalMBD(), rate_window = (0.7, 0.8)), ComplexF64,
    )
    @test FR._search_axes(freqs, times, mbd, ComplexF64).grid isa FR.MBDAxes
    @test FR._search_axes(contig, times, auto, ComplexF64).grid isa FR.FullGridAxes

    # An explicit FullGrid runs the full grid even where :auto would not.
    @test FR._search_axes(freqs, times, FR.FringeSearch(algorithm = FR.FullGrid()), ComplexF64).grid isa FR.FullGridAxes
    f0, t0 = mean(freqs), mean(times)
    V = inject_fringe(freqs, times, f0, t0; delay = 13.7e-9, rate = 6.0e-3, phase = -0.9)
    W = ones(Float64, size(V))

    # Channel order is immaterial: the whole axis reversed, or every band running
    # down in frequency as a lower-sideband window does, takes the same
    # hierarchical search and finds the same fringe.
    d_up = search_plane(V, W, freqs, times, f0, t0; opts = mbd)
    for perm in (reverse(eachindex(freqs)), reduce(vcat, [reverse(b * 16 .+ (1:16)) for b in 0:7]))
        @test FR._search_axes(freqs[perm], times, mbd, ComplexF64).grid isa FR.MBDAxes
        @test FR._search_axes(freqs[perm], times, auto, ComplexF64).grid isa FR.MBDAxes
        d = search_plane(V[perm, :], W[perm, :], freqs[perm], times, f0, t0; opts = mbd)
        @test d.delay ≈ d_up.delay
        @test d.rate ≈ d_up.rate
        @test d.snr ≈ d_up.snr
    end

    # `:auto` is the only Symbol accepted.
    for bogus in (:full, :mbd, :bogus)
        opts = FR.FringeSearch(algorithm = bogus)
        @test_throws ArgumentError FR._search_axes(freqs, times, opts, ComplexF64)
        @test_throws "algorithm must be :auto, FullGrid() or HierarchicalMBD()" FR._search_axes(
            freqs, times, opts, ComplexF64
        )
    end
end

@isdefined(_build_fringe_ps) || include("synthetic_ps.jl")

@testset "search_scan over a scan group's spectral windows" begin
    # Two windows of one scan built separately, the second without station A4,
    # so each cell is joined across members by label and A4's cells take no
    # rows from the second window.
    full, _ = _build_fringe_ps(; nspw = 1, spw_origins = [230.0e9])
    partial, _ = _build_fringe_ps(; nspw = 1, spw_origins = [230.1e9], spw_names = ["band_2"], omit_antenna = 4)
    group = XRadio.ProcessingSet(
        OrderedDict{Symbol, XRadio.MeasurementSet}(
            :hi => only(values(partial)), :lo => only(values(full)),
        ),
    )
    geom = Gustavo.Calibration.DataGeometry(group)
    gc = FR.GroupCells(group, geom)
    lo, hi = only(values(full)), only(values(partial))
    nlo = length(XRadio.frequencies(lo))

    @test gc.freqs == vcat(XRadio.frequencies(lo), XRadio.frequencies(hi))
    @test gc.antenna_pairs == [("A1", "A2"), ("A1", "A3"), ("A1", "A4"), ("A2", "A3"), ("A2", "A4"), ("A3", "A4")]
    @test gc.feeds == [(1, 1), (1, 2), (2, 1), (2, 2)]

    X, Wm = FR._plane_buffers(gc)
    @test eltype(X) === ComplexF32 && eltype(Wm) === Float32 && size(X) == (length(gc.freqs), length(gc.times))
    # A member's weighted plane of one cell, as the gather builds it.
    member_plane(ms, pair, q) = let bi = findfirst(==(pair), collect(XRadio.baselines(ms)))
        p = findfirst(==(gc.feeds[q]), Gustavo.feed_pairs(ms)[:, bi])
        V, W, F = map(L -> Gustavo._cell_plane(L, bi, p), FR._member_layers(ms))
        FR._weigh_plane!(similar(V, ComplexF32), similar(V, Float32), V, W, F)
    end
    j14 = findfirst(==(("A1", "A4")), gc.antenna_pairs)
    FR._gather_cell!(X, Wm, gc, j14, 2)
    @test (X[1:nlo, :], Wm[1:nlo, :]) == member_plane(lo, ("A1", "A4"), 2)
    @test all(iszero, X[(nlo + 1):end, :]) && all(iszero, Wm[(nlo + 1):end, :])
    j12 = findfirst(==(("A1", "A2")), gc.antenna_pairs)
    FR._gather_cell!(X, Wm, gc, j12, 3)
    @test (X[(nlo + 1):end, :], Wm[(nlo + 1):end, :]) == member_plane(hi, ("A1", "A2"), 3)

    @inferred FR._gather_cell!(X, Wm, gc, j12, 3)
    ax = FR._search_axes(gc.freqs, gc.times, FR.FringeSearch(), ComplexF32)
    ws = @inferred FR.FringeWorkspace(gc, X -> FR.scratch(ax.grid, ax, X))
    lik = FR.FringeLikelihood(ws.X, ws.Wm, gc.freqs, gc.times, geom.f0, geom.t0)
    @inferred FR._baseline_fringe_search(ws, lik, ax, FR.FringeSearch(), 1.0)
    # A cell's gather and search run in its task's workspace: neither copies the plane.
    search_cell() = FR._baseline_fringe_search(ws, lik, ax, FR.FringeSearch(), 1.0)
    gather_cell() = FR._gather_cell!(ws.X, ws.Wm, gc, j12, 3)
    gather_cell(); search_cell()
    @test @allocated(gather_cell()) < sizeof(ws.X)
    @test @allocated(search_cell()) < sizeof(ws.X)

    det = scan_search(gc, geom)
    @test lookup(det, Gustavo.AntennaPair) == gc.antenna_pairs
    @test lookup(det, Gustavo.FeedPair) == gc.feeds
    @test all(det[:valid])
    @test eltype(det[:delay]) == Float32
end

@testset "steer_scan weighs the samples the search uses" begin
    ps, _ = _build_fringe_ps(; nant = 3, nspw = 1)
    ms = only(values(ps))
    # A NaN visibility with a positive weight lands in cell (A1, A2), feeds (1, 1).
    ms[:visibility][Gustavo.Polarization(At("RR")), Gustavo.BaselineID(1), Gustavo.Frequency(3), Ti(5)] = NaN
    geom = Gustavo.Calibration.DataGeometry(ps)
    res = scan_search(ps, geom)
    cell = (Gustavo.AntennaPair(At(("A1", "A2"))), Gustavo.FeedPair(At((1, 1))))
    # Station terms predicting the blind peak for that cell.
    delay, rate = map(1:2) do _
        DimArray(zeros(3, 2), (AntennaName(["A1", "A2", "A3"]), Gustavo.Feed(1:2)))
    end
    delay[AntennaName(At("A1")), Gustavo.Feed(1)] = res[:delay][cell...]
    rate[AntennaName(At("A1")), Gustavo.Feed(1)] = res[:rate][cell...]
    s = scan_steer(ps, geom, FR.FringeSearch(), (; delay, rate))
    @test eltype(s[:amp]) === Float32
    @test s[:amp][cell...] ≈ res[:amp][cell...] rtol = 1.0e-5
    @test s[:snr][cell...] ≈ res[:snr][cell...] rtol = 1.0e-5
end
