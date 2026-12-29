using Gustavo
using Test
using LinearAlgebra
using Statistics
using Random
using Dates
using OrderedCollections
using Distributions: LogNormal, Normal, MvNormal
using FITSFiles
import XRadio
using CairoMakie
using DimensionalData
using DimensionalData: DimArray, DimStack, dims, Ti
using Gustavo: Polarization, Frequency, UVW, BaselineID, feed_pairs
using PolarizedTypes: RPol, LPol

# Test helper: reconstruct the legacy off1/off2 index tables from a ComponentPlan.
include("plan_offsets.jl")

# Bytes of a Measurement Set's visibility, weight and flag layers. A per-sample
# loop on layers whose types do not infer allocates many times this.
_layer_bytes(ms) = sum(k -> sizeof(parent(ms[k])), (:visibility, :weight, :flag))

include("test_synthetic_ps.jl")
include("test_measurementset.jl")
include("test_uvfits.jl")
include("test_uvfits_write.jl")
include("test_ms_geometry.jl")
include("test_autocorrelations.jl")
include("test_antab.jl")
include("test_apriori.jl")

# FLAG and WEIGHT as independent layers.
include("test_flags.jl")

# The `AbstractArray` promise: generic where it is made, declared where it is not.
include("test_generic_axes.jl")

include("test_calibration.jl")

# Gauge conventions: which constraint fixes each component's additive freedom.
include("test_gauge.jl")

include("test_antenna_tables.jl")

# Per-baseline FFT fringe search (Phase 3 of the fringe-fitter refactor).
include("test_fringe_search.jl")

# Per-feed stationization with closure (Phase 4 of the fringe-fitter refactor).
include("test_stationize.jl")

# OU / Matérn-1/2 state-space phase smoother primitives (underpins adhoc :gp).
include("test_statespace.jl")

# Fitting a bandpass block under a component prior (the OU prior rides the
# primitives above).
include("test_prior_fits.jl")

# Globally-closing adhoc phasing (Phase 5 of the fringe-fitter refactor).
include("test_adhoc.jl")
include("test_phase_marginal.jl")

# End-to-end CalibrationSolution + fit pipeline (Phase 6).
include("test_pipeline.jl")

# The calibration surface: fit and calibrate, gauges, defaults.
# Reuses _build_fringe_ps + CAL/FP aliases from test_pipeline.jl.
include("test_calibration_surface.jl")

# Solver interface (solver protocol, selections, solutions of a chain of fits,
# fit/calibrate). Reuses the same aliases.
include("test_interface.jl")

# Reading scan groups, and the corrections.
include("test_each_group.jl")
include("test_corrections.jl")
include("test_mapsets.jl")
include("test_group_tables.jl")
include("test_axis_order.jl")

# The fringe fit (search, then closure): gauges, capability, cross-feed rate
# opt-in, fit-on-subset masking, corrections before the fit.
include("test_fringe_fit.jl")

# The closure split by spectral window: a delay and phase per window beside a
# band-wide rate, against a source phase the windows share.
include("test_fringe_window_phase.jl")

# The Bandpass solver: model vetting, deterministic folding, the per-track
# record, and portable calibrate!.
include("test_bandpass.jl")

# Bandpass(smoother = JointSmoother()): the joint solve of the components'
# parameters against the complex visibilities, a per-scan source term profiled
# out and each component under its prior.
include("test_joint_bandpass.jl")

# The station gains of a joint solve and their sparse Jacobian in the
# components' parameters.
include("test_station_gains.jl")

# The joint solve over components' parameters under required priors, with the
# gauge met after the fit.
include("test_joint_gains.jl")

# The weight convention behind the bandpass SNRs and gain-estimate weights.
include("test_noise_convention.jl")

# The Adhoc solver + output sink: multi-scan solves of the three fits in
# turn, and calibrate.
include("test_adhoc_phase.jl")
include("test_low_signal.jl")
include("test_gauge_invariance.jl")

# Station phases from injected phase-calibration tones.
include("test_phasecal.jl")

# The whole chain on a synthetic track: a feed-common fringe fit, the bandpass,
# the track closure and ad hoc phasing leave each scan and product flat.
include("test_synthetic_chain.jl")

# Fringe diagnostics + Makie plot stubs (Phase 8).
include("test_fringe_diagnostics.jl")

# Bandpass diagnostics: per-scan residual spectra, the step F test and the χ²
# of corrected visibilities.
include("test_bandpass_diagnostics.jl")

# fringe_antenna_solutions θ-decode + the `rel_time` model option.
# Reuses _build_fringe_ps + CAL/FP aliases from test_pipeline.jl.
include("test_fringe_antenna_solutions.jl")

# Per-station weight correction (scale_weights!) through a full solve.
# Reuses _build_fringe_ps + the FP/CAL aliases from test_pipeline.jl.
include("test_weight_scale.jl")

# The executor seam: the group scheduler under each outer scheduler — dispatch
# order, task cap, and bit-identical θ/outputs whichever one runs the pass.
include("test_executors.jl")

@testset "Gustavo.jl" begin
    for sub in (:Calibration, :Fring)
        @test isdefined(Gustavo, sub)
        @test getfield(Gustavo, sub) isa Module
    end
end

@testset "top-level export surface" begin
    top = names(Gustavo)

    # A bare `using Gustavo` spans the production path: read a set, then fit and
    # calibrate it.
    for n in (:load_uvfits, :fit, :calibrate)
        @test n in top
    end

    # The corrections, and the options a fit is configured with.
    for n in (
            :normalize_by_autocorrelations!, :scale_weights!, :calibrate!, :ExecutionConfig,
            :LeastSquares, :SoftL1, :OutlierMixture, :FullGrid, :HierarchicalMBD,
        )
        @test n in top
    end

    # The solver-authoring hooks are public at the top level, not exported.
    for n in (
            :AbstractSolver, :solve, :SolveContext, :solver_model, :solver_gauge, :each_group,
            :supports_antenna_heterogeneity, :can_fit, :validate_model, :resolve_gauge,
        )
        @test Base.ispublic(Gustavo, n)
        @test !Base.isexported(Gustavo, n)
    end
    @test Gustavo.can_fit === Gustavo.Fring.can_fit
    @test Gustavo.solver_model === Gustavo.Calibration.solver_model

    # The two submodules, named at the top level.
    for n in (:Calibration, :Fring)
        @test n in top
    end

    # Every axis name a stored or returned array can carry, so scripts index
    # them with a bare `using Gustavo`. `Ti` is DimensionalData's dim under
    # both names — the same binding, so no ambiguity when both are loaded.
    for n in (:Polarization, :Frequency, :AntennaName, :BaselineID, :Ti, :UVW, :Feed, :FeedNode, :Scan, :AntennaPair, :FeedPair)
        @test n in top
        @test getproperty(Gustavo, n) <: DimensionalData.Dimension
    end
    @test Gustavo.Ti === DimensionalData.Ti
    # Gustavo and XRadio share these axis types, so a kernel indexing by name
    # reads a Measurement Set's layers directly.
    for n in (:Frequency, :BaselineID, :Polarization)
        @test getproperty(Gustavo, n) === getproperty(XRadio, n)
    end

    # Solver-internal parameter bookkeeping: still reachable, no longer exported.
    @test !(:ComponentPlan in names(Gustavo.Calibration))
    @test Gustavo.Calibration.ComponentPlan isa Type

    # The term-authoring interface and the model layer a solver builds on:
    # public, not exported.
    for n in (
            :term_axes, :param_shapes, :term_eval, :freq_coordinate, :time_coordinate,
            :DataGeometry, :plan_parameters, :evaluate_gains, :solver_model,
        )
        @test Base.ispublic(Gustavo.Calibration, n)
        @test !Base.isexported(Gustavo.Calibration, n)
    end
    for n in (:AbstractRobustLoss, :can_fit, :validate_model)
        @test Base.ispublic(Gustavo.Fring, n)
        @test !Base.isexported(Gustavo.Fring, n)
    end
    # Kernels and bookkeeping stay private.
    for n in (:segment_groups, :is_fixed_hyper, :remap_gauge, :validate_gain_model)
        @test !Base.ispublic(Gustavo.Calibration, n)
    end
    for n in (:solve_adhoc, :AbstractSearchAlgorithm, :FringeWorkspace, :search_scan)
        @test !Base.ispublic(Gustavo.Fring, n)
    end
    @test !(:nparams_per_block in names(Gustavo.Calibration))
    @test Gustavo.Calibration.nparams_per_block isa Function
end

@testset "Weighted LSQ accepts mixed-precision RHS" begin
    # `weights` may be Float32 while `design_matrices` builds `A` in Float64; the
    # solve promotes them to a shared eltype.
    CALIB = Gustavo.Calibration
    A = Float64[1.0 0.0; 1.0 1.0; 1.0 2.0; 1.0 3.0]
    b32 = Float32[1.0, 2.0, 3.1, 3.9]
    iv32 = Float32[1.0, 1.0, 1.0, 1.0]
    x = CALIB.weighted_least_squares(A, b32, iv32)
    @test eltype(x) == Float64
    @test x ≈ A \ Float64.(b32) rtol = 1.0e-6

    # Same for the regularized and constrained variants.
    xr = CALIB.weighted_regularized_least_squares(A, b32, iv32, [0.0, 0.0])
    @test xr ≈ A \ Float64.(b32) rtol = 1.0e-6
    C = Float64[1.0 0.0]
    xc = CALIB.ConstrainedWLS(A, iv32, C)(b32)
    @test isfinite(xc[1]) && isfinite(xc[2])

    # A Float32 system stays Float32: the penalty is a tuning quantity and does
    # not set the precision; the constraint rows do.
    A32 = Float32.(A)
    @test eltype(CALIB.weighted_least_squares(A32, b32, iv32)) == Float32
    xr32 = CALIB.weighted_regularized_least_squares(A32, b32, iv32, [0.2, 0.7])
    @test eltype(xr32) == Float32
    @test xr32 ≈ CALIB.weighted_regularized_least_squares(A, b32, iv32, [0.2, 0.7]) rtol = 1.0e-5
    @test eltype(CALIB.weighted_regularized_least_squares(A32, b32, iv32, Float64[1.0 -1.0])) == Float32
    xc32 = CALIB.ConstrainedWLS(A32, iv32, Float32.(C))(b32)
    @test eltype(xc32) == Float32
    @test xc32 ≈ xc rtol = 1.0e-5
    @test eltype(CALIB.ConstrainedWLS(A32, iv32, C)(b32)) == Float64
end

@testset "Constrained WLS imposes the constraints exactly" begin
    CALIB = Gustavo.Calibration
    rng = MersenneTwister(176)
    # A phase-difference system on 8 nodes gauged by a dense zero-sum row.
    edges = [(u, v) for u in 1:8 for v in (u + 1):8]
    A = zeros(length(edges), 8)
    for (i, (u, v)) in enumerate(edges)
        A[i, u], A[i, v] = 1.0, -1.0
    end
    xtrue = randn(rng, 8)
    xtrue .-= sum(xtrue) / 8
    w = rand(rng, length(edges)) .+ 0.5
    b = A * xtrue .+ 0.01 .* randn(rng, length(edges))
    C = ones(1, 8)
    F = CALIB.ConstrainedWLS(A, w, C)
    x64 = F(b)
    @test abs(sum(x64)) < 1.0e-12
    @test x64 ≈ xtrue atol = 0.05
    x32 = CALIB.ConstrainedWLS(Float32.(A), Float32.(w), Float32.(C))(Float32.(b))
    @test eltype(x32) == Float32
    @test maximum(abs, x32 .- x64) < 1.0e-5
    # One factorization serves any right-hand side.
    @test F(2 .* b) ≈ 2 .* x64
    # With no constraints it is the unconstrained solve.
    @test CALIB.ConstrainedWLS(A[:, 1:7], w, zeros(0, 7))(b) ≈ CALIB.weighted_least_squares(A[:, 1:7], b, w)

    @test_throws "linearly dependent" CALIB.ConstrainedWLS(A, w, [C; 2 .* C])
    unobserved = copy(A)
    unobserved[:, 8] .= 0
    @test_throws "does not determine" CALIB.ConstrainedWLS(unobserved, w, [1.0 zeros(1, 7)])
end

@testset "A factored WLS solver serves any right-hand side" begin
    CALIB = Gustavo.Calibration
    rng = MersenneTwister(1761)
    A = randn(rng, 12, 4)
    w = rand(rng, 12) .+ 0.5
    b = randn(rng, 12)
    for T in (Float64, Float32)
        solve_ls = CALIB.FactoredWLS(T.(A), T.(w))
        x = copy(solve_ls(T.(b)))
        @test eltype(x) == T
        @test x ≈ CALIB.weighted_least_squares(A, b, w) rtol = 10 * eps(T)
        @test solve_ls(2 .* T.(b)) ≈ 2 .* x
    end
    @test eltype(CALIB.FactoredWLS{Float64}(Float32.(A), Float32.(w))(b)) == Float64
    @test_throws DimensionMismatch CALIB.FactoredWLS(A, w[1:11])
    @test_throws "does not determine" CALIB.FactoredWLS([A zeros(12)], w)
end

@testset "Regularized WLS: penalty matrix generalizes the diagonal vector" begin
    CALIB = Gustavo.Calibration
    A = Float64[1.0 0.0; 1.0 1.0; 1.0 2.0; 1.0 3.0]
    b = Float64[1.0, 2.0, 3.1, 3.9]
    iv = ones(4)
    lambda = [0.2, 0.7]

    x_vec = CALIB.weighted_regularized_least_squares(A, b, iv, lambda)
    x_mat = CALIB.weighted_regularized_least_squares(A, b, iv, Diagonal(sqrt.(lambda)))
    @test x_vec ≈ x_mat rtol = 1.0e-10

    # A non-diagonal R (a first-difference roughness penalty) must reduce to
    # solving the row-stacked normal equations directly.
    R = Float64[1.0 -1.0]
    x_r = CALIB.weighted_regularized_least_squares(A, b, iv, R)
    sw = sqrt.(iv)
    Aw = A .* sw
    bw = b .* sw
    x_ref = vcat(Aw, R) \ vcat(bw, zeros(size(R, 1)))
    @test x_r ≈ x_ref rtol = 1.0e-10
end

@testset "Source name sanitization" begin
    ext = Base.get_extension(Gustavo, :GustavoFITSFilesExt)
    @test ext.sanitize_source("TEST") == :src_TEST
    @test ext.sanitize_source("3C273") == :src_3C273    # digit-leading
    @test ext.sanitize_source("Sgr A*") == :src_Sgr_A_  # non-identifier chars
    @test ext.sanitize_source("NGC 4486") == :src_NGC_4486
    @test ext.sanitize_source("") == :src_unknown
    @test ext.sanitize_source("  ") == :src_unknown
end

@testset "a Measurement Set's products resolve through each antenna's receptors" begin
    Testing = XRadio.Testing
    names = ["SMA", "LMT", "ALMA"]
    ant = Testing.antenna(names)
    types = parent(ant[:polarization_type])
    types[:, 2] .= ["L", "R"]
    types[:, 3] .= ["X", "Y"]
    ms = Testing.measurement_set(; antennas = names, antenna_xds = ant)
    @test XRadio.polarizations(ms) == ["RR", "RL", "LR", "LL"]
    @test XRadio.baselines(ms) == [("SMA", "LMT"), ("SMA", "ALMA"), ("LMT", "ALMA")]

    pairs = Gustavo.feed_pairs(ms)
    # SMA–LMT: LMT's R is its second receptor.
    @test pairs[:, 1] == [(1, 2), (1, 1), (2, 2), (2, 1)]
    # SMA–ALMA: ALMA has no R/L receptor, so R is its first and L its second.
    @test pairs[:, 2] == [(1, 1), (1, 2), (2, 1), (2, 2)]
    # LMT–ALMA
    @test pairs[:, 3] == [(2, 1), (2, 2), (1, 1), (1, 2)]

    types[:, 3] .= ["R", "X"]
    @test_throws "product letter `L` names no receptor of antenna `ALMA`, whose receptors are R, X" Gustavo.feed_pairs(
        Testing.measurement_set(; antennas = names, antenna_xds = ant)
    )
end

# Every extension must precompile and load. An extension method that shares a
# signature with a stub in `src/` is overwritten on load, which precompilation
# rejects outright — so a missing extension here means the package is broken for
# everyone who loads that trigger, not merely missing a feature. Runs last: each
# extension only activates once its trigger package is loaded.
@testset "extensions load" begin
    for name in (:GustavoFITSFilesExt, :GustavoMakieExt)
        @test Base.get_extension(Gustavo, name) !== nothing
    end
end

@testset "a missing extension is named in the error" begin
    loaded = sprint(showerror, MethodError(load_uvfits, (1,)))
    @test !occursin("defined by an extension", loaded)
    code = """
    using Gustavo
    for call in (() -> load_uvfits("x.uvfits"), () -> plot_gain_phases(1), () -> Gustavo.Fring.plot_coherence(1))
        try
            call()
        catch e
            println(sprint(showerror, e))
        end
    end
    """
    out = read(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`, String)
    @test occursin("load_uvfits is defined by an extension: load FITSFiles first.", out)
    @test occursin("plot_gain_phases is defined by an extension: load Makie (or a backend such as CairoMakie) first.", out)
    @test occursin("plot_coherence is defined by an extension: load Makie", out)
end
