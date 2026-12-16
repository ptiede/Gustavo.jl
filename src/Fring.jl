"""
    Fring

VLBI fringe fitting on top of the unified `Gustavo.Calibration` model framework
and the Gustavo visibility model (EHT-HOPS-inspired, Blackburn et al.
2019, but with globally-closing per-feed solutions): per-baseline FFT
delay/rate search, stationization, bandpass and adhoc-phase stages, and the
diagnostics over them.
"""
module Fring

using OhMyThreads: tforeach, tmap, DynamicScheduler, SerialScheduler, TaskLocalValue
using ..Gustavo: Frequency, BaselineID, Feed, FeedNode, Polarization, Scan, AntennaPair, FeedPair, SpectralWindow, AntennaName,
    feed_pairs, check_layer_axes, _cell_plane, max_tasks, _one_member
using ..Calibration
import XRadio
import LinearSolve
import Optimization
using OptimizationLBFGSB: LBFGSB
import SelectedInversion
using OrderedCollections: OrderedDict
using DensityInterface: logdensityof
using Distributions: LogNormal, Chisq, ccdf, Rician, logpdf
using ..Calibration: DataGeometry, GeometryWindow, GaugeFreedom, GaugeFreedoms, term_axes, resolve_prior,
    phase_components, logamp_components, plan_parameters, antenna_blocks, fringe_freq_groups,
    segment_groups, time_segment_ids, is_fixed_hyper, gauge_antenna_order
using ..Calibration: ComponentPlan,
    _flatten_components, _component_leaf, _feed_node, nfeed_blocks, nparams_per_block, _block_index, component_is_per_scan,
    _segment_lookup, _frequency_segment_lookup, _time_segment_lookup,
    _freq_group_ranges, _init_moments, _call_string, _gauge_system, _gauge_for, _leaf_paths
# Numeric kernels the model layer keeps off its public surface.
using ..Calibration: weighted_regularized_least_squares, FactoredWLS,
    unwrap_phase_track, connected_components
using FFTW: fft, fftfreq, plan_fft, MEASURE
import DimensionalData
using DimensionalData: lookup, dims, dimnum, Ti, At, DimArray, DimStack, AbstractDimArray, AbstractDimStack, @d
using Statistics: median, mean, quantile
using Random: Xoshiro, randn!
using LinearAlgebra
using SparseArrays: SparseMatrixCSC, sparse, spzeros, spdiagm, findnz, nnz, nzrange, nonzeros, rowvals, blockdiag, dropzeros!, CHOLMOD
import Graphs
using StaticArrays: SMatrix, SVector, SOneTo, StaticVector
using DifferentiationInterface: AutoSparse, AutoForwardDiff, prepare_jacobian, jacobian, gradient, hessian
using SparseConnectivityTracer: TracerSparsityDetector
using SparseMatrixColorings: GreedyColoringAlgorithm
import ForwardDiff
using Bessels: besseli0x, besseli1x

include("Fring/search.jl")
include("Fring/stationize.jl")
include("Fring/statespace.jl")
include("Fring/branches.jl")
# Fitting one track's parameter blocks under a component prior, independent of
# any solver stage.
include("Fring/prior_fits.jl")
include("Fring/weighted_sums.jl")
include("Fring/source_terms.jl")
include("Fring/adhoc.jl")
# The composable-pipeline engine: the solver capability checks, the
# search over one streamed scan group, the model/plan routers, and the three
# carved-out stage implementations the fits call into.
include("Fring/capability.jl")
include("Fring/scan_search.jl")
include("Fring/search_stage.jl")
include("Fring/model_plans.jl")
include("Fring/bandpass_stage.jl")
include("Fring/bandpass_data.jl")
include("Fring/station_gains.jl")
include("Fring/bandpass_priors.jl")
include("Fring/bandpass_map.jl")
include("Fring/bandpass_solve.jl")
include("Fring/joint_gains.jl")
include("Fring/phase_marginal.jl")
include("Fring/coherence.jl")
include("Fring/diagnostics.jl")
include("Fring/bandpass_diagnostics.jl")

# ── Plot stubs — implemented by `GustavoMakieExt`. Load Makie or CairoMakie
# to enable plotting.
"""
    plot_fringe_search(m::FringeSearchMap; zoom)
    plot_fringe_search(parent, m; zoom)

HOPS-style fringe-search diagnostic for one baseline of one scan — the plot for
judging a suspected false fringe, from [`fringe_search_map`](@ref). Draws the delay–rate matched-filter SNR
surface with delay/rate cross-sections through the peak, titled with the map's
`refdims` (scan, baseline, feed pair), the refined detection (delay, rate,
SNR) and its false-alarm probability. A real
fringe is a single sharp peak far above the sidelobe forest with `pfa ≪ 1`; a
false fringe barely clears the forest (`pfa` not small) and shows several
comparable-height peaks. Provided by `GustavoMakieExt`.

`zoom` sets the view: a number centers both axes on the peak over that many
main-lobe widths (default 24), and `false` shows the whole searched window. The
main lobe is a few grid cells wide against a window sized for the clock search,
so the unzoomed plane resolves the alias structure but not the peak itself. `pfa` and the SNR normalization come
from the full plane either way.
"""
function plot_fringe_search end

"""
    plot_coherence(coh; nlabel = 0)
    plot_coherence(parent, coh; nlabel = 0)

Coherence factor η against time-averaging interval and frequency-averaging
width for one scan and feed pair of a [`coherence_report`](@ref) result,
selected first (`coh[Scan = 1, FeedPair = At((1, 1))]`): log-scaled panels with
a faint trace per antenna pair and the pooled η bold. `nlabel` colors and
labels the `nlabel` antenna pairs with the lowest η at the longest time
interval. Provided by `GustavoMakieExt`.
"""
function plot_coherence end

export FringeSearch, FullGrid, HierarchicalMBD
export FringeSearchMap, FringeDelay, FringeRate, fringe_search_map, fringe_pfa, fringe_snr_cut
export Stationization, antenna_closure_residuals
export LeastSquares, SoftL1, OutlierMixture
export default_fringe_model, default_adhoc_model, default_adhoc_phase_prior, default_adhoc_logamp_prior
export AbstractSourceModel, ConstantSource, ScanPower, AbstractStrategy, MAPSource, MarginalizeSource, MarginalizePhases, source_power_statistics, source_power
export JointSmoother
export TrackStatus, TrackNoData, TrackSolved, TrackFlat
export fringe_snr_table, fringe_detections, cat_scans
export fringe_antenna_solutions, fringe_antenna_flags
export baseline_spectra, freq_group_coherence
export normalized_residuals, scan_intervals, step_tests
export chi2, tss
export baseline_delays, delay_closure
export plot_fringe_search, plot_coherence
export coherence_report, AveragingTime, AveragingBandwidth

# For solver authors.
public AbstractRobustLoss, FreqGroup, Triangle
public can_fit, validate_model

end
