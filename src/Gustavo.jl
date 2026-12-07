"""
    Gustavo

VLBI fringe fitting and station-gain calibration. Data are MSv4: an XRadio.jl
`ProcessingSet` of `MeasurementSet`s, each holding one spectral window. Gustavo
fits calibration models to them with [`fit`](@ref) and applies the solutions with
[`calibrate!`](@ref) or [`calibrate`](@ref).
"""
module Gustavo

import DimensionalData
using DimensionalData: lookup, modify, groupby, dims, Ti, At, AbstractDimVector
using OrderedCollections: OrderedDict
import XRadio
import Zarr
import DiskArrays

# The scheduler types users select for either fan-out level; re-exported so a
# bare `using Gustavo` can name them in
# `ExecutionConfig(outer_executor = …, inner_executor = …)`.
using OhMyThreads: DynamicScheduler, StaticScheduler, GreedyScheduler, SerialScheduler
using OhMyThreads: Scheduler, tforeach, tmap
using OhMyThreads.Schedulers: chunking_enabled, has_nchunks, nchunks

using LinearAlgebra: BLAS, dot
import StatsAPI
using StatsAPI: fit

using DimensionalData: AbstractDimArray, hasdim, branches, metadata, @d
using Statistics: mean, median, median!
using Dates: DateTime, datetime2unix, unix2datetime, year
using AstroLib: ct2lst

# The most tasks `sched` runs at once. An upper bound — a scheduler whose chunk
# count follows the collection (`chunksize`), or that spawns one task per
# element (`chunking = false`), is bounded by the thread count instead.
max_tasks(::SerialScheduler) = 1
max_tasks(s::GreedyScheduler) = s.ntasks
max_tasks(s::Union{DynamicScheduler, StaticScheduler}) =
    (chunking_enabled(s) && has_nchunks(s)) ? nchunks(s) : Threads.nthreads()

include("data/dimensions.jl")
include("data/io.jl")
include("data/antab.jl")
include("data/apriori.jl")
include("data/utilities.jl")
include("data/msv4_schema.jl")
include("data/measurementset.jl")
include("data/autocorrelations.jl")

include("Calibration.jl")
using .Calibration
# Solvers add methods to `model_components`.
import .Calibration: model_components

include("Fring.jl")
using .Fring

include("fitting.jl")

export Calibration, Fring
# Axis names for every array Gustavo stores or returns, so scripts can index
# and slice them without reaching into XRadio or `DimensionalData`.
# `Ti` is DimensionalData's own dim, re-exported here for the same reason.
export Polarization, Frequency, AntennaName, BaselineID, Ti, UVW, Feed, Scan, AntennaPair, FeedPair, SpectralWindow
# UVFITS entry: the reader and writer of a `ProcessingSet`.
export load_uvfits, write_uvfits
export GUSTAVO_VISIBILITY_SCHEMA, feed_pairs
export DynamicScheduler, StaticScheduler, GreedyScheduler, SerialScheduler
export AbstractGauge, PinAntenna, ZeroSumPhase, ByComponent, resolve_gauge
export calibrate, calibrate!
export FringeSearch, FringeClosure, Stationization, OutlierMixture, default_fringe_model, Bandpass,
    Adhoc, default_adhoc_model, JointSmoother, PhaseCal
# The gain-model vocabulary: everything a `model =` argument is written
# in — components, terms, segmentations, feed tyings — under a bare
# `using Gustavo`.
export GainComponent, GainModel, with_antenna
export AbstractPrior, IIDPrior, RandomWalkPrior, OUPrior, CARMAPrior, RealRoot, ComplexRoots
export antenna_components, component_label
export AbstractGainTerm, ConstantTerm, Delay, Dispersion, Rate, Polynomial,
    PolynomialFreq, PolynomialTime
export AbstractFeedTying, PerFeed, SharedFeeds, SingleFeed, ExceptFeed
export AbstractTimeSegmentation, GlobalTime, PerScan, PerIntegration, TimeBlocks,
    InstrumentScans
export AbstractFrequencySegmentation, GlobalFrequency, PerSpectralWindow,
    ChannelBlocks, FreqGroups, BandGroups
# Verbs, solver protocol, execution config.
export fit
export AbstractSolver, ExecutionConfig, ProgressLogger, mapsets, write!
export outer_executor, inner_executor
export each_group, model_components, solution_name, solver_gauge
export supports_antenna_heterogeneity
export scale_weights!, weight_scales, normalize_by_autocorrelations!
export signal_information, flag_low_signal!
export apriori_calibrate!, TsysPlacement, ScanMean, LinearInTime, NearestInTime
export read_antab, Antab
# The solution surface: the container, its components, and serialization.
export CalibrationSolution, ComponentFit
export gains, plot_gain_phases
export save_solution, load_solution

# Unexported because the names are common: a solver author extends `solve`.
public solve, SolveContext
end
