"""
    Calibration

Shared calibration infrastructure for Gustavo: feed/correlation-product
conventions, weighted least-squares solvers, phase-track utilities, and the
unified station gain-model framework used by `Gustavo.Fring` and the
calibration pipeline.
"""
module Calibration

using OhMyThreads: tforeach, DynamicScheduler, SerialScheduler
import XRadio
import DimensionalData
import DensityInterface
import Distributions
using Distributions: Distribution, Normal, AbstractMvNormal, mean, cov, var
using ..Gustavo: Frequency, Polarization, BaselineID, AntennaName, Feed, Ti, feed_pairs
using LinearAlgebra
using LinearSolve
import Graphs
using Statistics: median
using SparseArrays: sparse, findnz
using Dates: Period, Nanosecond, DateTime, datetime2unix

include("Calibration/gauge.jl")
include("Calibration/lsq.jl")
include("Calibration/segmentation.jl")
include("Calibration/terms.jl")
include("Calibration/priors.jl")
include("Calibration/models.jl")
include("Calibration/parameters.jl")
include("Calibration/evaluate.jl")
include("Calibration/solutions.jl")
include("Calibration/solution_store.jl")

"""
    plot_gain_phases(g)
    plot_gain_phases(parent, g)

Gain phase of `g`, a [`gains`](@ref) array reduced to `AntennaName`, `Feed` and
one more dimension: one panel per antenna (rows) and feed (columns), with the
remaining dimension on the x axis. Select that dimension by indexing, e.g.
`plot_gain_phases(gains(sol; Ti = 1))` for phase against frequency or
`plot_gain_phases(gains(sol[:phase]; Ti = 1))` for the phase components alone.
Provided by `GustavoMakieExt`.
"""
function plot_gain_phases end

# The names `Gustavo` re-exports: the gain-model vocabulary and the solution
# surface.
export feed_pairs
export AbstractGauge, PinAntenna, ZeroSumPhase, ByComponent
export AbstractTimeSegmentation, AbstractFrequencySegmentation
export GlobalTime, PerScan, PerIntegration, TimeBlocks, InstrumentScans
export GlobalFrequency, PerSpectralWindow, ChannelBlocks, FreqGroups, BandGroups
export AbstractGainTerm, ConstantTerm, Delay, Dispersion, Rate, Polynomial
export GainComponent, GainModel, with_antenna
export AbstractPrior, IIDPrior, RandomWalkPrior, OUPrior, CARMAPrior, RealRoot, ComplexRoots
export AbstractFeedTying, PerFeed, SharedFeeds, SingleFeed, ExceptFeed
export antenna_components, component_label
export CalibrationSolution, ComponentFit
export gains, plot_gain_phases
export save_solution, load_solution

# For solver and term authors.
public GaugeFreedom, GaugeFreedoms, gauge_constraints, gauge_constraint, gauge_anchor, resolve_gauge
public DataGeometry, GeometryWindow, resolve, fringe_freq_groups
public term_axes, param_shapes, term_eval
public freq_coordinate, time_coordinate, freq_coord_state, time_coord_state
public storage_constructor, storage_arguments
public resolve_prior, phase_components, logamp_components, solver_model
public ParameterLayout, plan_parameters, antenna_blocks, evaluate_gains

end
