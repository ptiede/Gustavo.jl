# ── Station phases integrated out ────────────────────────────────────────────
#
# One scan's frequency-averaged visibilities as
# `V_ab,p(t) = exp(i(φ_a(t) − φ_b(t)))·S_J + noise`, `J` a (station pair, feed
# pair), with each phase track a random walk on the circle and
# `S_J ~ CN(0, P)`, `P` per real part. The posterior is approximated by a
# product of one factor per phase track and one per source term, each updated
# in turn given the others (mean-field variational inference). A track's factor
# is smoothed with von Mises messages, so no 2π branch is ever chosen. The
# log-amplitudes, where the model has them, are at their most probable values
# given those averages (`_fit_amplitudes!`).

# The data of the phase tracks: the sums `r = Σ w·v` and `w` at AP `t`, those of
# source term `j` in `ranges[j]`, which joins the tracks `ends[j]`; `terms[a]`
# lists the source terms on track `a`.
struct PhaseCells
    r::Vector{ComplexF64}
    w::Vector{Float64}
    t::Vector{Int}
    ranges::Vector{UnitRange{Int}}
    ends::Vector{NTuple{2, Int}}
    terms::Vector{Vector{Int}}
end

# ── Von Mises densities ──────────────────────────────────────────────────────
#
# A density `∝ exp(Re(conj(η) e^{iφ}))` has mean direction `angle(η)` and
# concentration `κ = |η|`; its mean resultant length is `A(κ) = I₁(κ)/I₀(κ)`.

# Past this concentration `−2 log A(κ)` is its series in `1/κ`, where `1 − A`
# would lose digits.
const _LARGE_CONCENTRATION = 1.0e3

_log_besseli0(κ) = log(besseli0x(κ)) + κ
_resultant_length(κ) = besseli1x(κ) / besseli0x(κ)

# The circular variance `−2 log A(κ)`: a wrapped normal step of variance `v`
# adds `v` to it.
_circular_variance(κ) = κ > _LARGE_CONCENTRATION ? 1 / κ + 1 / 2κ^2 : -2 * log(_resultant_length(κ))

# The concentration of circular variance `V`.
function _concentration(V)
    V < 1 / _LARGE_CONCENTRATION && return (1 + sqrt(1 + 2V)) / 2V
    A = exp(-V / 2)
    A < 1.0e-6 && return 2A
    κ = A * (2 - A^2) / -expm1(-V)
    for _ in 1:20
        Aκ = _resultant_length(κ)
        step = (Aκ - A) / (1 - Aκ / κ - Aκ^2)
        κ = max(κ - step, κ / 2)
        abs(step) <= 1.0e-10 * κ && break
    end
    return κ
end

# The density `η` after a random-walk step of variance `v`, by the von Mises
# of the same first circular moment.
function _random_walk_step(η, v)
    κ = abs(η)
    (iszero(κ) || iszero(v)) && return η
    V = _circular_variance(κ) + v
    return isfinite(V) ? η * (_concentration(V) / κ) : zero(η)
end

# The log normalizer of a track under the data `y` (`Re(conj(y[t]) e^{iφ(t)})`
# in its log density) and random-walk steps of variance `σ²·Δt[t]` into AP
# `t + 1`, with the forward messages into `α`.
function _phase_filter!(α, y, Δt, σ)
    η = zero(eltype(α))
    logZ = 0.0
    for t in eachindex(α, y)
        t > firstindex(y) && (η = _random_walk_step(η, σ^2 * Δt[t - 1]))
        logZ -= _log_besseli0(abs(η))
        η += y[t]
        logZ += _log_besseli0(abs(η))
        α[t] = η
    end
    return logZ
end

# `E[e^{iφ(t)}]` of the track into `m`, from the forward messages `α`.
function _phase_smoother!(m, α, y, Δt, σ)
    β = zero(eltype(α))
    for t in reverse(eachindex(m, α, y))
        η = α[t] + β
        κ = abs(η)
        m[t] = iszero(κ) ? zero(η) : η / κ * _resultant_length(κ)
        t > firstindex(y) && (β = _random_walk_step(β + y[t], σ^2 * Δt[t - 1]))
    end
    return m
end

# ── The sweep ────────────────────────────────────────────────────────────────

# Track `a`'s data given the other tracks' `m` and the source terms' means `S`.
function _track_data!(y, cells::PhaseCells, a, m, S)
    fill!(y, zero(eltype(y)))
    for j in cells.terms[a]
        p, q = cells.ends[j]
        for k in cells.ranges[j]
            t = cells.t[k]
            y[t] += p == a ? cells.r[k] * conj(S[j]) * m[t, q] : conj(cells.r[k]) * S[j] * m[t, p]
        end
    end
    return y
end

_coherent_sum(cells::PhaseCells, j, m) =
    sum(k -> cells.r[k] * conj(m[cells.t[k], cells.ends[j][1]]) * m[cells.t[k], cells.ends[j][2]], cells.ranges[j])

# The most probable random-walk `σ` given as a density, from the parabola
# through `score` at `log σ = l` and `l ± δ`; a step never lowers `score`.
function _rate_step(score, l, δ = 0.1, reach = 0.5)
    s = (score(l - δ), score(l), score(l + δ))
    curvature = s[1] - 2s[2] + s[3]
    slope = s[3] - s[1]
    x = curvature < 0 ? clamp(-δ * slope / 2curvature, -reach, reach) : copysign(reach, slope)
    trial = isfinite(x) ? (score(l + x), l + x) : (-Inf, l)
    return last(argmax(first, ((s[2], l), trial, (s[1], l - δ), (s[3], l + δ))))
end

_start_rate(prior::RandomWalkPrior) =
    is_fixed_hyper(prior.σ) ? log(prior.σ) : _refined_argmax(l -> _log_hyperprior(prior, [l]), range(-12.0, 6.0; length = 361))

# The power `P` of source terms with coherent sums `N` and total weights `W`, at
# the maximum of `Σ [|N|²/2(W + 1/P) − log(1 + W P)]`: from no term above a
# weight of 10⁻⁴ to ten times the largest term's power.
function _fit_power(N, W)
    lo = log(1.0e-4 / maximum(W))
    hi = log(10 * maximum(((n, w),) -> abs2(n) / w^2 + 1 / w, zip(N, W)))
    f(l) = sum(((n, w),) -> abs2(n) / 2(w + exp(-l)) - log1p(w * exp(l)), zip(N, W))
    return exp(_refined_argmax(f, range(lo, hi; length = 64)))
end

"""
    _marginalize_phases(cells::PhaseCells, Δt, priors, power, groups; tolerance, max_sweeps, start = nothing)

Fit the phase tracks of `cells`, `Δt` the steps between its APs and `priors[a]`
the first-order `RandomWalkPrior` of track `a`. `groups[j]` numbers the source
power of source term `j`; `power` holds each one's value, or is `nothing` to fit
them. Starts from zero phases, or from the result `start` of an earlier fit to
the same tracks, and ends once no
`E[e^{iφ_a}]·E[e^{−iφ_b}]` on the data moves by more than `tolerance` over a
sweep.

Returns `m[t, a] = E[e^{iφ_a(t)}]`, the random-walk rates `σ`, the `power`, and
`converged` with the last `change` and the number of `sweeps`.
"""
function _marginalize_phases(cells::PhaseCells, Δt, priors, power, groups; tolerance, max_sweeps, start = nothing)
    nt, ntrack, nterm = length(Δt) + 1, length(priors), length(cells.ends)
    y, α = zeros(ComplexF64, nt), zeros(ComplexF64, nt)
    m = isnothing(start) ? ones(ComplexF64, nt, ntrack) : copy(start.m)
    logσ = isnothing(start) ? float.(_start_rate.(priors)) : log.(start.σ)
    W = [sum(view(cells.w, rng)) for rng in cells.ranges]
    N = [_coherent_sum(cells, j, m) for j in 1:nterm]
    P = isnothing(power) ? zeros(maximum(groups)) : float.(power)
    members = [findall(==(g), groups) for g in eachindex(P)]
    S = zeros(ComplexF64, nterm)
    function update_sources!()
        isnothing(power) && (P .= [_fit_power(view(N, js), view(W, js)) for js in members])
        return S .= N ./ (W .+ inv.(view(P, groups)))
    end
    update_sources!()
    before = copy(m)
    baseline(x, j, t) = x[t, cells.ends[j][1]] * conj(x[t, cells.ends[j][2]])
    # The rates stay at their start until the tracks have left theirs.
    warmup = isnothing(start) ? 3 : 0
    change = Inf
    for sweep in 1:max_sweeps
        copyto!(before, m)
        for a in 1:ntrack
            _track_data!(y, cells, a, m, S)
            if sweep > warmup && !is_fixed_hyper(priors[a].σ)
                logσ[a] = _rate_step(l -> _phase_filter!(α, y, Δt, exp(l)) + _log_hyperprior(priors[a], [l]), logσ[a])
            end
            _phase_filter!(α, y, Δt, exp(logσ[a]))
            _phase_smoother!(view(m, :, a), α, y, Δt, exp(logσ[a]))
            foreach(j -> N[j] = _coherent_sum(cells, j, m), cells.terms[a])
            update_sources!()
        end
        change = maximum(j -> maximum(k -> abs(baseline(m, j, cells.t[k]) - baseline(before, j, cells.t[k])), cells.ranges[j]), 1:nterm)
        sweep > warmup && change <= tolerance && return (; m, σ = exp.(logσ), power = P, converged = true, change, sweeps = sweep)
    end
    return (; m, σ = exp.(logσ), power = P, converged = false, change, sweeps = max_sweeps)
end

# ── The adhoc solve ──────────────────────────────────────────────────────────

# Whether `tc`'s prior is a random walk of a phase that starts uniform on the
# circle.
function _circular_walk(tc)
    p = resolve_prior(tc)
    return p isa NamedTuple && keys(p) == (:Ti,) && p.Ti isa RandomWalkPrior && p.Ti.order == 1 && isnothing(p.Ti.init)
end

# The expected log posterior over the log-amplitudes, at the source terms'
# best factors, is `Σ_J c_J |N_J|²/2D_J` with `N_J = Σ r·conj(m_a)·m_b·e^{ℓ_a+ℓ_b}`,
# `D_J = Σ w·e^{2(ℓ_a+ℓ_b)}` and `c_J = W P/(1 + W P)`: the joint solve's
# objective with `S` profiled out, for the sums `c·r·conj(m_a)·m_b` and `c·w`.
# `r0` holds the cells' sums as observed; `cells.r` takes them times each
# cell's `e^{ℓ_a+ℓ_b}` over its RMS over the source term. Starts from the
# parameters in `blocks`, under the priors of the fit `previous`, or at the
# medians of their hyperpriors without one.
function _fit_amplitudes!(cells::PhaseCells, r0, fit, groups, terms, blocks, rbar, ti, geom; previous, kw...)
    baselines, products = dims(rbar, AntennaPair), dims(rbar, FeedPair)
    plane = (Scan(1:1), baselines, products, dims(rbar, Ti))
    r, w = zeros(ComplexF64, plane), zeros(Float64, plane)
    for (j, rng) in pairs(cells.ranges)
        (; pair, feeds) = terms[j]
        WP = sum(view(cells.w, rng)) * fit.power[groups[j]]
        c = WP / (1 + WP)
        a, b = cells.ends[j]
        for k in rng
            t = cells.t[k]
            r[1, pair, feeds, t] = c * r0[k] * conj(fit.m[t, a]) * fit.m[t, b]
            w[1, pair, feeds, t] = c * cells.w[k]
        end
    end
    key(chain) = (chain.block, chain.station, chain.node)
    resolved = isnothing(previous) ? nothing : Dict(key(chain) => chain.prior for chain in previous.amp)
    start_priors(t) = isnothing(resolved) ? _hyper_start(t.prior) : resolved[key(t.chain)]
    amp = solve_joint_gains!(
        (; phase = typeof(blocks)[], logamp = [blocks]), (; r, w), geom;
        cover = [(t, 1) for _ in 1:1, t in ti], gauge = ZeroSumPhase(), start_priors, kw...,
    )
    (; sg) = amp.gains
    station = Dict(n => i for (i, n) in pairs(geom.antennas))
    function logamp(a, f, t)
        n = sg.index[station[a], f, 1, t]
        return iszero(n) || isnan(amp.gains.amp[n]) ? 0.0 : amp.gains.amp[n]
    end
    for (j, rng) in pairs(cells.ranges)
        (a, b), (fa, fb) = lookup(baselines)[terms[j].pair], lookup(products)[terms[j].feeds]
        g = [exp(logamp(a, fa, cells.t[k]) + logamp(b, fb, cells.t[k])) for k in rng]
        g ./= sqrt(sum(view(cells.w, rng) .* g .^ 2) / sum(view(cells.w, rng)))
        view(cells.r, rng) .= view(r0, rng) .* g
    end
    return amp
end

_check_adhoc_model(::AbstractStrategy, model) = nothing
function _check_adhoc_model(::MarginalizePhases, model)
    example = "default_adhoc_model(; phase = RandomWalkPrior(; σ = LogNormal(log(0.17), 1.0)))"
    trees = [(; model.phase, model.logamp); [Calibration.antenna_components(model, k) for k in keys(model.antennas)]]
    for tree in trees
        for tc in Calibration._flatten_components(tree.logamp)
            _joint_prior(tc) || throw(
                ArgumentError(
                    "MarginalizePhases needs an IIDPrior, or an OUPrior, a CARMAPrior or a RandomWalkPrior with an `init` " *
                        "along Ti on the logamp, got $(tc.prior): use model = $example",
                ),
            )
        end
        for tc in Calibration._flatten_components(tree.phase)
            _circular_walk(tc) || throw(
                ArgumentError(
                    "MarginalizePhases needs a first-order RandomWalkPrior without an `init` along Ti on the phase, " *
                        "got $(tc.prior): use model = $example",
                ),
            )
        end
    end
    return nothing
end

function _solve_adhoc!(
        strategy::MarginalizePhases, blocks, rbar, wbar, ti, geom::DataGeometry, gauge::AbstractGauge;
        source::ConstantSource, field, receptors, executor = SerialScheduler(), hyper_optimizer = LBFGSB(m = 20), hyper_tolerance = 0.1,
    )
    times = geom.times[ti]
    issorted(times; lt = <=) || throw(ArgumentError("MarginalizePhases: the APs' times must increase"))
    (; cells, tracks, terms) = _phase_cells(blocks.phase, rbar, wbar, geom)
    priors = [blocks.phase[t.block].plan.priors[t.station].Ti for t in tracks]
    power, groups = _term_powers(source, terms, rbar, field, receptors, geom)
    (; tolerance, max_sweeps) = strategy
    fit = _marginalize_phases(cells, diff(times), priors, power, groups; tolerance, max_sweeps)
    logamp = _unfit_priors(geom)
    if !isnothing(blocks.logamp)
        r0, left = copy(cells.r), max_sweeps - fit.sweeps
        change, amp = Inf, nothing
        while change > tolerance && fit.converged && left > 0
            before = copy(cells.r)
            amp = _fit_amplitudes!(
                cells, r0, fit, groups, terms, blocks.logamp, rbar, ti, geom;
                tolerance = 0.1, hyper_optimizer, hyper_tolerance, executor, previous = amp, warn_free = isnothing(amp),
            )
            change = maximum(((r, b, r0),) -> iszero(r0) ? 0.0 : abs(r - b) / abs(r0), zip(cells.r, before, r0))
            fit = _marginalize_phases(cells, diff(times), priors, power, groups; tolerance, max_sweeps = left, start = fit)
            left -= fit.sweeps
            logamp = _fit_priors(amp.amp, blocks.logamp, geom, amp.gains.sg, amp.gains.amp)
        end
        isnothing(amp) && @warn "MarginalizePhases: the log-amplitudes are not fit, as the phases alone took all $max_sweeps sweeps."
        (!isnothing(amp) && fit.converged && change > tolerance) && @warn "MarginalizePhases: the log-amplitudes did not settle in " *
            "$max_sweeps sweeps: the last fit moved a correlation's gain by $change of itself, against a tolerance of $tolerance."
    end
    fit.converged || @warn "MarginalizePhases did not converge in $max_sweeps sweeps: the last one moved a " *
        "baseline's mean phase factor by $(fit.change), against a tolerance of $tolerance."

    covered = falses(length(times), length(tracks))
    for (j, rng) in pairs(cells.ranges), a in cells.ends[j]
        covered[view(cells.t, rng), a] .= true
    end
    phase = stack(x -> unwrap_phase_track(angle.(x)), eachcol(fit.m))
    _meet_track_gauge!(phase, cells, tracks, blocks.phase, gauge)

    prior = _unfit_priors(geom)
    resultant = fill(NaN, AntennaName(geom.antennas), Feed(1:geom.nfeed), Ti(times))
    for (a, track) in pairs(tracks)
        b = blocks.phase[track.block]
        b.θ[1, track.node, 1, ti, track.station] .= view(phase, :, a)
        station = b.antennas[track.station]
        for f in 1:geom.nfeed
            _feed_node(b.plan.tying, f) == track.node || continue
            prior[station, f] = RandomWalkPrior(; σ = fit.σ[a])
            view(resultant, station, f, :) .= ifelse.(view(covered, :, a), abs.(view(fit.m, :, a)), NaN)
        end
    end
    P = fill(NaN, dims(rbar, AntennaPair), dims(rbar, FeedPair))
    foreach((term, g) -> P[AntennaPair(term.pair), FeedPair(term.feeds)] = fit.power[g], terms, groups)
    return (; priors = (; phase = prior, logamp), report = (; resultant, power = P))
end

# The cells of the cross-correlations with weight, the tracks they reach as
# `(; block, station, node)`, `station` the index in the block, and the
# (station pair, feed pair) of each source term as indices into `rbar`.
function _phase_cells(blocks, rbar, wbar, geom)
    r, w = map(x -> parent(permutedims(x, (Ti, AntennaPair, FeedPair))), (rbar, wbar))
    station = Dict(n => i for (i, n) in pairs(geom.antennas))
    home = Dict(a => (j, i) for (j, b) in pairs(blocks) for (i, a) in pairs(b.antennas))
    numbered = OrderedDict{@NamedTuple{block::Int, station::Int, node::Int}, Int}()
    rs, ws, ts = ComplexF64[], Float64[], Int[]
    ranges, ends = UnitRange{Int}[], NTuple{2, Int}[]
    terms = @NamedTuple{pair::Int, feeds::Int}[]
    function track(a, f)
        haskey(home, a) || return nothing
        j, i = home[a]
        node = _feed_node(blocks[j].plan.tying, f)
        return iszero(node) ? nothing : (; block = j, station = i, node)
    end
    for (bi, (a, b)) in pairs(lookup(rbar, AntennaPair)), (fi, (fa, fb)) in pairs(lookup(rbar, FeedPair))
        a == b && continue
        ks = findall(>(0), view(w, :, bi, fi))
        isempty(ks) && continue
        pair = (track(station[a], fa), track(station[b], fb))
        any(isnothing, pair) && continue
        push!(ends, map(t -> get!(() -> length(numbered) + 1, numbered, t), pair))
        push!(ranges, (length(rs) + 1):(length(rs) + length(ks)))
        push!(terms, (; pair = bi, feeds = fi))
        append!(rs, view(r, ks, bi, fi))
        append!(ws, view(w, ks, bi, fi))
        append!(ts, ks)
    end
    isempty(ranges) && throw(ArgumentError("MarginalizePhases: no station phase has data to fit."))
    of_track = [findall(e -> a in e, ends) for a in 1:length(numbered)]
    return (; cells = PhaseCells(rs, ws, ts, ranges, ends, of_track), tracks = collect(keys(numbered)), terms)
end

# The source powers `power`, `nothing` where the solve fits them, and the number
# of each source term's: one per term from a table, and one per unordered pair
# of receptor types to fit.
function _term_powers(source::ConstantSource, terms, rbar, field, receptors, geom)
    pairs_, feeds = lookup(rbar, AntennaPair), lookup(rbar, FeedPair)
    return (; power = [_table_power(source.power, field, pairs_[t.pair], feeds[t.feeds]) for t in terms], groups = eachindex(terms))
end
function _term_powers(::ConstantSource{ScanPower}, terms, rbar, field, receptors, geom)
    station = Dict(n => i for (i, n) in pairs(geom.antennas))
    types = map(terms) do t
        (a, b), (fa, fb) = lookup(rbar, AntennaPair)[t.pair], lookup(rbar, FeedPair)[t.feeds]
        minmax(receptors[fa, station[a]], receptors[fb, station[b]])
    end
    distinct = unique(types)
    return (; power = nothing, groups = [findfirst(==(t), distinct) for t in types])
end

# Moves `phase[t, a]` onto `gauge` by one constant per AP and group of tracks
# that the AP's data join, which cancels from every correlation.
function _meet_track_gauge!(phase, cells::PhaseCells, tracks, blocks, gauge)
    node = LinearIndices(phase)
    edges = Set((node[cells.t[k], a], node[cells.t[k], b]) for ((a, b), rng) in zip(cells.ends, cells.ranges) for k in rng)
    weight = zeros(length(node))
    for ((a, b), rng) in zip(cells.ends, cells.ranges), k in rng
        weight[node[cells.t[k], a]] += cells.w[k]
        weight[node[cells.t[k], b]] += cells.w[k]
    end
    compid, ncomp, _ = connected_components(length(node), edges)
    members = [Int[] for _ in 1:ncomp]
    foreach(n -> iszero(compid[n]) || push!(members[compid[n]], n), vec(node))
    at = CartesianIndices(phase)
    freedoms = map(members) do nodes
        own = [tracks[at[n][2]] for n in nodes]
        GaugeFreedom(;
            nodes, antenna = [blocks[t.block].antennas[t.station] for t in own], feed = [t.node for t in own],
            scan = zeros(Int, length(nodes)), component = [blocks[t.block].plan.path for t in own],
            observable = fill(:phase, length(nodes)), direction = ones(length(nodes)), weight = weight[nodes],
        )
    end
    C, d = _bandpass_gauge_system(gauge, GaugeFreedoms{Float64}(freedoms, length(node)))
    shift = (d .- C * vec(phase)) ./ (C * ones(length(node)))
    foreach((nodes, c) -> view(phase, nodes) .+= c, members, shift)
    return phase
end
