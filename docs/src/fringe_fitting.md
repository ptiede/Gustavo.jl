```@meta
CurrentModule = Gustavo.Fring
```

# [Fringe fitting](@id fringe-fitting)

Fringe fitting estimates, for each station, the delay and fringe rate that
align the visibility phasor across frequency and time. It proceeds in two
stages. The first estimates a delay, rate and phase for each baseline and
correlation product separately, by maximizing a matched filter. The second
treats the delays and rates as differences of per-station quantities and
solves for the stations by weighted least squares.

A station phase common to the whole band is not solved. It trades against the
source's own phase, so the data do not determine it without a source model; it
is left in the data for imaging or self-calibration. A phase that differs
between frequency segments, such as one per spectral window, is determined by
the differences between segments and can be solved (see
[Phase per frequency segment](@ref fringe-window-phase)).

Both stages are derived below. The choice of which parameters are solved, at
what time and frequency resolution, and with what tying across feeds belongs to
the gain model, described in
[Specifying gain models](@ref specifying-models); the fringe stage's model is a
phase-only [`GainModel`](@ref Gustavo.Calibration.GainModel). The search's
options are a [`FringeSearch`](@ref Gustavo.Fring.FringeSearch), fit on the
data, and the station solve's are fields of
[`FringeClosure`](@ref Gustavo.FringeClosure), fit on the search's detections. Phase sense,
parameter signs and units are fixed in [Conventions](@ref conventions).

The diagnostics on this page, such as [`fringe_snr_table`](@ref) and
[`fringe_search_map`](@ref), are exported from `Gustavo.Fring`; a script that
calls them starts with `using Gustavo, Gustavo.Fring`.

## Matched filter

Write the visibility measured on one baseline, for one correlation product, at
frequency ``f`` and time ``t`` as

```math
V(f, t) = A \exp\!\big(i[\varphi + 2\pi\tau(f - f_0) + 2\pi\dot{r}(t - t_0)]\big) + n(f, t),
```

with amplitude ``A``, group delay ``\tau``, fringe rate ``\dot r``, and phase
``\varphi`` referred to a reference frequency ``f_0`` and epoch ``t_0``. The
noise ``n`` is circular complex Gaussian, independent between samples, with
variance ``\sigma^2(f,t) = 1/w(f,t)``; the weights ``w`` stored beside the
visibilities are inverse variances.

The maximum-likelihood estimate minimizes

```math
\chi^2(A, \varphi, \tau, \dot r) = \sum_{f,t} w \left| V - A e^{i\psi} \right|^2,
\qquad \psi = \varphi + 2\pi\tau(f - f_0) + 2\pi\dot r(t - t_0).
```

Expanding the square,

```math
\chi^2 = \sum w |V|^2 - 2\,\mathrm{Re}\Big[A e^{i\varphi} \overline{D(\tau, \dot r)}\Big] + A^2 \sum w,
```

where every dependence on the data has collected into

```math
D(\tau, \dot r) = \sum_{f,t} w(f,t)\, V(f,t)\, \exp\!\big(-2\pi i[\tau(f - f_0) + \dot r(t - t_0)]\big).
```

For fixed ``(\tau, \dot r)`` the minimum over the linear parameters is at

```math
\hat\varphi = \arg D(\tau, \dot r), \qquad \hat A = \frac{|D(\tau, \dot r)|}{\sum w},
```

and substituting them back gives

```math
\chi^2_{\min}(\tau, \dot r) = \sum w |V|^2 - \frac{|D(\tau, \dot r)|^2}{\sum w}.
```

Minimizing ``\chi^2`` is therefore equivalent to maximizing ``|D|``. The two
nonlinear parameters are estimated by a search over ``(\tau, \dot r)``, and the
two linear parameters follow in closed form. ``D`` is the matched filter for
this model.

A sample contributes to the sums when its flag is unset, its visibility is
finite, and its weight is finite and positive. Flags and weights are
independent, so clearing a flag restores a sample at the weight it already
carried.

`fit(FringeSearch(...), ps)` performs this search on every cross baseline and feed pair of a
scan group, joining each baseline's spectral windows into one plane so the
delay search spans them all; autocorrelations are excluded. Each search returns a [`Detection`](@ref),
holding ``\hat\tau``, ``\hat{\dot r}``, ``\hat\varphi``, ``\hat A``, a
signal-to-noise ratio and a false-alarm probability.

## FFT evaluation

Let the channel frequencies and timestamps lie on uniform grids,
``f_k = f_\mathrm{lo} + k\,\Delta f`` for ``k = 0,\dots,N-1`` and
``t_j = t_\mathrm{lo} + j\,\Delta t`` for ``j = 0,\dots,M-1``. Absorbing the
constant offsets into a phase factor,

```math
D(\tau, \dot r) \propto \sum_{k,j} G_{kj} \exp\!\big(-2\pi i [\tau \Delta f\, k + \dot r \Delta t\, j]\big),
\qquad G_{kj} = w_{kj} V_{kj},
```

a two-dimensional DFT of the weighted visibilities: delay is conjugate to
frequency and rate is conjugate to time. Evaluating it on the FFT grid
``\tau_m = m/(N\Delta f)``, ``\dot r_l = l/(M \Delta t)`` costs
``O(NM\log NM)`` for all cells together, against ``O(NM)`` for each trial pair
evaluated directly.

Grid points with no contributing sample, whether flagged, unweighted, or lying
in a gap between bands, are set to zero. They then contribute nothing to ``D``
and nothing to ``\sum w``.

### Delay resolution and zero padding

Take uniform weights over ``N`` contiguous channels and hold ``\dot r`` at its
true value. Then

```math
|D(\tau)| \propto \left| \sum_{k=0}^{N-1} e^{-2\pi i \tau \Delta f k} \right|
= \left| \frac{\sin(\pi N \Delta f \tau)}{\sin(\pi \Delta f \tau)} \right|,
```

a Dirichlet kernel whose first null is at ``\tau = 1/(N\Delta f) = 1/B``, with
``B`` the spanned bandwidth. The response to a delay error is therefore a peak
of width of order ``1/B``. This is the delay resolution, and it is set by the
span of the frequency axis rather than by the number of samples on it.

The FFT samples this peak at spacing ``1/B``, approximately one sample per main
lobe. The largest sampled cell is then displaced from the true maximum by up to
half a cell, an effect termed scalloping. Padding the grid with ``P-1`` zeros
per sample, the `oversample` factor ``P``, interpolates the same continuous
response onto a grid of spacing

```math
\delta\tau = \frac{1}{P N \Delta f} = \frac{1}{PB},
```

so ``P`` is the number of grid cells laid across the main lobe. Padding adds no
information; it evaluates an existing response more finely.

Zero padding does not remove scalloping, so the grid cell is not reported.
Maximized over amplitude and phase, the single-baseline model's log-likelihood
is ``|D(\tau, \dot r)|^2 / 2\sum w``, so the FFT grid is that likelihood
sampled on a lattice. The search takes the in-window grid maximum as a
starting point and maximizes ``|D|^2`` off the grid by Newton's method
(`_mle`), with the gradient and Hessian of the sum evaluated exactly at each
step, each step held within one grid cell and accepted only if it raises
``|D|``. The amplitude and phase are read from the exact value at the maximum,

```math
D_\mathrm{ref} = \sum w V \exp\!\big(-2\pi i[\hat\tau(f - f_0) + \hat{\dot r}(t - t_0)]\big),
\qquad \hat A = \frac{|D_\mathrm{ref}|}{\sum w},
\qquad \hat\varphi = \arg D_\mathrm{ref},
```

referred directly to ``(f_0, t_0)``, so no grid-origin rotation enters the
result.

``P`` therefore controls which local maximum the refinement starts in, not the
precision with which that maximum is then located.

### Multi-band aliasing

For contiguous channels the delay window contains a single peak, and scalloping
affects only precision, which the refinement recovers. A gapped axis does not
have this property.

Partition the channels into bands ``b`` with origins ``f_b``. Splitting the sum
over bands,

```math
D(\tau, \dot r) = \sum_b e^{-2\pi i \tau (f_b - f_1)} D_b(\tau, \dot r),
\qquad
D_b(\tau, \dot r) = \sum_{f \in b,\, t} w V e^{-2\pi i [\tau(f - f_b) + \dot r (t - t_0)]}.
```

Each ``|D_b|`` varies with ``\tau`` on the scale ``1/B_\mathrm{band}`` set by
one band's width, while the exponential prefactors vary on the scale
``1/\mathrm{span}``. If the band origins are commensurate with spacing
``\delta``, the prefactor sum is periodic in ``\tau`` with period ``1/\delta``,
so the response carries a comb of alias peaks at that spacing, of comparable
height, under an envelope of width ``1/B_\mathrm{band}``.

A scalloped main peak may then fall below one of its aliases. The refinement
does not recover this case, since it converges to the local maximum it was
started in. The required ``P`` is therefore set by the need to distinguish comb
teeth, not by the width of a single peak. The relevant quantity is the
sparsity

```math
s = \frac{N_\mathrm{grid}}{N_\mathrm{chan}},
```

the number of bins in the common grid over the number of channels occupied;
``s = 1`` for a contiguous axis and ``s \gg 1`` for a sparse one.
`oversample = :auto` (the default) reads ``P`` from it:

| Sparsity ``s`` | ``P`` |
|:---------------|:------|
| ``s < 2`` | 2 |
| ``2 \le s < 3`` | 4 |
| ``s \ge 3`` | 8 |

The thresholds are empirical. Injected fringes were scored on how often the
recovered delay landed on the correct peak, swept over sparsity and
signal-to-noise: ``P = 2`` suffices to ``s \approx 1.5``; ``P = 4`` is
indistinguishable from ``P = 8`` up to ``s \approx 3``; at ``s = 4``, ``P = 8``
exceeds ``P = 4`` by one to three percentage points. At ``P = 1``
identification fails at all signal-to-noise ratios, the failure being geometric
rather than statistical. See [`_resolve_oversample`](@ref).

The time axis is padded by its own factor, read the same way from its own
sparsity, so contiguous integrations get ``P = 2`` whatever the frequency axis
needs. Injected fringes on gapped time axes follow the same thresholds:
``P = 2`` holds to a sparsity of 1.25, and at sparsity 2 ``P = 4`` is needed and
``P = 8`` adds nothing. An explicit positive integer overrides `:auto` on both
axes. Since `:auto` is a function of the axes alone, replaying a recorded
[`FringeSearch`](@ref) on the same data reproduces the same grid.

The `delay_window` and `rate_window` restrict where the peak is sought. They do
not reduce the cost of the FFT, which spans the whole plane in either case;
they reduce the number of independent trials entering the false-alarm
probability below. A window narrower than the true spread of a parameter
excludes the correct solution. A rate window reaching beyond
``\pm 1/(2\Delta t)`` admits peaks that are aliases of the rate's own wrap.

## Search algorithms

[`FullGrid`](@ref) evaluates the transform above on a single grid spanning the
whole frequency axis. When narrow bands are spread over a wide span that grid
is mostly zeros: its size is ``N_\mathrm{grid} = s N_\mathrm{chan}`` with
``s \gg 1``, and both the transform and the memory traffic scale with it.

[`HierarchicalMBD`](@ref) evaluates the same filter through the band
factorization derived above, in two stages:

1. For each band ``b``, a small two-dimensional FFT over that band's channels
   and the time axis gives ``D_b`` on a coarse grid of in-band delay — the
   single-band delay (SBD) — and rate. Only the windowed block is kept.
2. For each SBD bin, a small one-dimensional FFT over the band origins,
   gridded on a coarse common spacing ``\Delta_{bc}``, gives the multi-band
   delay (MBD) and rate. The peak is then taken over the resulting
   three-dimensional (SBD, MBD, rate) cube.

The second stage's transform is periodic with ambiguity
``\mathcal{A} = 1/\Delta_{bc}``, and the SBD bin width ``1/B_\mathrm{band}``
can be comparable to ``\mathcal{A}``, so the correct cycle cannot be chosen by
rounding to the SBD estimate. Every candidate
``\tau = \mathrm{mbd} + k\mathcal{A}`` lying within about 1.5 SBD bins of the
SBD estimate and inside the delay window is instead a starting point for the
same maximum-likelihood step as on the full-grid path, and the candidate whose
maximum is highest is retained. The exact filter responds to the in-band
slope, which is the quantity that distinguishes the candidates.

`algorithm = :auto` (the default) selects `HierarchicalMBD` when the common
grid would exceed four times the occupied channel count, on a sorted,
non-degenerate axis, and `FullGrid` otherwise. Contiguous data takes the full
grid; sparse layouts take the hierarchical path, and `:auto` runs the full grid
where the band geometry cannot support the factorization, in particular on an
axis with fewer than two bands. An explicit `HierarchicalMBD()` throws there
instead. Both paths use the same noise
and detection statistics, so their detections are directly comparable.

### Per-window readout

A search of a scan with two or more spectral windows also measures each
window ``s`` at the joint peak ``(\hat\tau, \hat{\dot r})``. Each window's
delay ``\tau_s`` maximizes its own matched filter at the joint rate,

```math
|D_s(\tau)| = \Big|\sum_{f \in s} \sum_t w V \exp\!\big(-2\pi i[\tau(f - f_s) + \hat{\dot r}(t - t_0)]\big)\Big|,
```

by the same Newton step as the joint peak with the rate held fixed, started at
``\hat\tau`` with steps of at most one resolution element ``1/B_s`` of the
window. The window's phase is
``\arg D_s(\tau_s)``, referred to its mean frequency ``f_s`` and the epoch
``t_0``; its amplitude and SNR are ``|D_s|/\sum w`` and
``|D_s|/\sqrt{\sum w}``, with the sums over the window's samples. A
single-channel window has no delay, only a phase, amplitude and SNR.

The joint detection is not changed, so every window shares its rate and
`pfa`. When the windows are aligned, the joint matched filter is the coherent
sum of the window filters, and the joint SNR is the windows' SNRs added in
quadrature, ``\sqrt{N}`` times the per-window SNR for ``N`` equal windows. A
phase or delay offset between windows lowers the joint SNR below that sum,
and the per-window readout measures those offsets.

## Detection statistics

### Noise model

Each visibility is ``V_k = s_k + n_k``, where the noise ``n_k`` has independent
real and imaginary parts of equal variance, and the weight is the inverse of
that per-component variance:

```math
\operatorname{Re} n_k,\ \operatorname{Im} n_k \sim \mathcal{N}\!\left(0,\ \frac{1}{w_k}\right),
\qquad
\mathbb{E}|n_k|^2 = \frac{2}{w_k}.
```

This is the convention of the radiometer equation: `XRadio.fitsidi2msv4`
writes ``w = f \cdot 2\Delta\nu\,\tau / (A_a A_b)``, the inverse variance of
each of the real and imaginary parts of a visibility whose correlation
coefficient is ``V / \sqrt{A_a A_b}`` (``A`` the autocorrelation amplitudes). The
coefficient as the correlator writes it is not corrected for quantization, and
neither is its weight. A
weight column that departs from it (a station whose weights are off by a
factor) is corrected before fitting with `scale_weights!`;
`weight_scales` estimates the factor per (polarization, baseline) from the
scatter between consecutive time samples, `scale_weights!(ms, weight_scales(ms))`.

### The matched filter under noise

The matched filter at a trial (delay, rate) is
``D = \sum_k w_k V_k e^{-i\theta_k}`` with ``\theta_k`` the trial phase of
sample ``k``. Under the null hypothesis ``V = n``, ``D`` is a weighted sum of
independent circular Gaussians, and rotating a circular Gaussian by
``e^{-i\theta_k}`` leaves its distribution unchanged, so each component of
``D`` is Gaussian with

```math
\mathbb{E}[\operatorname{Re} D] = \mathbb{E}[\operatorname{Im} D] = 0,
\qquad
\operatorname{Var}(\operatorname{Re} D) = \operatorname{Var}(\operatorname{Im} D)
= \sum_k w_k^2 \cdot \frac{1}{w_k} = \sum_k w_k ,
```

and the two components are independent.

### SNR

The fringe amplitude is ``A = |D|/\sum w`` and the noise on each component of
``D/\sum w`` is ``1/\sqrt{\sum w}``, so the signal-to-noise ratio is the
amplitude over its per-component noise,

```math
\mathrm{SNR} = \frac{|D|}{\sqrt{\sum w}} .
```

At high SNR the phase of ``D`` has standard deviation ``1/\mathrm{SNR}`` (the
noise component perpendicular to ``D``, divided by ``|D|``), and so does
``\log A``. The bandpass and adhoc solvers use the same quantity for a coherent
sum of visibilities, ``|\sum w V|^2 / \sum w``, as the inverse variance of its
phase and log-amplitude.

### Single-cell exceedance

Under the null, ``\mathrm{SNR}^2 = (\operatorname{Re} D)^2/\sum w + (\operatorname{Im} D)^2/\sum w``
is the sum of the squares of two independent standard normals, a ``\chi^2``
variable with two degrees of freedom, which is exponential with mean 2.
Equivalently, ``\mathrm{SNR}`` is Rayleigh distributed with unit scale. The
probability that one cell of pure noise reaches ``s`` is therefore

```math
p_1(s) = \Pr(\mathrm{SNR} > s) = e^{-s^2/2}.
```

### Probability of false alarm

A search reports a peak whether or not a fringe is present, so each detection
carries the probability that noise alone produced it. The search takes the
largest of ``N_c`` independent cells; the probability that none of them
exceeds ``s`` is ``(1 - p_1)^{N_c}``, so

```math
\mathrm{PFA}(s) = 1 - \left(1 - e^{-s^2/2}\right)^{N_c}
\;\approx\; N_c\, e^{-s^2/2} \quad (\mathrm{PFA} \ll 1),
```

computed by [`fringe_pfa`](@ref). The number of independent cells is the window
span divided by the resolution on each axis,

```math
N_c = \big(\Delta\tau_\mathrm{win} \cdot B\big) \times \big(\Delta\dot r_\mathrm{win} \cdot T\big),
```

each factor clamped below at one and above at the number of gridded samples on
that axis, since zero-padding refines the sampling without adding independent
trials. [`fringe_snr_cut`](@ref) inverts the relation,

```math
s = \sqrt{-2 \log\!\left(1 - (1 - \mathrm{PFA})^{1/N_c}\right)}
\;\approx\; \sqrt{2 \log(N_c / \mathrm{PFA})},
```

so the implied threshold varies slowly with both arguments: for
``N_c = 10^4`` cells, ``\mathrm{PFA} = 10^{-3}`` corresponds to
``\mathrm{SNR} \approx 5.7``.

``N_c`` is counted over a family of searches rather than one:
A fringe search uses ``n_\mathrm{baseline} \times n_\mathrm{pol}``, a
Bonferroni correction over the scan. A recorded PFA is therefore directly
comparable with [`Stationization`](@ref)'s `pfa_max`, is not a per-search
quantity, and does not depend on how many other scans a solve holds.

No threshold is applied during the search. Every block with usable data yields
a detection, and acceptance is decided in the station solve.

## Fringe closure

Each measured quantity is a difference between two (station, feed) values. For
baseline ``(a,b)`` and correlation product ``p`` with feeds ``(f_a, f_b)``,

```math
\tau^p_{ab} = \tau_{a,f_a} - \tau_{b,f_b},
\qquad
\dot r^p_{ab} = \dot r_{a,f_a} - \dot r_{b,f_b},
```

and the phase measured at the detection's reference frequency ``\nu`` and
epoch ``t`` is

```math
\varphi^p_{ab} = \Phi_{a,f_a} - \Phi_{b,f_b} + \psi^p_{ab},
\qquad
\Phi_{a,f} = \phi_{a,f} + 2\pi\tau_{a,f}(\nu - \nu_0) + 2\pi\dot r_{a,f}(t - t_0),
```

with ``\psi^p_{ab}`` the source's phase on that baseline and product and
``\nu_0``, ``t_0`` the model's references. The model's components are the
unknowns, and each enters every row it moves: a delay its delay rows with
coefficient one and its phase rows with ``2\pi(\nu - \nu_0)``, a rate its
rate rows and, with ``2\pi(t - t_0)``, its phase rows, and a constant phase
its phase rows alone. Every row of every observable goes into one weighted
least-squares system. Phase rows are present when the model has a constant
phase (see [Phase per frequency segment](@ref fringe-window-phase)).

### Row weights

A row's weight is ``1/\sigma^2``, with ``\sigma`` the Cramér–Rao bound of that
measurement. Let ``\rho`` denote the signal-to-noise ratio. With ``A`` and
``\varphi`` profiled out of ``\chi^2`` as above, the Fisher information for the
phase, and for the coefficient ``c`` of a linear phase term
``2\pi c (x - \bar x)`` in a coordinate of weighted RMS spread ``\sigma_x``, is

```math
I_{\varphi\varphi} = \rho^2,
\qquad
I_{cc} = (2\pi)^2 \sigma_x^2 \rho^2 ,
```

giving

```math
\sigma_\varphi = \frac{1}{\rho},
\qquad
\sigma_\tau = \frac{1}{2\pi\sigma_\nu\rho},
\qquad
\sigma_{\dot r} = \frac{1}{2\pi\sigma_t\rho},
```

with ``\sigma_\nu`` and ``\sigma_t`` the RMS spreads of the channel frequencies
and of the timestamps. For channels uniformly filling a band of width ``B`` this
gives ``\sigma_\nu = B/\sqrt{12}``. The actual spread is used instead, which
remains correct for sparse or unevenly spaced bands, where the contiguous
expression overstates the lever arm.

An optional systematic floor is added in quadrature,
``w = 1/(\sigma_\mathrm{CRB}^2 + \sigma_\mathrm{sys}^2)``. The rate floor is a
delay rate, ``\sigma_\mathrm{sys} = \bar\nu\,\sigma_{\dot\tau}`` with
``\bar\nu`` the scan's mean frequency, because a non-dispersive delay rate
``\dot\tau``, such as the troposphere's, moves the fringe rate by
``\bar\nu\dot\tau``; a floor stated in hertz would hold at one observing
frequency only. Both floors default to zero. A station-based systematic, such
as the troposphere over one station within a scan, closes and is absorbed by
that station's parameter, so it adds nothing to a row's error. A floor above
the CRB ``\sigma`` of a scan's rows gives them equal weight. Far out in its tail
the robust loss below minimizes ``\sum_i |r_i|/\sigma_i`` over the rows of an
inconsistent closure, which has a unique minimum, with the whole misfit on the
row of largest ``\sigma``, only while the ``\sigma_i`` differ. With equal
``\sigma_i`` it splits the misfit among the closure's rows and moves every
station on it.

A weighted least-squares solution is invariant under scaling every weight of a
system by a common constant, and ``\sigma_\nu``, ``\sigma_t`` are common to all
rows of one scan, so these factors do not affect the fit. They fix the meaning
of the normalized residual ``z = r\sqrt{w}``, on which the robust loss
thresholds.

### Rows relating different feeds

Every correlation product contributes a row. A row relating different feeds
connects a node of one feed to a node of another, merging the feeds into a
single connected component, so the inter-feed offset is determined by the data
and no separate alignment step is required. Which parameters a row enters
follows from the model's feed tying; no product is treated as a special case.

### Gauge freedom

The rows leave some directions of the unknowns free: a shift common to every
station of a component, a constant on every segment of one station's feed that
the source phases absorb, and any combination the model's own components make
redundant, such as two feed-2 delays that every detection sees only as their
sum. A free direction changes no row, so it changes no gauge-invariant
quantity: baseline differences, closure phases and the applied calibration are
unaffected. It does determine which per-station values are reported, and hence
whether values from different scans are comparable.

The closure finds the free directions from the structure of the rows alone, by
a rank-revealing sparse QR of the unweighted rows, and solves with the unknowns
the QR leaves out held at zero. It then fixes each free direction by an
explicit rule, applied in this order, each where it moves a direction that
neither the data nor an earlier rule fix:

1. Across the stations accepted detections connect, per component, feed and
   segment, the fit's `gauge`, an
   [`AbstractGauge`](@ref Gustavo.Calibration.AbstractGauge):
   [`PinAntenna`](@ref Gustavo.Calibration.PinAntenna) sets feed 1 of its first
   listed station present to zero, else of the best-observed station, the one
   whose accepted detections carry the most weight;
   [`ZeroSumPhase`](@ref Gustavo.Calibration.ZeroSumPhase) sets the sum over
   the stations to zero. A phase component needs `PinAntenna`: a phase's sum
   would be circular, and a circular sum over the stations in each segment
   cannot in general hold together with rule 3's circular mean over each
   station's segments, while a reference station's zeros satisfy both. Only
   stations an accepted detection measures take part, so a station seen only
   by detections below threshold, which is flagged, does not set the others,
   and a detection below threshold never joins two groups.
2. Within a station, per feed: a delay or rate split in frequency sums to zero
   over its frequency segments, then one split in time sums to zero over its
   time segments. Where two components trade against each other, the coarser
   one carries the shared part.
3. Within a station, per phase component and time segment: its first feed's
   phases have zero circular mean over the frequency segments, and each other
   feed's differences from the first have zero circular mean (see
   [Phase per frequency segment](@ref fringe-window-phase)).
4. A feed's offset from feed 1 that no detection relates is zero, at the
   gauge's reference stations first.

A free direction no rule fixes is an error naming the stations and components
it moves. Under `PinAntenna` the reference station reads zero in every scan.
Whenever a fringe group's feeds are not linked by an accepted delay or rate
detection, so that the offset between them is set by rule 4 rather than
measured, the fringe closure warns, naming the scans.

[`ByComponent`](@ref Gustavo.Calibration.ByComponent) chooses a gauge per
model component, by the component names of the model (those a solution lists,
such as `fringe.phase.rate`):

```julia
gauge = ByComponent((; rate = PinAntenna("A2")); default = PinAntenna("A1"))
sol = fit(FringeClosure(; gauge), fit(FringeSearch(), ps))
```

`FringeClosure` rejects a name its model does not have, listing the components
it does have, a gauge other than `PinAntenna`, `ZeroSumPhase` and
`ByComponent`, and a phase component whose gauge is not `PinAntenna`.

A new convention for the bandpass and adhoc solves subtypes `AbstractGauge`. Each freedom reaches it as a
[`GaugeFreedom`](@ref Gustavo.Calibration.GaugeFreedom): its nodes and, per
node, the station, feed, scan, component path and observable (`:delay`,
`:rate` or `:phase`), with the shift direction and the row weight on each node.
The gauge implements
[`gauge_constraint`](@ref Gustavo.Calibration.gauge_constraint)`(g, freedom)`,
returning a row over the freedom's nodes and its target value; the target need
not be zero. A convention that ties freedoms together, such as holding the
reference's value equal across scans, implements
[`gauge_constraints`](@ref Gustavo.Calibration.gauge_constraints)`(g, freedoms)`
instead, returning `C` and `d` for all freedoms of one system.

The joint bandpass solve holds a pin's nodes fixed. Under any other gauge it
fixes the shifts that neither its data nor its priors see with the fewest pins
its own holds leave, and meets the gauge's constraints by a shift along those
shifts after the solve (see [What the data leave free](@ref bandpass-gauge)).
The adhoc phase solve holds each AP's common phase with the priors and
applies the gauge's constraint to each integration afterwards.

### Detection threshold and robust weighting

`pfa_max` is the single detection threshold, and it governs connectivity: a
detection at or below it joins its two stations into one fringe group, and a
(station, scan) is calibrated only if such a detection reaches it. A detection
above the threshold still contributes a row, with its systematic floors
multiplied by `weak_sys_scale`, but cannot join stations into a group. A
marginal baseline is therefore measured at the fringe position determined by
the accepted detections, and does not establish one itself.

A false fringe is inconsistent with closure, so it appears as a large
normalized residual ``z``. The systems are solved by iteratively reweighted
least squares: after each solve a row's weight is multiplied by ``\rho'(u)`` at
``u = (z/\mathrm{loss\_scale})^2`` for the chosen loss (for example
[`SoftL1`](@ref), ``\rho(u) = 2(\sqrt{1+u} - 1)``), and the system is
re-solved. The default, [`LeastSquares`](@ref), does no reweighting, so a false
fringe that passes `pfa_max` keeps its full weight. Because the weights come from the
noise model rather than from the spread of the residuals, `loss_scale`
corresponds to the same effective threshold in units of ``\sigma`` whatever the
size of the system. [`antenna_closure_residuals`](@ref) reports the residuals
that remain.

Stations the solve does not constrain retain ``\theta = 0``, the identity gain.
They are reported as uncovered and are to be flagged on that basis. The
solution's `ncomp` is the number of directions the accepted delay detections
leave free: one per fringe group, plus one per offset between feeds that no
detection relates.

Where the solve is scan-local, every block is re-measured at the delay and rate
predicted by the solution, without a threshold. A station within the fringe
group then has its baselines measured at a known fringe position, and so to
arbitrarily low signal-to-noise. The significance of these steered measurements
is recorded and is not used as a threshold.

### [Phase per frequency segment](@id fringe-window-phase)

When a delay or phase component is split in frequency (`PerSpectralWindow`,
`FreqGroups`), the closure reads each detection's delays and phases per
spectral window, from the [per-window readout](@ref "Per-window readout"), and
places each in the segment its window's channels fall in; a search of one
window is placed whole. Channels spanning several segments of a component
are an error. A `Delay` or `Rate` so split gives each segment its own columns. A
`ConstantTerm` phase is fit only so split: one across the band is rejected,
since the source phase absorbs it.

The phase row of a detection in segment ``s``, at the detection's reference
frequency ``\nu_s`` and epoch, is

```math
\varphi^{p,s}_{ab} = \Phi_{a,f_a,s} - \Phi_{b,f_b,s} + \psi^{p}_{ab},
```

with ``\Phi`` the station phase every component gives there and ``\psi^p_{ab}``
a source phase per scan, baseline and feed pair that every segment shares, in
any polarization basis. A delay so enters each segment's phase row at
``2\pi\tau(\nu_s - \nu_0)``, so the phase change across segments measures it
unless the model gives the segments' phases the freedom to absorb it. What
each parameter learns from is therefore set by the time structure of the
segment phases:

- phases free every scan (`Ti = PerScan()`) absorb the change across segments,
  and a delay comes from the slope inside each segment alone;
- phases held over the track (`Ti = GlobalTime()`) leave the change to a
  band-wide delay per scan, the multiband delay;
- phases per scan under a prior along time (`OUPrior`, `RandomWalkPrior`) fall
  between the two.

A constant added to every segment of one station's feed trades against
``\psi``. The closure sets it (see [Gauge freedom](@ref)) so the first feed's
phases have zero circular mean over the segments, and each other feed ``f`` so
that

```math
\arg \sum_s e^{i(\phi_{a,f,s} - \phi_{a,1,s})} = 0,
```

a condition no whole turn of a segment's phase changes, so the inter-feed phase
does not jump between scans. The band-wide station phase stays with the source,
for [`Adhoc`](@ref Gustavo.Adhoc) or self-calibration. The row weight is
``1/\sigma_\varphi^2`` with the systematic floor `systematic_phase`.

Unless a column spanning scans, a prior along time or an
[`OutlierMixture`](@ref) ties them, the scans are solved one at a time. Before
the solve each phase row is moved by whole turns to lie within ``\pi`` of a
start: the delay and rate rows' solution for the delays and rates, and for
the phases one built from the heaviest detections by averaging unit phasors
around the array. After the solve, rows still more than ``\pi`` from it are
moved and the system solved again, until none moves; after 10 solves the last
solution is kept and the fit warns, naming the scans.

A (station, feed) segment that no accepted detection constrains is flagged in
that segment's spectral window alone: the flag table carries the window in
`flagged_window`, empty when the flag applies to every window.

With each spectral window of a scan searched on its own, a per-window delay
and phase beside a band-wide rate is

```julia
scan_window(ms) = map(l -> (; l..., window = XRadio.spectralwindow(ms)), ByScan()(ms))
dets = reduce(vcat, values(mapsets(g -> fit(FringeSearch(), g), groupby(ps, scan_window))))
model = GainModel(; phase = (;
    delay = GainComponent(Delay(); Ti = PerScan(), Frequency = PerSpectralWindow(), Feed = SharedFeeds()),
    rel_delay = GainComponent(Delay(); Ti = GlobalTime(), Frequency = PerSpectralWindow(), Feed = ExceptFeed(1)),
    rate = GainComponent(Rate(); Ti = PerScan(), Feed = SharedFeeds()),
    phase = GainComponent(ConstantTerm(); Ti = PerScan(), Frequency = PerSpectralWindow(), Feed = PerFeed()),
))
sol = fit(FringeClosure(; model, gauge = PinAntenna("A1", "A2")), dets)
```

This calibrates the instrumental phase between windows from the source itself,
in place of phase-calibration tones. Being fit to the same data every scan, the
window phases absorb a small part of the noise, and the delays come from the
slope inside each window. With the window delays and phases held over the
track beside a band-wide delay per scan,

```julia
model = GainModel(; phase = (;
    mbd = GainComponent(Delay(); Ti = PerScan(), Feed = SharedFeeds()),
    delay = GainComponent(Delay(); Ti = GlobalTime(), Frequency = PerSpectralWindow(), Feed = PerFeed()),
    rate = GainComponent(Rate(); Ti = PerScan(), Feed = SharedFeeds()),
    phase = GainComponent(ConstantTerm(); Ti = GlobalTime(), Frequency = PerSpectralWindow(), Feed = PerFeed()),
))
```

the band-wide delay comes from the phase change across the windows. A
band-wide delay constant over the track is then free against the window
delays; the closure sets each station's window delays to sum to zero over the
windows (rule 2 of [Gauge freedom](@ref)), so the band-wide delay carries it,
and its change from scan to scan is the measurement.

A search across the whole band gives the same rows from its [per-window
readout](@ref "Per-window readout") without searching each window on its own:

```julia
dets = fit(FringeSearch(), ps)
sol = fit(FringeClosure(; model, gauge = PinAntenna("A1", "A2")), dets)
```

Each cell gives one rate row from the joint detection and, per window ``s``, a
delay row and a phase row from the window's delay and phase, in the segment
the window's channels fall in, at its mean frequency ``f_s``, weighted by the
window's SNR and frequency spread. The joint `pfa` accepts or rejects every row
of the cell, so a baseline too weak in each window but detected across the band
enters with all its windows, and the band-wide delay learns from the phase
change across the windows of every baseline the band-wide search detects. The
turns of a window's phase start from the joint peak: it is placed within ``\pi``
of ``\hat\varphi + 2\pi\hat\tau(f_s - f_0)``, and the delay part of that
prediction replaces the delay rows' solution as its start.

## Adhoc

The adhoc solver ([`Adhoc`](@ref Gustavo.Adhoc)) solves a phase and a
log-amplitude per station and accumulation period (AP) that a per-scan delay,
rate and bandpass cannot follow: atmospheric turbulence, and amplitude changes
within a scan such as pointing, opacity or phased-array efficiency. It works on
residual visibilities, with the fringe solution already divided out. Each scan
is fit on its own, for one phase and one log-amplitude per (station, feed node,
AP), from the scan's visibilities averaged over frequency into weighted sums per
(station pair, feed pair, AP). By default the fit averages over the phases
([Averaging over the phases](#Averaging-over-the-phases)); with
`strategy = MAPSource()` each scan is one
[`solve_joint_gains!`](@ref Gustavo.Fring.solve_joint_gains!) for the most
probable phases, as the model and priors below describe.

### Model

Let ``n(f)`` be the node of feed ``f`` under the components' feed tying:
``n(f) = 1`` for every feed under `SharedFeeds` (the default, one track per
station), ``n(f) = f`` under `PerFeed`. For baseline ``(a,b)`` and feed pair
``p`` with feeds ``(f_a, f_b)``, the AP-averaged visibility is modeled as

```math
\bar V^p_{ab}(t) = e^{\eta_{a,n(f_a)}(t) + \eta_{b,n(f_b)}(t)
  + i\left(\phi_{a,n(f_a)}(t) - \phi_{b,n(f_b)}(t)\right)}\, S^p_{ab}
  + \varepsilon ,
```

with one source coherence ``S^p_{ab}``, constant over the scan, per baseline
and feed pair. With `MAPSource()`, ``S`` is profiled out of the likelihood (with a source power,
each product's data count by its expected signal-to-noise ratio; see
[The bandpass posterior](@ref bandpass-posterior)); by default it is integrated
out under a Gaussian prior ([Averaging over the phases](#Averaging-over-the-phases)).
Either way everything constant
that a product adds to the station difference lands in it rather than in the
station gains: source structure and closure phase, the source's polarization
(EVPA), leakage, constant offsets between feeds, and the source's flux. A
change of the source's flux within the scan is therefore put on the stations,
half its logarithm on each ``\eta``, as the bandpass puts a source spectrum on
the stations' passbands.

Each station's priors act on its own phase and log-amplitude along time, so
the stations are independent. With `MAPSource()` the defaults are `OUPrior`s with LogNormal
hyperpriors: [`default_adhoc_phase_prior`](@ref Gustavo.Fring.default_adhoc_phase_prior)
(timescale median 10 s, ``\sigma`` median 0.3 rad) and
[`default_adhoc_logamp_prior`](@ref Gustavo.Fring.default_adhoc_logamp_prior)
(timescale median 60 s, ``\sigma`` median 0.05), with hyperparameters resolved
per (station, feed node, scan) at their type-II MAP. The phase and log-amplitude
decouple in the Gauss–Newton step, as in the bandpass. A constant on a
station's log-amplitude over the scan trades against ``|S^p_{ab}|``, so the data
cannot measure it: after the fit each log-amplitude track is moved so that its
mean over the scan's APs is zero, each AP weighted by the information its data
carry on the station's log-amplitude, ``\sum_b w_{ab} |g_a S^p_{ab} g_b|^2``.
The flux scale stays the a priori calibration's where the data have signal, and
APs without signal, such as a station off source for part of a scan, do not set
it (the bandpass's tracks are held the same way over the band). Where
an AP's baselines hold no odd loop (two stations, say)
the data measure only sums of log-amplitudes and the priors alone split them;
the solve warns. Any prior the joint solve accepts works: an `IIDPrior` (each AP on
its own), or a state-space prior along `Ti` with a proper start (`OUPrior`,
`CARMAPrior`, or `RandomWalkPrior` with an `init`). A prior is required.

Where a station, or one of its feeds, loses the source for part of a scan, its
log-amplitude falls and correcting for it scales that stretch's noise up, with
its weight scaled down by the same factor squared. [`signal_information`](@ref Gustavo.signal_information) gives
each feed's information per AP in the corrected data, relative to its peak in
the scan, and [`flag_low_signal!`](@ref Gustavo.flag_low_signal!) flags the products relating that feed where it
falls below a fraction of that peak:

```julia
calibrate!(fit(Adhoc(), g), g)
info = signal_information(g)              # (Scan, AntennaName, Feed, Ti), peak 1
flag_low_signal!(g, info; below = 0.01)   # signal under a tenth of its best
```

### Averaging over the phases

On a weak scan the most probable phase track is one of very many local maxima,
and it partly follows the noise. [`MarginalizePhases`](@ref) averages over the
phase tracks instead; this is what [`Adhoc`](@ref Gustavo.Adhoc) does by
default. The phase is a random walk that starts uniform on the circle, with
``\sigma`` of median 0.17 rad per √s
([`default_adhoc_phase_prior`](@ref Gustavo.Fring.default_adhoc_phase_prior)),
the log-amplitude takes any prior of the joint solve, and one source power
``P`` is fit per scan and pair of receptor types
(`ConstantSource(ScanPower())`). ``P`` is fit to the data's scatter, so the
weights must be inverse variances:

```julia
foreach(ms -> scale_weights!(ms, weight_scales(ms)), values(g))
fit(Adhoc(; gauge), g)
fit(Adhoc(; gauge, model = default_adhoc_model(; logamp = nothing)), g)     # phases alone
```

The strategies differ in what they average over:

| Strategy | Source terms | Phases | Log-amplitudes |
|:---|:---|:---|:---|
| [`MAPSource`](@ref) | most probable | most probable | most probable |
| [`MarginalizeSource`](@ref) | averaged over | most probable | most probable |
| [`MarginalizePhases`](@ref) | averaged over | averaged over | most probable |

#### The model

Number the products with data by ``J``, each a station pair ``(a, b)`` and a
feed pair, and let ``r_J(t) = \sum w V`` and ``w_J(t) = \sum w`` be its sums in
AP ``t``, with ``w`` the inverse variance of each visibility component. With the
log-amplitudes at zero, the log-likelihood of a scan is

```math
\log p(r \mid \phi, S) = \sum_{J,t} \left[ \mathrm{Re}\!\left( \bar r_J(t)\,
  e^{i(\phi_a(t) - \phi_b(t))}\, S_J \right) - \tfrac12\, w_J(t)\, |S_J|^2 \right]
  + \text{const},
```

where ``\phi_a`` is the phase track of ``a``'s feed in ``J`` (one per station
under `SharedFeeds`). The priors are

```math
\phi_a(t_1) \sim \mathrm{Uniform}(0, 2\pi), \qquad
\phi_a(t_{k+1}) \mid \phi_a(t_k) \sim \mathcal{WN}\!\left(\phi_a(t_k),\, \sigma_a^2\, \Delta t_k\right), \qquad
S_J \sim \mathcal{CN}\!\left(0, P_{g(J)}\right),
```

where ``\mathcal{WN}`` is a normal wrapped onto the circle, the real and
imaginary parts of ``S_J`` each have variance ``P``, and ``g(J)`` is ``J``'s
unordered pair of receptor types (for circular feeds: RR, LL, and RL together
with LR). The random-walk rates ``\sigma_a`` (rad/√s, LogNormal hyperprior by
default) and the powers ``P_g`` are fit with the rest.

#### The variational approximation

The posterior over the tracks and the source terms has no closed form, and on a
weak scan it has very many modes. It is approximated by a product of one factor
per track and one per source term,

```math
q(\phi, S) = \prod_a q_a(\phi_a) \prod_J q_J(S_J),
```

which, with the hyperparameters, maximizes the evidence lower bound

```math
\mathcal L(q, \sigma, P) = \mathrm E_q\!\left[ \log p(r \mid \phi, S)
  + \log p(\phi \mid \sigma) + \log p(S \mid P) - \log q(\phi, S) \right] + \log p(\sigma)
  \le \log p(r \mid \sigma, P) + \log p(\sigma) .
```

``\mathcal L`` is raised one piece at a time. With the other factors held, the
best factor for ``x`` is
``\log q_x = \mathrm E_{q_{-x}}[\log p(r, \phi, S \mid \sigma, P)] + \text{const}``,
which gives the following updates.

**Source terms.** ``q_J`` is complex Gaussian with mean

```math
\mathrm E[S_J] = \frac{N_J}{W_J + 1/P_{g(J)}}, \qquad
N_J = \sum_t r_J(t)\, \overline{\mathrm E[e^{i\phi_a(t)}]}\, \mathrm E[e^{i\phi_b(t)}], \qquad
W_J = \sum_t w_J(t) .
```

``N_J`` is the product's coherent sum after the expected phase correction. Where
the phases are uncertain, the factors ``\mathrm E[e^{i\phi}]`` are short and ``N_J``
shrinks.

**Phase tracks.** ``q_a`` is the posterior of one track whose data at each AP
are a single complex number:

```math
\log q_a(\phi_a) = \sum_t \mathrm{Re}\!\left( \bar y_a(t)\, e^{i\phi_a(t)} \right)
  + \log p(\phi_a \mid \sigma_a) + \text{const}, \qquad
y_a(t) = \sum_{J \ni a} r_J(t)\, \overline{\mathrm E[S_J]}\, \mathrm E[e^{i\phi_b(t)}],
```

with ``r_J`` and ``\mathrm E[S_J]`` conjugated where ``a`` is the second station
of ``J``, and ``b`` the other station. Each data term is a von Mises density in
``\phi_a(t)`` with concentration ``|y_a(t)|``. A forward and a backward pass along
time carry messages ``\propto \exp(\mathrm{Re}(\bar\eta\, e^{i\phi}))``. A data
step adds ``y_a(t)`` to ``\eta`` exactly. A random-walk step multiplies the mean
resultant length ``A(|\eta|) = I_1(|\eta|)/I_0(|\eta|)`` by
``e^{-\sigma_a^2 \Delta t/2}``, and the result is taken as a von Mises density
again with that length, the passes' one approximation. Combining the passes at
``t`` gives ``\eta_t`` and ``\mathrm E[e^{i\phi_a(t)}] = A(|\eta_t|)\, \eta_t/|\eta_t|``.

**Hyperparameters.** With the factors at their best, ``\mathcal L`` depends on
the power of group ``g`` through

```math
\sum_{J \in g} \left[ \frac{|N_J|^2}{2(W_J + 1/P_g)} - \log(1 + W_J P_g) \right],
```

the log evidence of those source terms given the phase factors, and on a track's
rate through ``\log Z_a(\sigma_a) + \log p(\sigma_a)``, where

```math
Z_a(\sigma_a) = \int \exp\!\Big( \sum_t \mathrm{Re}\big( \bar y_a(t)\, e^{i\phi_a(t)} \big) \Big)\,
  p(\phi_a \mid \sigma_a)\, d\phi_a
```

is the normalizer that the forward pass computes. Each ``P_g`` is set to the
maximum of its sum, and each ``\sigma_a`` takes one step toward the maximum of
its term per update, a step that never lowers it.

**The sweep.** The fit starts from zero phases (``\mathrm E[e^{i\phi}] = 1``). Each
sweep visits the tracks in turn: it forms ``y_a``, steps ``\sigma_a`` (from the
fourth sweep on), runs the two passes, and updates the source terms and powers.
The fit stops when no baseline's
``\mathrm E[e^{i\phi_a}]\, \overline{\mathrm E[e^{i\phi_b}]}`` moves by more than
`tolerance` in a sweep. Each update raises ``\mathcal L``, up to the von Mises
approximation.

#### Log-amplitudes and the solution

The log-amplitudes are set to their most probable values given those averages:
the joint solve fits them to the sums
``c^p_{ab}\, r^p_{ab}\,\overline{\mathrm{E}[e^{i\phi_a}]}\,\mathrm{E}[e^{i\phi_b}]`` with
weights ``c^p_{ab} w``, ``c = WP/(1+WP)`` and ``W = \sum w``, with ``S`` profiled out.
That fit starts from constant amplitudes with the priors' hyperparameters at the
medians of their hyperpriors, and alternates with the phases' until both are
steady; in the phase updates the fitted amplitudes multiply ``r_J``, scaled to a
weighted RMS of 1 over each product. On weak data the amplitudes stay near constant, so a station that loses
the source for part of a scan may go unnoticed there.

The reported phase is the direction of ``\mathrm{E}[e^{i\phi_a}]``, and its length,
from 0 where the data leave the phase unknown to 1 where it is certain, is in
`sol.info.resultant`. The phase is applied whatever that length is. The length can
be too close to 1, since each track's factor takes the other tracks as
independent: a station without signal can follow the noise and still report a
high value. A fitted ``P`` near zero means that the solve found no
signal in those products (`sol.info.power`). A track's ``\sigma`` is a smoothing
parameter: the data see only differences between stations.

The approximate posterior can have several local solutions on a weak scan. The
tracks are updated one station at a time, so the order of the stations can
decide which one the fit reaches, and a poor one can lower the coherence below
that of the uncorrected data. On weak scans, compare each baseline's
scan-averaged amplitude before and after the correction. The fit raises the
amplitudes of the data it used by following some of their noise, so products
left out of the fit give the cleaner comparison.

### The gauge

The data see only phase differences within an AP, so the priors hold each AP's
common phase, and the gauge sets it after the fit. `PinAntenna` holds the
reference at 0, falling to the next ranked reference where the first is
absent; `ZeroSumPhase` centers each AP on zero mean over the stations with
data. A constant on a station's phase over the scan trades against its
``S^p_{ab}``,

```math
\phi_{a,n} \to \phi_{a,n} + c_{a,n},
\qquad
S^p_{ab} \to S^p_{ab}\, e^{-i\left(c_{a,n(f_a)} - c_{b,n(f_b)}\right)},
```

so the priors set that constant too. The gauge changes no baseline difference,
so it does not change the applied correction.

### Branches

Phases are not taken from the data before the fit. The joint solve starts
from complex per-gain estimates, puts each phase chain on its most probable
``2\pi`` branches under its prior with a Gaussian-sum Kalman filter, and then
runs Levenberg–Marquardt on the complex likelihood. There is no SNR floor: every
product enters weighted by its noise, so a weak product (a cross-hand product
on a weakly polarized source in a circular basis, say) contributes little
rather than being excluded.

### Feed order and feed basis

No product is treated differently because of its feed indices, so the solution
does not depend on how a station orders its feeds. Relabeling station ``a``'s
feeds by a permutation ``\pi`` moves its data from product ``(f_a, f_b)`` to
``(\pi(f_a), f_b)``, and under `PerFeed` the solved tracks move with them,
``\phi'_{a,\pi(f)} = \phi_{a,f}``.

Under `SharedFeeds` the solution also does not depend on the station's feed
basis. Write a baseline's products as a matrix ``Z_{ab}`` over
``(f_a, f_b)``, with station gains ``G_a``:

```math
Z_{ab}(t) = G_a(t)\, S_{ab}\, G_b(t)^\dagger .
```

A change of feed basis at station ``a`` by a unitary ``U`` replaces ``Z_{ab}``
with ``U Z_{ab}``. A feed-common gain ``G_a = e^{\eta_a + i\phi_a} I`` commutes with
``U``, so the same ``\eta_a`` and ``\phi_a`` fit the new data, with ``U S_{ab}`` in place of
``S_{ab}``, and the free source coherences absorb the change. The residual
``\lVert \bar Z_{ab} - G_a S_{ab} G_b^\dagger \rVert_F^2`` is unchanged by
``U`` when every product has the same weight. A per-feed gain
``G_a = \operatorname{diag}(e^{\eta_{a,1} + i\phi_{a,1}}, e^{\eta_{a,2} + i\phi_{a,2}}, \dots)`` is
diagonal only in the stored basis, so a `PerFeed` solve depends on that basis
by construction.

## Drift, outliers and the closure's EM

A fringe component may carry a prior along time, a `RandomWalkPrior`,
`OUPrior` or `CARMAPrior` keyed `Ti`, which ties its values across the scans
it spans. The closure adds the prior's whitened transitions to the station
system as rows, the prior's further states as unknowns, so the solve is still
weighted least squares and its posterior Gaussian. A drifting inter-feed delay
is a flat level beside a mean-zero drift, and every scan is then closed
together:

```julia
rel_delay = GainComponent(Delay(); Ti = GlobalTime(), Feed = ExceptFeed(1))
rel_drift = GainComponent(Delay(); Ti = PerScan(), Feed = ExceptFeed(1),
                          prior = OUPrior(; scale = LogNormal(log(3600.0), 1.0), σ = LogNormal(log(3.0e-11), 1.0)))
model = merge(default_fringe_model(); phase = (; rel_delay, rel_drift))
sol = fit(FringeClosure(; model, closure = Stationization(; loss = OutlierMixture())), dets)
```

The gauge then fixes only what the detections and the prior leave free: one
level per track where no detection relates the feeds, rather than one offset
per scan. A scan whose detections leave a station's feed weak takes the
prior's interpolation of its neighbors, and so counts as calibrated.

Hyperparameters given as densities are estimated per station and feed node by
MAP-EM: the E-step is the Gaussian posterior of the station values, the M-step
maximizes each chain's expected log prior plus its hyperprior. The estimates
are in `sol.info.priors`, one array over `(AntennaName, FeedNode)` per component.

[`OutlierMixture`](@ref Gustavo.Fring.OutlierMixture) replaces the robust
loss with a model of the detections: each is explained by the station values,
with its noise variance plus a floor `s_c²`, or it is not, at probability `π_c`,
with a value spread evenly over its search window, or the whole turn for a
phase. The class `c` is the row's observable and whether the detection relates
the same feed index on its two stations or different ones, so a population of cross-hand detections that a leaked fringe moves, or
that source polarization structure biases, is separated from the parallel hands
without naming either. The same EM estimates `s_c` and `π_c`
(`sol.info.mixture`). No detection is removed: one more likely unexplained than
not weighs nothing, joins no fringe group, and is reported per station and
feed with its median offset from the solution. It still counts as a
measurement of its stations, which it leaves unflagged, but a station value
that only such detections measure is set to zero.

## Diagnostics

A fringe search's and a fringe solution's diagnostics are labeled arrays keyed
by scan name, station and feed: [`fringe_snr_table`](@ref) (per-scan peak SNR
and false-alarm probability) and [`fringe_detections`](@ref) (every measured
baseline and product) of the search's detections, and
[`fringe_antenna_solutions`](@ref) (per-scan station delay, rate and phase) and
[`fringe_antenna_flags`](@ref) (station feeds, and windows, a scan left unconstrained) of the
closure's solution. Per-scan solutions from [`mapsets`](@ref Gustavo.mapsets)
combine with [`cat_scans`](@ref):

```julia
dets = reduce(vcat, values(mapsets(g -> fit(FringeSearch(), g), groupby(ps, ByScan()))))
det = fringe_detections(dets)
findall((det.pfa .<= Stationization().pfa_max) .& (det.pfa .> 1e-6))     # accepted, but marginal
```

With a Makie backend loaded, the labeled results plot with DimensionalData's
recipes, and [`plot_gain_phases`](@ref) draws the gain phase of a
[`gains`](@ref) array one panel per station and feed:

```julia
snr = cat_scans(fringe_snr_table.(values(sols)))
plot(snr.max_snr)                                        # peak SNR per scan
plot_gain_phases(gains(sol; Ti = 1))                     # phase against frequency
plot_gain_phases(gains(bp[:phase]; Ti = 1))              # a bandpass solution's phase
plot_gain_phases(gains(sol; Frequency = Near(sol.geom.f0)))  # phase against time
```

The data themselves show what a solution removed. XRadio's `average`
reduces a scan to its inverse-variance weighted means, and
[`baseline_spectra`](@ref) lays a set out by time, station pair, feed pair and
frequency across its spectral windows. Spectra of the raw and the
corrected scan show the delay slope a good fit flattens, and plot directly
with DimensionalData's Makie recipes. [`baseline_delays`](@ref) and
[`delay_closure`](@ref) test the station-based structure: delays close around
triangles before correction and vanish after it. [`freq_group_coherence`](@ref)
localises residual structure to a frequency group. For a bandpass solution,
see [Bandpass diagnostics](@ref bandpass-diagnostics).

```julia
using XRadio: average, ByScan
before = baseline_spectra(average(g, ByScan()))
after = baseline_spectra(average(calibrate(fr, g; flag_bad = false, apply_flags = false), ByScan()))
series(angle.(after.visibility[Ti = 1, FeedPair = At((1, 1))]))   # one line per baseline
delay_closure(before)
```

[`fringe_search_map`](@ref) reruns the fringe search on one baseline
and feed pair of a scan and returns the windowed delay–rate surface itself as
a [`FringeSearchMap`](@ref), rather than only its maximum. This is required to
determine why a detection occurred at a given delay and rate, and whether a
competing peak of comparable height was present. Its `snr` is a `DimArray`
over `(FringeDelay, FringeRate)`; with a Makie backend loaded,
[`plot_fringe_search`](@ref) plots it with cross-sections through the peak.
The accepted detections a stricter threshold would reject are the ones to
inspect:

```julia
det = fringe_detections(fr)
findall(det.detected .& (det.pfa .> 1e-6))
m = fringe_search_map(fr, g; baseline = ("AA", "LM"), feeds = (1, 1))
plot_fringe_search(m)
```

`fringe_search_map(FringeSearch(...), g; baseline, feeds)` draws the surface
without a prior search: it gathers and searches that one cell only, and its
`pfa` is over that one search's cells rather than the scan's family. Either
form also takes a single `MeasurementSet` of one scan in place of the scan
group; with detections, it must hold every spectral window their search did.

[`coherence_report`](@ref) measures how much amplitude coherent averaging
loses, η = |Σ w·V| / Σ(w·|V|), against time-averaging interval and
frequency-averaging width, per antenna pair and feed pair and pooled over
antenna pairs. A good solution keeps η near 1 out to the whole scan and the
whole spectral window; the uncorrected data decorrelate. η is debiased for
thermal noise by default, so a weak baseline that is calibrated well also reads
near 1; `debias = false` gives the raw ratio. With a Makie backend
loaded, [`plot_coherence`](@ref) draws one scan and feed pair:

```julia
before = coherence_report(g)
after = coherence_report(calibrate(sol, g; flag_bad = false, apply_flags = false))
one = after[Scan = 1, FeedPair = At((1, 1))]
plot_coherence(one; nlabel = 3)                      # the three worst pairs colored
full = one.time[:, end]                              # η averaged over the whole scan
full[AntennaPair = sortperm(collect(full))]          # antenna pairs, worst first
```

Per-scan results combine with [`cat_scans`](@ref) when every scan was given
the same `timescales` and `bandwidths`.
