"""
    Antab

The contents of an ANTAB file, as [`read_antab`](@ref) parses it: each
station's `GAIN` records and `TSYS` block, with times still a day of the year
and seconds of that day, since the file states no year. A Measurement Set takes
its system temperatures and gain curves from it through
`XRadio.system_temperatures(ms, antab)`, `XRadio.gaincurves(ms, antab)` and
[`apriori_calibrate!`](@ref)`(ms, antab)`.
"""
struct Antab{G <: AbstractDict, T <: AbstractDict}
    path::String
    gains::G
    tsys::T
end

function Base.show(io::IO, antab::Antab)
    stations = sort!(collect(union(keys(antab.gains), keys(antab.tsys))))
    return print(io, "Antab(", repr(antab.path), "; stations ", join(stations, ", "), ")")
end

struct _AntabGain{D <: AbstractVector, P <: AbstractVector, F}
    kind::String
    dpfu::D
    poly::P
    freq::F
end

# `columns[c]` lists the receptors and IFs column `c`'s value applies to, so
# `'R1:32'` is `[('R', 1:32)]`, `'L1|R1'` is `[('L', 1:1), ('R', 1:1)]` and
# `'X'` is empty.
struct _AntabTsys{C <: AbstractVector, D <: AbstractVector, S <: AbstractVector, V <: AbstractMatrix}
    columns::C
    doy::D
    seconds::S
    values::V
end

"""
    read_antab(path) -> Antab

Parse the ANTAB file at `path`, the a priori calibration format of AIPS's
`ANTAB` task, into an [`Antab`](@ref).

`GAIN` records of type `ELEV` (a polynomial in elevation) and `ALTAZ` (in
zenith angle) are read, with their `DPFU`, `POLY` and optional `FREQ` range.
A `TSYS` block's `INDEX` names the AIPS IF each column applies to: `'R1:32'` is
one value for right circular polarization in IFs 1 to 32, `'L1|R1'` one value
for both receptors of IF 1, and `'X'` an unused column. Times are `HH:MM:SS.s`
or `HH:MM.m`. Text after `!` is a comment.

Any other `GAIN` type, a `TSYS` block using `INDEX2`, a second `TSYS` block for
one station, a station with a `TSYS` block and no `GAIN` record, and a row
whose value count does not match its `INDEX` are errors.
"""
function read_antab(path::AbstractString)
    lines = String.(rstrip.(_strip_antab_comment.(readlines(path))))
    gains = Dict{String, Vector{_AntabGain}}()
    tsys = Dict{String, _AntabTsys}()
    i = firstindex(lines)
    while i <= lastindex(lines)
        line = strip(lines[i])
        keyword = isempty(line) ? "" : uppercase(first(split(line)))
        if keyword == "GAIN"
            station, gain = _parse_antab_gain(path, i, line)
            push!(get!(gains, station, _AntabGain[]), gain)
            i += 1
        elseif keyword == "TSYS"
            station, block, next = _parse_antab_tsys(path, lines, i)
            haskey(tsys, station) && _antab_error(path, i, "a second TSYS block for $station")
            tsys[station] = block
            i = next
        else
            i += 1
        end
    end
    for station in keys(tsys)
        haskey(gains, station) || throw(
            ArgumentError("$path has a TSYS block for $station and no GAIN record to scale it by")
        )
    end
    return Antab(String(path), gains, tsys)
end

_antab_error(path, lineno, msg) = throw(ArgumentError("$path, line $lineno: $msg"))

_strip_antab_comment(line) = first(split(line, '!'; limit = 2))

const _ANTAB_GAIN_KINDS = Dict("ELEV" => "POWER(EL)", "ALTAZ" => "POWER(ZA)")

function _parse_antab_gain(path, lineno, line)
    tokens = split(replace(line, '/' => ' '))
    length(tokens) >= 3 || _antab_error(path, lineno, "a GAIN record names a station and a curve type")
    station, kind = String(tokens[2]), uppercase(tokens[3])
    haskey(_ANTAB_GAIN_KINDS, kind) || _antab_error(
        path, lineno,
        "GAIN $station is of type $kind; only ELEV and ALTAZ, polynomials in elevation " *
            "and in zenith angle, are read"
    )
    rest = join(tokens[4:end], ' ')
    value(key) = match(Regex("$key\\s*=\\s*([-+0-9.eEdD,\\s]+?)(?=\\s+[A-Za-z]+\\s*=|\\s*\$)", "i"), rest)
    dpfu, poly, freq = value("DPFU"), value("POLY"), value("FREQ")
    isnothing(dpfu) && _antab_error(path, lineno, "GAIN $station has no DPFU")
    isnothing(poly) && _antab_error(path, lineno, "GAIN $station has no POLY")
    dpfus, coefficients = _antab_numbers(dpfu[1]), _antab_numbers(poly[1])
    length(dpfus) in (1, 2) || _antab_error(
        path, lineno,
        "GAIN $station gives $(length(dpfus)) DPFU values; ANTAB states one, or one per receptor"
    )
    isempty(coefficients) && _antab_error(path, lineno, "GAIN $station has an empty POLY")
    range = nothing
    if !isnothing(freq)
        mhz = _antab_numbers(freq[1])
        length(mhz) == 2 || _antab_error(path, lineno, "GAIN $station's FREQ is a lower and an upper frequency")
        range = (1.0e6 * mhz[1], 1.0e6 * mhz[2])
    end
    return station, _AntabGain(_ANTAB_GAIN_KINDS[kind], dpfus, coefficients, range)
end

_antab_numbers(s) = [parse(Float64, replace(x, r"[dD]" => "e")) for x in split(s, [',', ' ', '\t']; keepempty = false)]

# A TSYS block is a header, which may run over several lines and ends at the
# first `/`, then rows of `DOY TIME value...` up to the next `/`.
function _parse_antab_tsys(path, lines, start)
    station = String(split(strip(lines[start]))[2])
    header = IOBuffer()
    i = start
    rest = join(split(strip(lines[i]))[3:end], ' ')
    while true
        slash = findfirst('/', rest)
        if !isnothing(slash)
            print(header, ' ', rest[1:prevind(rest, slash)])
            break
        end
        print(header, ' ', rest)
        i += 1
        i <= lastindex(lines) || _antab_error(path, start, "TSYS $station has no `/` closing its header")
        rest = strip(lines[i])
    end
    text = String(take!(header))
    occursin(r"INDEX2\s*="i, text) && _antab_error(path, start, "TSYS $station uses INDEX2, which is not read")
    index = match(r"INDEX\s*=\s*((?:'[^']*'\s*,?\s*)+)"i, text)
    isnothing(index) && _antab_error(path, start, "TSYS $station has no INDEX")
    columns = [_parse_antab_index(path, start, m[1]) for m in eachmatch(r"'([^']*)'", index[1])]

    doy, seconds, rows = Int[], Float64[], Vector{Float64}[]
    i += 1
    while i <= lastindex(lines)
        line = strip(lines[i])
        if startswith(line, '/')
            values = Matrix{Float64}(undef, length(rows), length(columns))
            for (r, row) in pairs(rows)
                values[r, :] = row
            end
            return station, _AntabTsys(columns, doy, seconds, values), i + 1
        end
        if !isempty(line)
            tokens = split(line)
            length(tokens) == 2 + length(columns) || _antab_error(
                path, i,
                "TSYS $station's INDEX names $(length(columns)) columns, and this row has $(length(tokens) - 2) values"
            )
            push!(doy, parse(Int, tokens[1]))
            push!(seconds, _antab_seconds(path, i, tokens[2]))
            push!(rows, parse.(Float64, tokens[3:end]))
        end
        i += 1
    end
    return _antab_error(path, start, "TSYS $station has no `/` closing its rows")
end

# `R1`, `L1:32`, `L10:16:2`, receptors sharing one value (`L1|R1`), or `X`
# for a column that applies to nothing.
function _parse_antab_index(path, lineno, entry)
    column = Tuple{Char, StepRange{Int, Int}}[]
    uppercase(strip(entry)) == "X" && return column
    for part in split(entry, '|')
        m = match(r"^\s*([RLXY])(\d+)(?::(\d+)(?::(\d+))?)?\s*$"i, part)
        isnothing(m) && _antab_error(path, lineno, "unrecognized INDEX entry '$entry'")
        lo = parse(Int, m[2])
        hi = isnothing(m[3]) ? lo : parse(Int, m[3])
        step = isnothing(m[4]) ? 1 : parse(Int, m[4])
        push!(column, (uppercase(only(m[1])), lo:step:hi))
    end
    return column
end

# `HH:MM:SS.s`, or `HH:MM.m` with decimal minutes.
function _antab_seconds(path, lineno, s)
    parts = split(s, ':')
    if length(parts) == 3
        return 3600 * parse(Int, parts[1]) + 60 * parse(Int, parts[2]) + parse(Float64, parts[3])
    elseif length(parts) == 2
        return 3600 * parse(Int, parts[1]) + 60 * parse(Float64, parts[2])
    end
    return _antab_error(path, lineno, "unrecognized time '$s'")
end

"""
    XRadio.system_temperatures(ms, antab::Antab; ifs = nothing) -> DimArray

The system temperatures `antab` gives for the antennas of `ms`, in the shape
`XRadio.system_temperatures(ms)` returns: over `AntennaName`, `ReceptorLabel`
and `TimeSystemCal`, plus `Frequency` where the window takes one IF per
channel. The time axis holds every row of the file for those antennas, sorted,
and a temperature the file does not give is `NaN`.

Stations are matched to antennas by name, and polarizations to receptors by the
antenna's `polarization_type`. An ANTAB IF is a FITS-IDI band, which
`XRadio.fitsidi2msv4` records as the window's `fitsidi_band`. For a Measurement
Set without that attribute, `ifs` maps each spectral window name to its IF, such
as `Dict("spw_0" => 1, "spw_1" => 2)`, or to the IF of each of its channels,
such as `Dict("spw_0" => 1:32)` for a UVFITS file whose 32 one-channel IFs were
read as the channels of one window. ANTAB rows give a day of the year and no
year, which is taken as the one that puts each row nearest the first sample of
`ms`. Times are UTC, on the file's own clock.

A window whose IFs the file does not cover, and a Measurement Set none of whose
antennas the file names, are errors.
"""
function XRadio.system_temperatures(ms::XRadio.MeasurementSet, antab::Antab; ifs = nothing)
    roster = _antab_roster(ms, antab)
    channel_ifs = _antab_ifs(ms, ifs)
    _check_antab_ifs(antab, XRadio.spectralwindow(ms), channel_ifs)
    t0 = _antab_first_sample(ms)
    stations = [(i, station) for (i, station) in pairs(roster.antenna_name) if haskey(antab.tsys, station)]
    clock = Dict(
        station => _antab_unix.(antab.tsys[station].doy, antab.tsys[station].seconds, t0)
            for (_, station) in stations
    )
    grid = sort!(unique(Iterators.flatten(clock[s] for (_, s) in stations)))
    at = Dict(t => n for (n, t) in pairs(grid))

    receptors = roster.receptor_label
    nif = channel_ifs isa Integer ? 1 : length(channel_ifs)
    tsys = fill(NaN, nif, length(receptors), length(grid), length(roster.antenna_name))
    for (i, station) in stations
        block = antab.tsys[station]
        for (c, column) in pairs(block.columns), (letter, range) in column
            j = _antab_receptor(roster, i, letter, station)
            for (n, k) in enumerate(channel_ifs)
                k in range || continue
                for r in eachindex(clock[station])
                    tsys[n, j, at[clock[station][r]], i] = block.values[r, c]
                end
            end
        end
    end

    (; antenna_name, receptor_label, polarization_type) = roster
    channel_ifs isa Integer && return XRadio.system_temperatures(
        XRadio.subdataset(
            :system_calibration; antenna_name, receptor_label, polarization_type,
            time_system_cal = grid, tsys = dropdims(tsys; dims = 1),
        )
    )
    F = dims(ms, XRadio.Frequency)
    return XRadio.system_temperatures(
        XRadio.subdataset(
            :system_calibration; antenna_name, receptor_label, polarization_type,
            time_system_cal = grid, frequency = collect(F), tsys,
            array_metadata = (; frequency = metadata(lookup(F))),
        )
    )
end

"""
    XRadio.gaincurves(ms, antab::Antab) -> DimStack

The gain curves `antab` gives for the antennas of `ms`, in the shape
`XRadio.gaincurves(ms)` returns: `curve` and `sensitivity` layers over
`AntennaName` and `ReceptorLabel`, `NaN` for an antenna the file gives no curve
for.

A `GAIN` record holds where its `FREQ` range, if it states one, contains the
window's reference frequency; more than one holding for a station is an error.
`ELEV` curves are polynomials in elevation and `ALTAZ` curves in zenith angle,
both in degrees, with `DPFU` as the sensitivity in kelvin per jansky (right,
then left, polarization when it gives two). A Measurement Set none of whose
antennas the file names is an error.
"""
function XRadio.gaincurves(ms::XRadio.MeasurementSet, antab::Antab)
    roster = _antab_roster(ms, antab)
    reference_frequency = metadata(lookup(dims(ms, XRadio.Frequency)))[:reference_frequency].value
    curves = map(roster.antenna_name) do station
        held = filter(get(antab.gains, station, _AntabGain[])) do g
            isnothing(g.freq) || g.freq[1] <= reference_frequency <= g.freq[2]
        end
        length(held) > 1 && throw(
            ArgumentError(
                "$(antab.path) has $(length(held)) GAIN records for $station that hold at " *
                    "$(reference_frequency / 1.0e6) MHz"
            )
        )
        isempty(held) ? nothing : only(held)
    end

    receptors, names = roster.receptor_label, roster.antenna_name
    nterm = maximum((length(c.poly) for c in curves if !isnothing(c)); init = 1)
    coefficients = zeros(length(receptors), nterm, length(names))
    sensitivity = fill(NaN, length(receptors), length(names))
    types = fill("POWER(EL)", length(names))
    for (i, curve) in pairs(curves)
        isnothing(curve) && continue
        types[i] = curve.kind
        for j in eachindex(receptors)
            coefficients[j, eachindex(curve.poly), i] = curve.poly
            sensitivity[j, i] = curve.dpfu[_dpfu_slot(curve, roster.polarization_type[j, i])]
        end
    end
    return XRadio.gaincurves(
        XRadio.subdataset(
            :gain_curve; antenna_name = names, receptor_label = receptors,
            polarization_type = roster.polarization_type,
            poly_term = collect(Int64, 0:(nterm - 1)),
            gain_curve_type = types,
            gain_curve = coefficients,
            gain_curve_sensitivity = sensitivity,
        )
    )
end

# The antennas of `ms` with their receptors, and `polarization_type` laid out
# (receptor, antenna).
function _antab_roster(ms, antab)
    window = XRadio.spectralwindow(ms)
    haskey(branches(ms), :antenna) || throw(
        ArgumentError("spectral window `$window` has no antenna dataset to match ANTAB stations against")
    )
    ax = branches(ms)[:antenna]
    A, R = XRadio.AntennaName, XRadio.ReceptorLabel
    names, receptors = collect(lookup(ax, A)), collect(lookup(ax, R))
    poltype = ax[:polarization_type]
    named(a) = haskey(antab.tsys, a) || haskey(antab.gains, a)
    any(named, names) || throw(
        ArgumentError(
            "$(antab.path) names stations " *
                "$(join(sort!(collect(union(keys(antab.tsys), keys(antab.gains)))), ", ")), " *
                "and no antenna of spectral window `$window` ($(join(names, ", "))) has any of those names"
        )
    )
    return (;
        antenna_name = names,
        receptor_label = receptors,
        polarization_type = [poltype[R(j), A(i)] for j in eachindex(receptors), i in eachindex(names)],
    )
end

function _antab_receptor(roster, i, letter, station)
    j = findall(==(string(letter)), view(roster.polarization_type, :, i))
    length(j) == 1 || throw(
        ArgumentError(
            "ANTAB station $station gives polarization $letter, and the antenna's receptors are " *
                join(roster.polarization_type[:, i], ", ")
        )
    )
    return only(j)
end

function _antab_ifs(ms, ifs)
    window = XRadio.spectralwindow(ms)
    if isnothing(ifs)
        band = get(metadata(lookup(dims(ms, XRadio.Frequency))), :fitsidi_band, nothing)
        isnothing(band) && throw(
            ArgumentError(
                "spectral window `$window` does not record its FITS-IDI band (`fitsidi_band`), " *
                    "so nothing says which ANTAB IF it is; pass `ifs = Dict(\"$window\" => k, ...)`"
            )
        )
        return Int(band)
    end
    haskey(ifs, window) || throw(ArgumentError("`ifs` gives no IF for spectral window `$window`"))
    k = ifs[window]
    k isa Integer && return Int(k)
    nchan = length(XRadio.frequencies(ms))
    length(k) == nchan || throw(
        ArgumentError("`ifs` gives $(length(k)) IFs for spectral window `$window`, which has $nchan channels")
    )
    return collect(Int, k)
end

function _check_antab_ifs(antab, window, wanted)
    covered = Set{Int}()
    for block in values(antab.tsys), column in block.columns, (_, range) in column
        union!(covered, range)
    end
    isempty(covered) && throw(ArgumentError("$(antab.path) has no TSYS block with a system temperature"))
    wanted = vcat(wanted)
    issubset(wanted, covered) || throw(
        ArgumentError(
            "$(antab.path) gives system temperatures for IFs $(sort!(collect(covered))), " *
                "and spectral window `$window` is IFs $(sort!(unique(wanted)))"
        )
    )
    return nothing
end

function _antab_first_sample(ms)
    meta = metadata(dims(ms, Ti))
    scale, format = get(meta, :scale, nothing), get(meta, :format, nothing)
    (scale, format) == ("utc", "unix") || throw(
        ArgumentError(
            "ANTAB times are UTC, and spectral window `$(XRadio.spectralwindow(ms))` states its " *
                "time as $scale $format rather than utc unix"
        )
    )
    return minimum(XRadio.times(ms))
end

function _antab_unix(doy, seconds, t0)
    y = year(unix2datetime(t0))
    candidates = (datetime2unix(DateTime(yy)) + 86400 * (doy - 1) + seconds for yy in (y - 1):(y + 1))
    return argmin(t -> abs(t - t0), candidates)
end

function _dpfu_slot(curve, polarization)
    length(curve.dpfu) == 1 && return 1
    polarization in ("R", "X") && return 1
    polarization in ("L", "Y") && return 2
    throw(ArgumentError("a DPFU pair is right then left polarization, and this receptor is $polarization"))
end
