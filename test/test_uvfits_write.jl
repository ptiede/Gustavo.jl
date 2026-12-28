# ── write_uvfits ──────────────────────────────────────────────────────────────
#
# A written file is checked by reading it back with `load_uvfits`; the raw
# random-group arrays are checked where the encoding itself is the point.

using Test
using DimensionalData
using DimensionalData: lookup, Ti
using FITSFiles
using Dates: Date, DateTime
import XRadio

@isdefined(uvfits_fixture) || include("synthetic_uvfits.jl")
# XRadio's FITS-IDI fixture writer, from its test directory.
@isdefined(synthetic_fitsidi) || include(joinpath(pkgdir(XRadio), "test", "synthetic_fitsidi.jl"))

# Light-seconds stored at Float32.
const _UVW_RTOL = 1.0e-6

_layer(ms, key) = parent(ms[key])
_attrs(ms, dim) = DimensionalData.metadata(lookup(ms, dim))

function _measure_values(attrs)
    return Dict(k => (v isa XRadio.Measure ? XRadio.value(v) : v) for (k, v) in attrs)
end

# Every cell that is not a gap (flagged with weight zero) reads back verbatim;
# a gap reads back flagged with weight zero.
function _test_same_set(a, b; same_keys = true, time_atol = 0.0)
    same_keys && @test collect(keys(a)) == collect(keys(b))
    @test length(a) == length(b)
    for (m, n) in zip(a, b)
        @test XRadio.polarizations(m) == XRadio.polarizations(n)
        @test XRadio.frequencies(m) ≈ XRadio.frequencies(n)
        @test XRadio.times(m) ≈ XRadio.times(n) atol = time_atol
        @test XRadio.baselines(m) == XRadio.baselines(n)
        @test XRadio.scans(m) == XRadio.scans(n)
        @test eltype(m[:visibility]) === eltype(n[:visibility])
        gap = _layer(m, :flag) .& iszero.(_layer(m, :weight))
        @test isequal(_layer(m, :visibility)[.!gap], _layer(n, :visibility)[.!gap])
        @test _layer(m, :weight) == _layer(n, :weight)
        @test _layer(m, :flag) == _layer(n, :flag)
        written = [!all(view(gap, :, :, b, k)) for b in axes(gap, 3), k in axes(gap, 4)]
        uvw_m, uvw_n = _layer(m, :uvw), _layer(n, :uvw)
        @test all(
            isapprox(uvw_m[:, b, k], uvw_n[:, b, k]; rtol = _UVW_RTOL)
                for b in axes(written, 1), k in axes(written, 2) if written[b, k]
        )
        @test all(isnan, uvw_n[:, .!written])
        @test isequal(_FITS_EXT._antenna_union([m]), _FITS_EXT._antenna_union([n]))
        @test DimensionalData.metadata(m[:visibility])[:units] ==
            DimensionalData.metadata(n[:visibility])[:units]
    end
    return nothing
end

const _FITS_EXT = Base.get_extension(Gustavo, :GustavoFITSFilesExt)

_scan(ps, name) = filter(ms -> only(XRadio.scans(ms)) == name, ps)
_tmp(name = "out.uvfits") = joinpath(mktempdir(), name)
_quiet_write(path, ps) = Test.@test_logs (:warn, r"earth_orientation") (:warn, r"BUNIT") (:warn, r"BUNIT") write_uvfits(path, ps)

@testset "write_uvfits" begin
    @testset "round trip of a UVFITS file" begin
        # Weights: flagged (-3), zero (+0.0), flagged with zero weight (-0.0);
        # scan 1 has no record for AA–CC at its second time.
        weights = fill(2.0f0, 11, 2, 2)
        weights[1, 1, 2] = -3.0f0
        weights[2, 2, 1] = 0.0f0
        weights[3, 1, 1] = -0.0f0
        path, _ = uvfits_fixture(; weights)
        ps = load_uvfits(path)
        out = write_uvfits(_tmp(), ps)
        back = load_uvfits(out)
        _test_same_set(ps, back)

        for (m, n) in zip(ps, back)
            @test haskey(n, :effective_integration_time)
            @test _layer(m, :effective_integration_time) == _layer(n, :effective_integration_time)
            @test _measure_values(_attrs(m, XRadio.Frequency)) == _measure_values(_attrs(n, XRadio.Frequency))
            @test _measure_values(_attrs(m, Ti)) == _measure_values(_attrs(n, Ti))
            @test DimensionalData.metadata(m)[:earth_orientation] ==
                DimensionalData.metadata(n)[:earth_orientation]
            fs_m, fs_n = XRadio.field_and_source(m), XRadio.field_and_source(n)
            @test collect(fs_m[:field_phase_center_direction]) ≈ collect(fs_n[:field_phase_center_direction])
            @test collect(DimensionalData.branches(m)[:antenna][:antenna_dish_diameter]) ==
                collect(DimensionalData.branches(n)[:antenna][:antenna_dish_diameter])
        end

        scan1, back1 = ps[:src_3C273_spw_0_scan_1], back[:src_3C273_spw_0_scan_1]
        # The flagged zero-weight sample (BB–CC, LL, IF 1, first time) reads back
        # flagged with weight zero and visibility zero.
        cell = (2, 1, 3, 1)
        @test _layer(scan1, :flag)[cell...] && iszero(_layer(scan1, :weight)[cell...])
        @test _layer(back1, :flag)[cell...]
        @test iszero(_layer(back1, :weight)[cell...])
        @test iszero(_layer(back1, :visibility)[cell...])
        # The zero-weight sample stays unflagged.
        @test !_layer(back1, :flag)[1, 1, 2, 1] && iszero(_layer(back1, :weight)[1, 1, 2, 1])
        # The missing record is still missing.
        @test all(_layer(back1, :flag)[:, :, 2, 2])
        @test all(isnan, _layer(back1, :visibility)[:, :, 2, 2])
    end

    @testset "the random-group encoding" begin
        weights = fill(2.0f0, 11, 2, 2)
        weights[1, 1, 2] = -3.0f0
        weights[3, 1, 1] = -0.0f0
        path, args = uvfits_fixture(; weights)
        out = write_uvfits(_tmp(), load_uvfits(path))
        hdus = FITSFiles.fits(out; access = :mapped, scale = false)
        cards = hdus[1].cards
        card(key) = only(c.value for c in cards if rstrip(string(c.key)) == key)
        @test card("NAXIS") == 7
        @test [card("NAXIS$n") for n in 1:7] == [0, 3, 2, 1, 2, 1, 1]
        @test card("GROUPS") === true
        @test card("PCOUNT") == 7 && card("GCOUNT") == 11
        @test [card("CTYPE$n") for n in 2:7] == ["COMPLEX", "STOKES", "FREQ", "IF", "RA", "DEC"]
        @test card("CRVAL3") == -1.0 && card("CDELT3") == -1.0
        @test strip(card("BUNIT")) == "JY"
        @test card("BITPIX") == -32
        # Reals are written with E exponents, which every FITS reader parses.
        @test any(c -> occursin(r"= +-?[0-9.]+E[+-]?[0-9]", repr(c)), cards)
        @test !any(c -> occursin(r"= +-?[0-9.]+D[+-]?[0-9]", repr(c)), cards)
        cube = _FITS_EXT._visibility_cube(cards, hdus[1].data.data)
        data = _FITS_EXT._parameters(hdus[1].data, cards)
        # Eleven records: the missing cell is not written.
        @test size(cube, 1) == 11
        # (time, baseline) order.
        bl = Int.(data.BASELINE)
        @test bl[1:3] == [258, 259, 515]
        @test data[Symbol("UU---SIN")] ≈ args.uvw[:, 1] rtol = _UVW_RTOL
        # On-disk STOKES order is RR, LL; record 1 is AA–BB at the first time,
        # whose LL weight in IF 2 is flagged.
        @test cube[1, 3, 2, 1, 2] == -3.0f0
        w = cube[3, 3, 2, 1, 1]
        @test iszero(w) && signbit(w)
        @test iszero(cube[3, 1, 2, 1, 1])
        # DATE is the Julian Date of the day's 0h UT and the fraction of that day.
        @test all(d -> isinteger(d - 0.5), data.DATE[:, 1])
        @test all(0 .<= data.DATE[:, 2] .< 1)
    end

    @testset "element type" begin
        path, _ = uvfits_fixture()
        ps32 = load_uvfits(path)
        @test eltype(load_uvfits(write_uvfits(_tmp(), ps32))[1][:visibility]) === ComplexF32
        ps64 = load_uvfits(path; element_type = Float64)
        back64 = load_uvfits(write_uvfits(_tmp(), ps64))
        @test eltype(back64[1][:visibility]) === ComplexF64
        @test eltype(back64[1][:weight]) === Float64
        _test_same_set(ps64, back64)
    end

    @testset "windows of several channels" begin
        ps = XRadio.Testing.processing_set(; nscan = 2, nspw = 2, nantenna = 3)
        ms = Gustavo.materialize(ps)
        for (i, m) in pairs(collect(ms))
            m[:visibility] .= complex.(Float32.(i .+ reshape(1:length(m[:visibility]), size(m[:visibility]))), 1.0f0)
        end
        # A gap record: every sample of scan 1's A1–A2 at its second time.
        for m in _scan(ms, "1")
            m[:flag][:, :, 1, 2] .= true
            m[:weight][:, :, 1, 2] .= 0
        end
        # A gap sample in a written record.
        ms[1][:flag][1, 1, 2, 1] = true
        ms[1][:weight][1, 1, 2, 1] = 0
        out = _tmp()
        _quiet_write(out, ms)
        back = load_uvfits(out)
        @test collect(keys(back)) ==
            [:src_SRC_spw_0_scan_1, :src_SRC_spw_1_scan_1, :src_SRC_spw_0_scan_2, :src_SRC_spw_1_scan_2]
        _test_same_set(ms, back; same_keys = false, time_atol = 0.01)
        @test all(isnan, _layer(back[1], :visibility)[:, :, 1, 2])
        @test iszero(_layer(back[1], :visibility)[1, 1, 2, 1])
        hdus = FITSFiles.fits(out; access = :mapped, scale = false)
        @test size(hdus[1].data.data)[4:5] == (8, 2)

        # Without an `earth_orientation`, GSTIA0 and DEGPDY come from RDATE.
        an = only(h for h in hdus if _FITS_EXT.card_value(h.cards, "EXTNAME") == "AIPS AN")
        rdate = Date(_FITS_EXT.card_value(an.cards, "RDATE"))
        @test _FITS_EXT.card_value(an.cards, "GSTIA0") == _FITS_EXT._sidereal_time(rdate).gst_iat0
        @test _FITS_EXT.card_value(an.cards, "DEGPDY") == _FITS_EXT._sidereal_time(rdate).earth_rot_rate
    end

    @testset "sidereal time at 0h UT on RDATE" begin
        # AIPS Memo 117's AN header example: RDATE 2010-03-08, UT1UTC 0.0438 s;
        # its GSTIA0 includes UT1 − UTC, which the formula takes as zero.
        st = _FITS_EXT._sidereal_time(Date(2010, 3, 8))
        @test st.gst_iat0 ≈ 165.59053797569999 - 0.043832778930664062 * 360.9856 / 86400 atol = 1.0e-5
        @test st.earth_rot_rate ≈ 360.98564385930001 atol = 1.0e-5
    end

    @testset "round trip of a fitsidi2msv4 store" begin
        idi = joinpath(mktempdir(), "two_scans.idifits")
        synthetic_fitsidi(
            idi; baselines = [(1, 2), (1, 3), (2, 3)],
            scans = [(; source = 1, start = 0.0, ntime = 3), (; source = 1, start = 600.0, ntime = 2)],
        )
        dest = joinpath(mktempdir(), "two_scans.ps.zarr")
        Test.@test_logs (:warn,) (:warn,) match_mode = :any XRadio.fitsidi2msv4(
            idi, dest; mode = "w", release_date = "2000-01-01"
        )
        ps = Gustavo.materialize(open(XRadio.ProcessingSet, dest))
        for m in _scan(ps, "2")
            m[:flag][:, :, 3, 2] .= true
            m[:weight][:, :, 3, 2] .= 0
        end
        out = _tmp()
        _quiet_write(out, ps)
        back = load_uvfits(out)
        _test_same_set(ps, back; same_keys = false, time_atol = 0.01)
        for m in _scan(back, "2")
            @test all(_layer(m, :flag)[:, :, 3, 2])
            @test all(iszero, _layer(m, :weight)[:, :, 3, 2])
        end
    end

    @testset "FQ sideband, stated or derived" begin
        freqs = 2.3e11 .+ 2.0e6 .* (0:7)
        for sideband in (1, -1)
            m = XRadio.Testing.measurement_set(; frequencies = sideband > 0 ? freqs : reverse(freqs))
            meta = _attrs(m, XRadio.Frequency)
            # Stated against the channel direction, so reading the stored value
            # and deriving one give different answers.
            meta[:sideband] = -sideband
            @test _FITS_EXT._window_signature(m).sideband == -sideband
            delete!(meta, :sideband)
            @test _FITS_EXT._window_signature(m).sideband == sideband
        end
        @test_throws "no direction to derive one from" _FITS_EXT._channel_direction([2.3e11])
    end

    # AIPS Memo 117: `TOTAL BANDWIDTH / |CH WIDTH|` is an IF's channel count,
    # the length of the FREQ axis.
    @testset "FQ widths of averaged and selected channels" begin
        function fq_widths(ps)
            hdus = fits(write_uvfits(_tmp(), ps))
            fq = only(h for h in hdus if get(h.cards, "EXTNAME", "") == "AIPS FQ").data
            width, total = (vec(_FITS_EXT._fq_matrix(getproperty(fq, Symbol(c)))) for c in ("CH WIDTH", "TOTAL BANDWIDTH"))
            nfreq = _FITS_EXT.card_value(hdus[1].cards, "NAXIS4")
            @test total == nfreq .* width
            return width, total
        end
        band(ps) = XRadio.average(ps, XRadio.ByChannel(_ -> :band))

        # Eight one-channel IFs, read as one window.
        nif = 8
        path, _ = uvfits_fixture(;
            if_freqs = 32.0e6 .* (0:(nif - 1)),
            vis = ones(ComplexF32, 11, 2, nif), weights = ones(Float32, 11, 2, nif),
        )
        ps = load_uvfits(path)
        @test fq_widths(ps) == (fill(32.0e6, nif), fill(32.0e6, nif))
        @test fq_widths(XRadio.average(ps, XRadio.ChannelBins(4))) == (fill(128.0e6, 2), fill(128.0e6, 2))
        @test fq_widths(band(ps)) == ([256.0e6], [256.0e6])
        half = XRadio.ProcessingSet(
            OrderedDict(k => read(ms)[Frequency = At(XRadio.frequencies(ms)[1:4])] for (k, ms) in pairs(ps)),
            DimensionalData.metadata(ps),
        )
        @test fq_widths(half) == (fill(32.0e6, 4), fill(32.0e6, 4))

        # Two windows of eight 2 MHz channels, one IF each.
        two = XRadio.Testing.processing_set(; nspw = 2)
        back = load_uvfits(write_uvfits(_tmp(), two))
        @test fq_widths(back) == (fill(2.0e6, 2), fill(16.0e6, 2))
        @test fq_widths(band(back)) == (fill(16.0e6, 2), fill(16.0e6, 2))
    end

    @testset "a window falling in frequency is written rising, as upper sideband" begin
        path, _ = uvfits_fixture()
        ps = load_uvfits(path)
        falling = XRadio.ProcessingSet(
            OrderedDict(k => read(ms)[Frequency = At(reverse(XRadio.frequencies(ms)))] for (k, ms) in pairs(ps)),
            DimensionalData.metadata(ps),
        )
        @test all(ms -> issorted(XRadio.frequencies(ms); rev = true), falling)
        out = _tmp()
        write_uvfits(out, falling)
        back = load_uvfits(out)
        _test_same_set(ps, back; same_keys = false, time_atol = 0.01)
        fq = only(h for h in fits(out) if get(h.cards, "EXTNAME", "") == "AIPS FQ").data
        @test all(==(1), fq.SIDEBAND)
        @test all(>(0), getproperty(fq, Symbol("CH WIDTH")))
    end

    @testset "refusals" begin
        path, _ = uvfits_fixture()
        ps = load_uvfits(path)
        out = write_uvfits(_tmp(), ps)
        @test_throws "exists; pass `overwrite = true`" write_uvfits(out, ps)
        @test write_uvfits(out, ps; overwrite = true) == out

        other = load_uvfits(first(uvfits_fixture(; object = "OTHER")))
        @test_throws "Select one first" write_uvfits(_tmp(), merge(ps, other))

        shifted = load_uvfits(first(uvfits_fixture(; if_freqs = [0.0, 64.0e6])))
        mixed = merge(_scan(ps, "1"), _scan(shifted, "2"))
        @test_throws "differ from those of scan 1" write_uvfits(_tmp(), mixed)

        rr_rl = XRadio.Testing.processing_set(; polarizations = ["RR", "RL"])
        @test_throws "not a contiguous run" write_uvfits(_tmp(), rr_rl)

        two = Gustavo.materialize(XRadio.Testing.processing_set(; nspw = 2, nantenna = 3))
        _scan(two, "1")[2][:uvw] .+= 1
        @test_throws "of one scan state different uvw" write_uvfits(_tmp(), two)
    end
end
