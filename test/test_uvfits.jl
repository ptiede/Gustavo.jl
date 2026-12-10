# ── load_uvfits ───────────────────────────────────────────────────────────────
#
# Every assertion compares against the values written into the fixture file,
# so a reader that places a value in the wrong cell fails even when the result
# conforms to the standard.

using Test
using DimensionalData
using DimensionalData: dims, lookup, Ti
using FITSFiles
using StableRNGs: StableRNG
using Dates: DateTime, datetime2julian
import XRadio

@isdefined(uvfits_fixture) || include("synthetic_uvfits.jl")

const _UVF_C = 299792458.0

# The (Measurement Set, time, baseline) cell that record `r` lands in.
function _record_cell(ps, args, r)
    key = args.times[r] < args.times[1] + 50 ? :src_3C273_spw_0_scan_1 : :src_3C273_spw_0_scan_2
    ms = ps[key]
    k = argmin(abs.(collect(lookup(ms[:visibility], Ti)) .- args.times[r]))
    names = ["AA", "BB", "CC"]
    a, b = names[args.baselines[r][1]], names[args.baselines[r][2]]
    bl = findfirst(
        i -> ms[:baseline_antenna1_name][i] == a && ms[:baseline_antenna2_name][i] == b,
        eachindex(parent(ms[:baseline_antenna1_name])),
    )
    return ms, k, bl
end

@testset "load_uvfits" begin
    schema = Gustavo.GUSTAVO_VISIBILITY_SCHEMA
    path, args = uvfits_fixture()
    ps = load_uvfits(path)

    @testset "one Measurement Set per NX scan, keyed by source, window and scan" begin
        @test ps isa XRadio.ProcessingSet
        @test collect(keys(ps)) == [:src_3C273_spw_0_scan_1, :src_3C273_spw_0_scan_2]
        @test isempty(XRadio.check(ps; schemas = [schema]))
    end

    @testset "a baseline stored in reverse order is read in one order" begin
        _, base = uvfits_fixture()
        nrec = length(base.times)
        vis = ComplexF32[complex(r + p / 4, c / 8 + p) for r in 1:nrec, p in 1:4, c in 1:2]
        weights = fill(2.0f0, nrec, 4, 2)
        kw = (; stokes = [-1, -2, -3, -4], weights)
        ref = load_uvfits(first(uvfits_fixture(; vis, kw...)))
        # Record 4 (AA–BB at the second time) written as BB–AA.
        rvis, ruvw, rbls = copy(vis), copy(base.uvw), copy(base.baselines)
        rbls[4] = reverse(rbls[4])
        rvis[4, :, :] .= conj.(vis[4, [1, 2, 4, 3], :])
        ruvw[4, :] .= .-base.uvw[4, :]
        rev = load_uvfits(first(uvfits_fixture(; vis = rvis, uvw = ruvw, baselines = rbls, kw...)))
        @test collect(keys(rev)) == collect(keys(ref))
        for (m, n) in zip(ref, rev)
            @test collect(n[:baseline_antenna1_name]) == collect(m[:baseline_antenna1_name])
            @test isequal(parent(n[:visibility]), parent(m[:visibility]))
            @test isequal(parent(n[:uvw]), parent(m[:uvw]))
            @test parent(n[:flag]) == parent(m[:flag])
        end
    end

    # The fixture's times lie 10 s apart within a scan and 90 s apart between
    # scans, so these tests set `gap` clear of both.
    @testset "without an NX table, scans split at time gaps over `gap`" begin
        nonx = load_uvfits(first(uvfits_fixture(; scans = nothing)); gap = 30)
        @test collect(keys(nonx)) == collect(keys(ps))
        for (m, n) in zip(ps, nonx)
            @test isequal(parent(m[:visibility]), parent(n[:visibility]))
            @test collect(m[:scan_name]) == collect(n[:scan_name])
        end
    end

    @testset "a record within its integration time of an NX window belongs to it" begin
        _, base = uvfits_fixture()
        t0 = minimum(base.times)
        # Scan 1's second time lies 5 s past its window, inside its 8 s INTTIM.
        edge = first(uvfits_fixture(; scans = [(t0 - 5, t0 + 5), (t0 + 95, t0 + 115)]))
        near = @test_logs (:warn, r"BUNIT") load_uvfits(edge)
        @test collect(keys(near)) == collect(keys(ps))
        for (m, n) in zip(ps, near)
            @test collect(m[:scan_name]) == collect(n[:scan_name])
        end
    end

    @testset "records outside the NX table continue a scan within `gap`, else form new ones" begin
        _, base = uvfits_fixture()
        t0 = minimum(base.times)
        # Only the first time of scan 1 lies in the table, with 1 s integrations;
        # its second time is 10 s on, and scan 2 starts 90 s after that.
        short = first(uvfits_fixture(; scans = [(t0 - 5, t0 + 5)], inttim = fill(1.0, length(base.times))))
        cut = @test_logs (:warn, r"BUNIT") (:warn, r"8 of 11 records .* 2 continue an NX scan .* other 6 form 1 further scans") load_uvfits(short; gap = 30)
        @test collect(keys(cut)) == collect(keys(ps))
        for (m, n) in zip(ps, cut)
            @test isequal(parent(m[:visibility]), parent(n[:visibility]))
            @test collect(m[:scan_name]) == collect(n[:scan_name])
        end
        # With `gap` under 10 s, each later time is a scan of its own.
        fine = @test_logs (:warn, r"BUNIT") (:warn, r"0 continue an NX scan .* other 8 form 3 further scans") load_uvfits(short; gap = 5)
        @test length(fine) == 4
        @test sort([only(unique(collect(ms[:scan_name]))) for ms in fine]) == ["1", "2", "3", "4"]
    end

    @testset "`gap` sets where a file without an NX table splits its scans" begin
        nonx = first(uvfits_fixture(; scans = nothing))
        @test length(load_uvfits(nonx; gap = 30)) == 2
        @test length(load_uvfits(nonx; gap = 5)) == 4
    end

    @testset "axes" begin
        ms = ps[:src_3C273_spw_0_scan_1]
        @test map(DimensionalData.name, dims(ms[:visibility])) ==
            (:Polarization, :Frequency, :BaselineID, :Ti)
        @test map(DimensionalData.name, dims(ms[:uvw])) == (:UVWLabel, :BaselineID, :Ti)
        @test collect(lookup(ms[:visibility], XRadio.Polarization)) == ["RR", "LL"]
        @test collect(lookup(ms[:visibility], XRadio.Frequency)) == 86.0e9 .+ [0.0, 32.0e6]
        @test collect(lookup(ms[:visibility], Ti)) ≈ args.times[1] .+ [0, 10] atol = 0.01
        @test collect(ms[:baseline_antenna1_name]) == ["AA", "AA", "BB"]
        @test collect(ms[:baseline_antenna2_name]) == ["BB", "CC", "CC"]
        @test eltype(ms[:visibility]) === ComplexF32
        @test eltype(ms[:uvw]) === Float64
        @test eltype(load_uvfits(path; element_type = Float64)[1][:visibility]) === ComplexF64
    end

    @testset "values land at their (polarization, channel, baseline, time)" begin
        # The file's STOKES axis is (LL, RR); the Measurement Set's is (RR, LL).
        disk = (2, 1)
        for r in eachindex(args.times)
            ms, k, bl = _record_cell(ps, args, r)
            for p in 1:2, c in 1:2
                @test parent(ms[:visibility])[p, c, bl, k] == args.vis[r, disk[p], c]
            end
            @test parent(ms[:uvw])[:, bl, k] == Float64.(Float32.(args.uvw[r, :])) .* _UVF_C
        end
    end

    @testset "weights and flags" begin
        ms, k, bl = _record_cell(ps, args, 1)
        @test parent(ms[:weight])[2, 2, bl, k] == 3.0f0        # w < 0
        @test parent(ms[:flag])[2, 2, bl, k]
        @test parent(ms[:weight])[1, 2, bl, k] == 2.0f0        # w > 0
        @test !parent(ms[:flag])[1, 2, bl, k]
        ms, k, bl = _record_cell(ps, args, 2)
        @test parent(ms[:weight])[1, 1, bl, k] == 0.0f0        # w == 0
        @test !parent(ms[:flag])[1, 1, bl, k]
        @test parent(ms[:visibility])[1, 1, bl, k] == args.vis[2, 2, 1]

        # No record for AA–CC at the second time of scan 1.
        ms = ps[:src_3C273_spw_0_scan_1]
        cell = (:, :, 2, 2)
        @test all(isnan, parent(ms[:visibility])[cell...])
        @test all(iszero, parent(ms[:weight])[cell...])
        @test all(parent(ms[:flag])[cell...])
        @test count(parent(ms[:flag])) == 1 + 4
        @test !any(parent(ps[:src_3C273_spw_0_scan_2][:flag]))
    end

    @testset "antennas" begin
        ant = DimensionalData.branches(ps[1])[:antenna]
        @test collect(lookup(ant[:antenna_position], XRadio.AntennaName)) == ["AA", "BB", "CC"]
        @test parent(ant[:antenna_position]) == args.positions
        @test collect(XRadio.mounts(ant)) == [
            XRadio.MountAltAz(), XRadio.MountEquatorial((2.5, 0.0, 0.0)), XRadio.MountNasmythR(),
        ]
        @test parent(ant[:antenna_receptor_angle]) ≈ deg2rad.([args.polaa'; args.polab'])
        @test collect(XRadio.polarization_types(ps[1])[:, 1]) == ["R", "L"]
        @test collect(ant[:antenna_dish_diameter]) == fill(25.0, 3)
        @test all(==([(1, 1), (2, 2)]), eachcol(Gustavo.feed_pairs(ps[1])))
    end

    @testset "integration time" begin
        meta(ms) = DimensionalData.metadata(lookup(ms[:visibility], Ti))
        @test XRadio.value(meta(ps[1])[:integration_time]) == 8.0
        @test all(==(8.0), parent(ps[2][:effective_integration_time]))
        # Without INTTIM, the scan's time spacing and no per-sample time.
        bare = load_uvfits(first(uvfits_fixture(; inttim = nothing)))
        @test XRadio.value(meta(bare[1])[:integration_time]) ≈ 10.0 atol = 0.01
        @test !haskey(bare[1], :effective_integration_time)
    end

    @testset "INTTIM varying within a scan" begin
        inttim = Float64.(1:length(args.times))
        vpath, vargs = uvfits_fixture(; inttim)
        varying = load_uvfits(vpath)
        @test isempty(XRadio.check(varying; schemas = [schema]))
        for r in eachindex(vargs.times)
            ms, k, bl = _record_cell(varying, vargs, r)
            @test parent(ms[:effective_integration_time])[bl, k] == inttim[r]
        end
        eff = varying[:src_3C273_spw_0_scan_1][:effective_integration_time]
        @test map(DimensionalData.name, dims(eff)) == (:BaselineID, :Ti)
        @test parent(eff)[2, 2] == 0.0      # AA–CC, second time: no record
        @test DimensionalData.metadata(eff)[:units] == "s"
        meta(ms) = DimensionalData.metadata(lookup(ms[:visibility], Ti))
        @test XRadio.value(meta(varying[:src_3C273_spw_0_scan_1])[:integration_time]) == 5.0
        @test XRadio.value(meta(varying[:src_3C273_spw_0_scan_2])[:integration_time]) == 11.0

        store = joinpath(mktempdir(), "varying.ps.zarr")
        write(store, varying; schemas = [schema])
        back = read(XRadio.ProcessingSet, store)
        for k in keys(varying)
            @test parent(back[k][:effective_integration_time]) ==
                parent(varying[k][:effective_integration_time])
        end
    end

    @testset "visibility units" begin
        units(ps) = DimensionalData.metadata(ps[1][:visibility])[:units]
        @test units(ps) == "Jy"
        @test units(load_uvfits(first(uvfits_fixture(; bunit = "UNCALIB")))) == "uncalib"
        nounit = first(uvfits_fixture(; bunit = nothing))
        @test_logs (:warn, r"no BUNIT") match_mode = :any load_uvfits(nounit)
        @test units(@test_logs (:warn,) match_mode = :any load_uvfits(nounit)) == "uncalib"
    end

    @testset "BSCALE and BZERO" begin
        scaled = load_uvfits(first(uvfits_fixture(; scaling = (2.0, 0.5))))
        @test keys(scaled) == keys(ps)
        for k in keys(ps), layer in (:visibility, :weight, :flag)
            @test isequal(parent(scaled[k][layer]), parent(ps[k][layer]))
        end
    end

    @testset "what GUSTAVO_VISIBILITY_SCHEMA describes" begin
        ms = ps[1]
        fm = DimensionalData.metadata(lookup(ms[:visibility], XRadio.Frequency))
        @test fm[:sideband] == 1
        @test XRadio.value(fm[:total_bandwidth]) == 32.0e6
        @test XRadio.value(fm[:channel_width]) == 32.0e6
        @test !haskey(ms, :sub_scan_name)
        eo = DimensionalData.metadata(ms)[:earth_orientation]
        @test eo[:gst_iat0] == 196.74
        @test eo[:earth_rot_rate] == 360.9856
        @test eo[:ut1utc] == -0.02
        @test eo[:polarx] == 0.1
        @test eo[:polary] == 0.3
        @test eo[:datutc] == 37.0
        @test eo[:xyzhand] == "RIGHT"
        @test eo[:poltype] == "APPROX"
        fas = DimensionalData.branches(ms)[:field_and_source_base]
        @test collect(fas[:source_name]) == ["3C273"]
        @test parent(fas[:field_phase_center_direction]) ≈ deg2rad.([187.27791667; 2.05238889;;])
    end

    @testset "a Zarr round trip" begin
        store = joinpath(mktempdir(), "fixture.ps.zarr")
        write(store, ps; schemas = [schema])
        back = read(XRadio.ProcessingSet, store)
        @test collect(keys(back)) == collect(keys(ps))
        for k in keys(ps)
            for v in (:visibility, :weight, :flag, :uvw)
                @test isequal(parent(back[k][v]), parent(ps[k][v]))
            end
            @test DimensionalData.metadata(back[k])[:earth_orientation][:poltype] == "APPROX"
            @test DimensionalData.metadata(back[k][:visibility])[:units] == "Jy"
        end
    end

    @testset "a file the reader cannot place" begin
        image = joinpath(mktempdir(), "image.fits")
        write(image, HDU[HDU(FITSFiles.Primary, zeros(Float32, 4, 4))])
        @test_throws "is not random-group data" load_uvfits(image)

        repeated = copy(args.baselines)
        repeated[2] = repeated[1]
        @test_throws "both hold baseline AA-BB" load_uvfits(first(uvfits_fixture(; baselines = repeated)))

        ext = Base.get_extension(Gustavo, :GustavoFITSFilesExt)
        @test ext._rdate_jd_or_zero("") == 0.0
        jd = ext._rdate_jd_or_zero("2024-04-08")
        @test jd == datetime2julian(DateTime(2024, 4, 8))
        @test ext._rdate_jd_or_zero("2024-04-08T00:00:00.0") == jd
        @test ext._rdate_jd_or_zero("08/04/94") == datetime2julian(DateTime(1994, 4, 8))
        @test_throws "RDATE \"2024/04/08\" is not a FITS date" ext._rdate_jd_or_zero("2024/04/08")
    end

    @testset "a data unit with axes in any order" begin
        ext = Base.get_extension(Gustavo, :GustavoFITSFilesExt)
        # Two records of UU, DATE, DATE, then a data array of STOKES (2),
        # COMPLEX (3), IF (2) and FREQ (2), an order other than AIPS's.
        len = (2, 3, 2, 2)
        ctype = ("STOKES", "COMPLEX", "IF", "FREQ")
        for T in (Float32, Float64)
            params = T[0.5 2.0; 0.125 0.375; 0.25 0.75]
            data = reshape(T.(1:(2 * prod(len))), 2, len...)
            cards = [
                [FITSFiles.Card("CTYPE$(d + 1)", ctype[d]) for d in 1:4]...,
                FITSFiles.Card("PSCAL1", 2.0), FITSFiles.Card("PZERO2", 2.4600005f6),
            ]
            columns = (; var"UU---SIN" = params[1, :], DATE = permutedims(params[2:3, :]), data)
            path = joinpath(mktempdir(), "groups.uvfits")
            write(path, HDU[HDU(FITSFiles.Random, columns, cards)])
            hdu = FITSFiles.fits(path; access = :mapped, scale = false)[1]
            cards = hdu.cards
            cube = ext._visibility_cube(cards, hdu.data.data)
            @test size(cube) == (2, 3, 2, 2, 2)
            @test all(
                cube[r, part, p, c, i] === data[r, p, part, i, c]
                    for r in 1:2, part in 1:3, p in 1:2, c in 1:2, i in 1:2
            )
            pars = ext._parameters(hdu.data, cards)
            @test pars[Symbol("UU---SIN")] == 2.0 .* params[1, :]
            # A Julian-day PZERO keeps the time of day it is added to.
            @test pars.DATE == [2460000.5 .+ params[2, :] params[3, :]]
            @test eltype(pars.DATE) === Float64
        end
    end

    @testset "a flag read from the file is a flag like the solver's" begin
        CALu = Gustavo.Calibration
        geom = CALu.DataGeometry(ps)
        model = CALu.GainModel(;
            phase = (;
                ph = CALu.GainComponent(
                    CALu.ConstantTerm(); Ti = CALu.PerScan(),
                    Frequency = CALu.PerSpectralWindow(), Feed = CALu.PerFeed(),
                ),
            ),
        )
        layout = CALu.plan_parameters(model, geom.antennas, geom)
        sol = CALu.CalibrationSolution(
            model, layout, geom, 0.3 .* randn(StableRNG(3), layout.nθ), (;),
        )
        ms, k, bl = _record_cell(ps, args, 1)
        cell = (2, 2, bl, k)

        # A degenerate gain flags a sample and keeps its weight, as the file's
        # negative weight does.
        bad = deepcopy(sol)
        foreach(c -> parent(c.params) .= NaN, bad.components)
        gainflagged = calibrate(bad, ps; apply_flags = false)[1]
        @test parent(gainflagged[:flag])[1, 2, bl, k]
        @test parent(gainflagged[:weight])[1, 2, bl, k] == parent(ms[:weight])[1, 2, bl, k]
        @test parent(ms[:flag])[cell...] && parent(ms[:weight])[cell...] > 0

        # A phase-only correction leaves the flagged sample flagged at |w|.
        out = calibrate(sol, ps; apply_flags = false)[1]
        @test parent(out[:flag])[cell...]
        @test parent(out[:weight])[cell...] ≈ 3.0f0
    end
end
