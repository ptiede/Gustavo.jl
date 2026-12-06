@testset "ANTAB" begin
    dir = mktempdir()
    antab(text) = (path = joinpath(dir, "$(hash(text)).antab"); write(path, text); path)
    A, R = XRadio.AntennaName, XRadio.ReceptorLabel

    @testset "parser: GAIN + TSYS layouts" begin
        parsed = read_antab(
            antab(
                """
                GAIN AA ELEV DPFU = 0.031000 POLY = 1.0 /
                GAIN MG ELEV DPFU = 0.0179, 0.0168 POLY = 0.727119, 0.00947339, -0.00008222 /
                GAIN NN ALTAZ FREQ = 220000, 225000 DPFU = 1.0 POLY = 1.0, 0.5 /

                TSYS AA  FT=1.0  TIMEOFF=0
                INDEX = 'L1|R1', 'L2|R2'
                /
                100 12:00:00     2.5    3.5
                100 12:30.5      2.7    3.7
                /
                TSYS MG timeoff= 0.0  FT = 1.0  INDEX = 'R1:32', 'L1:32:2', 'X' /
                100 12:00:00     200.0  220.0  0.0  ! a comment
                /
                """
            )
        )
        @test parsed isa Antab
        aa_gain = only(parsed.gains["AA"])
        @test (aa_gain.kind, aa_gain.dpfu, aa_gain.poly, aa_gain.freq) == ("POWER(EL)", [0.031], [1.0], nothing)
        @test only(parsed.gains["MG"]).dpfu == [0.0179, 0.0168]
        @test only(parsed.gains["MG"]).poly == [0.727119, 0.00947339, -0.00008222]
        @test only(parsed.gains["NN"]).kind == "POWER(ZA)"
        @test only(parsed.gains["NN"]).freq == (2.2e11, 2.25e11)

        # A header over several lines, paired receptors, and decimal minutes.
        aa = parsed.tsys["AA"]
        @test aa.columns == [[('L', 1:1:1), ('R', 1:1:1)], [('L', 2:1:2), ('R', 2:1:2)]]
        @test aa.doy == [100, 100]
        @test aa.seconds == [43200.0, 45030.0]
        @test aa.values == [2.5 3.5; 2.7 3.7]

        # A one-line header, ranges with and without a step, and an unused column.
        mg = parsed.tsys["MG"]
        @test mg.columns == [[('R', 1:1:32)], [('L', 1:2:31)], Tuple{Char, StepRange{Int, Int}}[]]
        @test mg.values == [200.0 220.0 0.0]
        @test startswith(repr(parsed), "Antab(") && occursin("stations AA, MG, NN", repr(parsed))

        @test_throws "only ELEV and ALTAZ" read_antab(antab("GAIN AA EQUAT DPFU = 1.0 POLY = 1.0 /\n"))
        @test_throws "no DPFU" read_antab(antab("GAIN AA ELEV POLY = 1.0 /\n"))
        @test_throws "no POLY" read_antab(antab("GAIN AA ELEV DPFU = 1.0 /\n"))
        @test_throws "gives 3 DPFU values" read_antab(antab("GAIN AA ELEV DPFU = 1.0, 2.0, 3.0 POLY = 1.0 /\n"))
        @test_throws "FREQ is a lower and an upper frequency" read_antab(
            antab("GAIN AA ELEV FREQ = 220000 DPFU = 1.0 POLY = 1.0 /\n")
        )
        @test_throws "no GAIN record" read_antab(antab("TSYS AA INDEX = 'R1' /\n100 12:00:00 1.0\n/\n"))
        @test_throws "a second TSYS block for AA" read_antab(
            antab(
                "GAIN AA ELEV DPFU = 1.0 POLY = 1.0 /\nTSYS AA INDEX = 'R1' /\n/\nTSYS AA INDEX = 'R1' /\n/\n"
            )
        )
        @test_throws "uses INDEX2" read_antab(
            antab(
                "GAIN AA ELEV DPFU = 1.0 POLY = 1.0 /\nTSYS AA INDEX = 'R1' INDEX2 = 'L1' /\n/\n"
            )
        )
        @test_throws "names 2 columns, and this row has 1" read_antab(
            antab(
                "GAIN AA ELEV DPFU = 1.0 POLY = 1.0 /\nTSYS AA INDEX = 'R1', 'L1' /\n100 12:00:00 1.0\n/\n"
            )
        )
        @test_throws "unrecognized INDEX entry" read_antab(
            antab(
                "GAIN AA ELEV DPFU = 1.0 POLY = 1.0 /\nTSYS AA INDEX = 'Q1' /\n/\n"
            )
        )
        @test_throws "unrecognized time '12'" read_antab(
            antab(
                "GAIN AA ELEV DPFU = 1.0 POLY = 1.0 /\nTSYS AA INDEX = 'R1' /\n100 12 1.0\n/\n"
            )
        )
        @test_throws "has no `/` closing its rows" read_antab(
            antab("GAIN AA ELEV DPFU = 1.0 POLY = 1.0 /\nTSYS AA INDEX = 'R1' /\n100 12:00:00 1.0\n")
        )
    end

    # `Testing.processing_set` starts at 2021-03-04T00:00:00, day 63, with four
    # 30 s integrations, in windows at 230 and 230.1 GHz.
    text = """
    GAIN AA ELEV DPFU = 0.031 POLY = 1.0 /
    GAIN MG ELEV DPFU = 0.0179, 0.0168 POLY = 0.7, 0.01 /
    GAIN NN ALTAZ FREQ = 220000, 230050 DPFU = 1.0 POLY = 1.0, 0.5 /
    GAIN NN ALTAZ FREQ = 230050, 240000 DPFU = 2.0 POLY = 1.0, 0.25 /
    GAIN QQ ELEV DPFU = 9.0 POLY = 1.0 /

    TSYS AA INDEX = 'L1|R1', 'L2|R2' /
    63 00:00:00     2.5    3.5
    63 00:00:30     2.7    3.7
    63 01:00:00     9.9    9.9
    /
    TSYS MG INDEX = 'R1:2', 'L1:2' /
    62 23:59:59     200.0  220.0
    63 00:01.0      180.0  210.0
    /
    """
    built() = XRadio.Testing.processing_set(; antennas = ["AA", "MG", "NN", "ZZ"], nspw = 2)
    ifs = Dict("spw_0" => 1, "spw_1" => 2)
    parsed = read_antab(antab(text))

    @testset "matched to the Measurement Sets of a built processing set" begin
        ps = built()
        for (name, k) in (:synthetic_00 => 1, :synthetic_01 => 2)
            ms = ps[name]
            tsys = XRadio.system_temperatures(ms, parsed; ifs)
            # Every row of the file, on its own clock; the row a second before
            # midnight is the previous day of the same year, and the row an
            # hour later is outside the span and kept.
            @test lookup(tsys, XRadio.TimeSystemCal) == 1.614816e9 .+ [-1.0, 0.0, 30.0, 60.0, 3600.0]
            at(a, r) = collect(tsys[A(At(a)), R(At(r))])
            per_if = k == 1 ? [2.5, 2.7] : [3.5, 3.7]
            @test isequal(at("AA", "pol_0"), [NaN; per_if; NaN; 9.9])
            @test isequal(at("AA", "pol_1"), [NaN; per_if; NaN; 9.9])
            @test isequal(at("MG", "pol_0"), [200.0, NaN, NaN, 180.0, NaN])
            @test isequal(at("MG", "pol_1"), [220.0, NaN, NaN, 210.0, NaN])
            @test all(isnan, at("NN", "pol_0")) && all(isnan, at("ZZ", "pol_1"))
        end

        # DPFU is right then left; a GAIN record holds where its FREQ range
        # contains the window's reference frequency.
        low, high = XRadio.gaincurves(ps[:synthetic_00], parsed), XRadio.gaincurves(ps[:synthetic_01], parsed)
        @test collect(low[:sensitivity][A(At("MG"))]) == [0.0179, 0.0168]
        @test collect(low[:sensitivity][A(At("AA"))]) == [0.031, 0.031]
        @test collect(low[:sensitivity][A(At("NN"))]) == [1.0, 1.0]
        @test collect(high[:sensitivity][A(At("NN"))]) == [2.0, 2.0]
        @test all(isnan, high[:sensitivity][A(At("ZZ"))])
        @test XRadio.gain(low[:curve][A(At("MG")), R(At("pol_0"))], deg2rad(40)) ≈ 0.7 + 0.01 * 40
        @test XRadio.gain_variable(high[:curve][A(At("NN")), R(At("pol_0"))]) === :zenith_angle
        @test XRadio.gain(high[:curve][A(At("NN")), R(At("pol_0"))], deg2rad(40)) ≈ 1.0 + 0.25 * 40
    end

    @testset "one IF per channel" begin
        ps = XRadio.Testing.processing_set(; antennas = ["AA", "MG", "NN", "ZZ"], nchan = 2)
        ms = only(values(ps))
        tsys = XRadio.system_temperatures(ms, parsed; ifs = Dict("spw_0" => 1:2))
        @test lookup(tsys, XRadio.Frequency) == XRadio.frequencies(ms)
        at(a, r, c) = collect(tsys[A(At(a)), R(At(r)), XRadio.Frequency(c)])
        @test isequal(at("AA", "pol_0", 1), [NaN, 2.5, 2.7, NaN, 9.9])
        @test isequal(at("AA", "pol_1", 2), [NaN, 3.5, 3.7, NaN, 9.9])
        @test isequal(at("MG", "pol_0", 2), [200.0, NaN, NaN, 180.0, NaN])
        @test_throws "gives 3 IFs for spectral window `spw_0`, which has 2 channels" XRadio.system_temperatures(
            ms, parsed; ifs = Dict("spw_0" => 1:3)
        )
    end

    @testset "from the window's FITS-IDI band, across a new year" begin
        # The first sample is 2026-01-01T00:00:00, so the row 0.2 s before is
        # the last day of 2025.
        ps = XRadio.Testing.processing_set(;
            antennas = ["AA", "BB", "CC"], nspw = 2, integration_time = 1.0, start = DateTime(2026),
        )
        for (k, ms) in enumerate(values(ps))
            metadata(lookup(dims(ms, XRadio.Frequency)))[:fitsidi_band] = k
        end
        file = read_antab(
            antab(
                """
                GAIN AA ELEV DPFU = 0.5 POLY = 1.0 /
                GAIN BB ELEV DPFU = 0.25 POLY = 1.0 /
                TSYS AA INDEX = 'R1', 'L1', 'R2', 'L2' /
                365 23:59:59.8   11.0  12.0  21.0  22.0
                1 00:00:01       13.0  14.0  23.0  24.0
                /
                TSYS BB INDEX = 'R1:2', 'L1:2' /
                1 00:00:00.5     30.0  40.0
                /
                """
            )
        )
        first_band = XRadio.system_temperatures(ps[:synthetic_00], file)
        @test lookup(first_band, XRadio.TimeSystemCal) ≈ datetime2unix(DateTime(2026)) .+ [-0.2, 0.5, 1.0]
        @test isequal(collect(first_band[A(At("AA")), R(At("pol_0"))]), [11.0, NaN, 13.0])
        @test isequal(collect(first_band[A(At("BB")), R(At("pol_1"))]), [NaN, 40.0, NaN])
        @test all(isnan, first_band[A(At("CC"))])
        second_band = XRadio.system_temperatures(ps[:synthetic_01], file)
        @test isequal(collect(second_band[A(At("AA")), R(At("pol_1"))]), [22.0, NaN, 24.0])
        @test collect(XRadio.gaincurves(ps[:synthetic_01], file)[:sensitivity][A(At("BB"))]) == [0.25, 0.25]
    end

    @testset "what it refuses" begin
        ms = built()[:synthetic_01]
        @test_throws "does not record its FITS-IDI band" XRadio.system_temperatures(ms, parsed)
        @test_throws "gives no IF for spectral window `spw_1`" XRadio.system_temperatures(
            ms, parsed; ifs = Dict("spw_0" => 1)
        )
        @test_throws "gives system temperatures for IFs [1, 2], and spectral window `spw_1` is IFs [3]" XRadio.system_temperatures(
            ms, parsed; ifs = Dict("spw_1" => 3)
        )
        stranger = XRadio.Testing.processing_set(; antennas = ["X1", "X2"])[:synthetic_00]
        @test_throws "no antenna of spectral window `spw_0` (X1, X2) has any of those names" XRadio.system_temperatures(
            stranger, parsed; ifs
        )
        @test_throws "no antenna of spectral window `spw_0`" XRadio.gaincurves(stranger, parsed)
        linear = read_antab(antab("GAIN AA ELEV DPFU = 1.0 POLY = 1.0 /\nTSYS AA INDEX = 'X1:2' /\n63 00:00:00 1.0\n/\n"))
        @test_throws "gives polarization X, and the antenna's receptors are R, L" XRadio.system_temperatures(
            ms, linear; ifs
        )
        overlapping = read_antab(
            antab(
                "GAIN AA ELEV FREQ = 220000, 240000 DPFU = 1.0 POLY = 1.0 /\n" *
                    "GAIN AA ELEV DPFU = 2.0 POLY = 1.0 /\n"
            )
        )
        @test_throws "has 2 GAIN records for AA that hold at 230100.0 MHz" XRadio.gaincurves(ms, overlapping)
    end

    @testset "a priori calibration across a Measurement Set with no row of its own" begin
        # Antennas at the north pole, where a source's elevation is its
        # declination, and unit gain curves, so the SEFD is the system
        # temperature. AA has rows before and after the scan and none within;
        # MG has rows within.
        names = ["AA", "MG"]
        pole = [0.0 0.0; 0.0 0.0; 6356752.314245 6356752.314245]
        t0 = 1.614816e9
        function one_scan()
            ms = XRadio.Testing.measurement_set(;
                antennas = names, antenna_xds = XRadio.Testing.antenna(names; positions = pole),
                direction = (1.0, 0.5), times = t0 .+ [300.0, 330.0], frequencies = 2.3e11 .+ 2.0e6 .* (0:3),
            )
            DimensionalData.metadata(ms[:visibility])[:units] = "UNCALIB"
            return ms
        end
        file = read_antab(
            antab(
                """
                GAIN AA ELEV DPFU = 1.0 POLY = 1.0 /
                GAIN MG ELEV DPFU = 1.0 POLY = 1.0 /
                TSYS AA INDEX = 'R1|L1' /
                63 00:00:00   100.0
                63 00:10:00   160.0
                /
                TSYS MG INDEX = 'R1|L1' /
                63 00:05:00   400.0
                63 00:05:30   420.0
                /
                """
            )
        )
        one = Dict("spw_0" => 1)
        @test lookup(XRadio.system_temperatures(one_scan(), file; ifs = one), XRadio.TimeSystemCal) ==
            t0 .+ [0.0, 300.0, 330.0, 600.0]

        ms = apriori_calibrate!(one_scan(), file; ifs = one, tsys = LinearInTime(), quantization_efficiency = 1)
        V, F = parent(ms[:visibility]), parent(ms[:flag])
        aa = [100.0 + 60.0 * 300 / 600, 100.0 + 60.0 * 330 / 600]
        mg = [400.0, 420.0]
        for t in 1:2
            @test all(V[:, :, 1, t] .≈ sqrt(aa[t] * mg[t]))
        end
        @test !any(F[:, :, 1, :])

        flagged = apriori_calibrate!(one_scan(), file; ifs = one, quantization_efficiency = 1)
        @test all(parent(flagged[:flag])[:, :, 1, :])
        @test all(==(1), parent(flagged[:visibility])[:, :, 1, :])
    end
end
