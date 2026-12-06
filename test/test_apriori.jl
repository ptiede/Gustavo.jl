@testset "a-priori amplitude calibration" begin
    # Every antenna stands at the north pole, where a source's elevation is its
    # declination at all times, so the expected gains need no sidereal time.
    names = ["AA", "MG", "ZZ"]
    pole = [0.0 0.0 0.0; 0.0 0.0 0.0; 6356752.314245 6356752.314245 6356752.314245]
    dec = 0.5
    t0 = 1.614816e9                         # 2021-03-04T00:00:00, day 63
    function uncalibrated(; frequencies = 2.3e11 .+ 2.0e6 .* (0:7))
        ms = XRadio.Testing.measurement_set(;
            antennas = names, antenna_xds = XRadio.Testing.antenna(names; positions = pole),
            direction = (1.0, dec), times = t0 .+ [0.0, 30.0, 120.0, 150.0], frequencies,
        )
        # Two scans of two 30 s integrations, ninety seconds apart.
        ms[:scan_name] = DimArray(["1", "1", "2", "2"], dims(ms[:scan_name]); metadata = metadata(ms[:scan_name]))
        DimensionalData.metadata(ms[:visibility])[:units] = "UNCALIB"
        ax = DimensionalData.branches(ms)[:antenna]
        ax[:digitizer_levels] = DimArray([2, 4, 4], dims(ax, XRadio.AntennaName))
        return ms
    end
    # The row at 75 s is a slew between the scans.
    path = tempname()
    write(
        path, """
        GAIN AA ELEV DPFU = 0.1, 0.2 POLY = 1.0, 0.01 /
        GAIN MG ALTAZ DPFU = 0.5 POLY = 2.0 /
        TSYS AA INDEX = 'R1', 'L1' /
        63 00:00:00   100.0  200.0
        63 00:00:30   110.0  210.0
        63 00:01:15   1.0e6  1.0e6
        63 00:02:00   120.0  220.0
        63 00:02:30   130.0  230.0
        /
        TSYS MG INDEX = 'R1:1', 'L1:1' /
        63 00:00:00   50.0   60.0
        63 00:02:00   70.0   80.0
        /
        """
    )
    antab = read_antab(path)
    ifs = Dict("spw_0" => 1)
    from_antab!(ms; kw...) = apriori_calibrate!(ms, antab; ifs, kw...)

    gain_aa = 1.0 + 0.01 * rad2deg(dec)
    sefd_aa(p, scan) = (p == 1 ? (105.0, 125.0) : (205.0, 225.0))[scan] / ((p == 1 ? 0.1 : 0.2) * gain_aa)
    sefd_mg(p, scan) = (p == 1 ? (50.0, 70.0) : (60.0, 80.0))[scan] / (0.5 * 2.0)
    scan_of(t) = t <= 2 ? 1 : 2
    # AA samples 2 levels and MG 4.
    η_aa_mg = (2 / π) * 0.8825
    feeds = [(1, 1), (1, 2), (2, 1), (2, 2)]

    @testset "into janskys, per receptor and per scan" begin
        ms = uncalibrated()
        @test from_antab!(ms) === ms
        @test DimensionalData.metadata(ms[:visibility])[:units] == "Jy"
        V, W, F = parent(ms[:visibility]), parent(ms[:weight]), parent(ms[:flag])
        # Baseline 1 is AA–MG; the slew row never reaches a scan.
        for t in 1:4, (p, (fa, fb)) in pairs(feeds)
            s = sefd_aa(fa, scan_of(t)) * sefd_mg(fb, scan_of(t))
            @test all(V[p, :, 1, t] .≈ sqrt(s) / η_aa_mg)
            @test all(W[p, :, 1, t] .≈ η_aa_mg^2 / s)
            @test !any(F[p, :, 1, t])
        end
        # ZZ has no system temperature: flagged, and left as it was.
        @test all(F[:, :, 2:3, :])
        @test all(==(1), V[:, :, 2:3, :]) && all(==(1), W[:, :, 2:3, :])

        @test_throws "already in Jy" from_antab!(ms)
        @test_throws "already in Jy" apriori_calibrate!(ms)
    end

    @testset "placing the system temperatures" begin
        rows = [0.0, 30.0, 75.0, 120.0, 150.0]
        values = [100.0, NaN, 1.0e6, 120.0, 130.0]
        times = [0.0, 30.0, 120.0, 150.0]
        scans = ["1", "1", "2", "2"]
        place(rule) = Gustavo.place_tsys(rule, rows, values, times, scans, 15.0)
        @test place(ScanMean()) == [100.0, 100.0, 125.0, 125.0]
        @test place(NearestInTime()) == [100.0, 100.0, 120.0, 130.0]
        # Interpolation does cross the slew row, which is what `ScanMean` avoids.
        @test place(LinearInTime()) ≈ [100.0, 100.0 + 30 / 75 * (1.0e6 - 100.0), 120.0, 130.0]
        @test isnan(only(Gustavo.place_tsys(LinearInTime(), rows, values, [200.0], ["3"], 15.0)))
        @test isnan(only(Gustavo.place_tsys(ScanMean(), rows, values, [200.0], ["3"], 15.0)))

        ms = from_antab!(uncalibrated(); tsys = NearestInTime())
        @test parent(ms[:visibility])[1, 1, 1, 1] ≈ sqrt(100.0 / (0.1 * gain_aa) * sefd_mg(1, 1)) / η_aa_mg
    end

    @testset "placeholders and non-positive values count as unmeasured" begin
        screened_path = tempname()
        write(
            screened_path, """
            GAIN AA ELEV DPFU = 0.1, 0.2 POLY = 1.0, 0.01 /
            GAIN MG ALTAZ DPFU = 0.5 POLY = 2.0 /
            TSYS AA INDEX = 'R1', 'L1' /
            63 00:00:00   100.0  200.0
            63 00:00:30   999.0  -5.0
            63 00:02:00   2.0e4  2.0e4
            /
            TSYS MG INDEX = 'R1:1', 'L1:1' /
            63 00:00:00   50.0   60.0
            63 00:02:00   70.0   80.0
            /
            """
        )
        screened = read_antab(screened_path)
        ms = apriori_calibrate!(uncalibrated(), screened; ifs)
        V, F = parent(ms[:visibility]), parent(ms[:flag])
        # The placeholder and the negative row leave the first scan's mean alone.
        @test V[1, 1, 1, 1] ≈ sqrt(100.0 / (0.1 * gain_aa) * sefd_mg(1, 1)) / η_aa_mg
        @test V[4, 1, 1, 2] ≈ sqrt(200.0 / (0.2 * gain_aa) * sefd_mg(2, 1)) / η_aa_mg
        # A large value is a measurement: it sets the second scan's scale.
        @test V[1, 1, 1, 3] ≈ sqrt(2.0e4 / (0.1 * gain_aa) * sefd_mg(1, 2)) / η_aa_mg
        @test !any(F[:, :, 1, 3:4])
        # The temperatures read back are what the file said.
        @test 999.0 in XRadio.system_temperatures(ms, screened; ifs)
    end

    @testset "below the elevation limit" begin
        ms = from_antab!(uncalibrated(); min_elevation = dec + 0.01)
        @test all(parent(ms[:flag]))
        @test all(==(1), parent(ms[:visibility]))
    end

    # Temperatures on the calibration clock beside antenna temperatures, and
    # curves in elevation, one per band, as fitsidi2msv4 writes them.
    tsys = fill(NaN, 2, 2, 3)
    tsys[:, :, 1] = [100.0 120.0; 200.0 220.0]
    tsys[:, :, 2] = [50.0 70.0; 60.0 80.0]
    function recorded(; curves = true)
        ms = uncalibrated()
        ax = DimensionalData.branches(ms)[:antenna]
        roster = (;
            antenna_name = names, station_name = names, receptor_label = ["pol_0", "pol_1"],
            polarization_type = [r for r in ("R", "L"), _ in 1:3],
        )
        ms[:system_calibration] = XRadio.subdataset(
            :system_calibration; roster..., time_system_cal = t0 .+ [10.0, 130.0],
            tsys, tant = tsys ./ 4,
        )
        curves || return ms
        coefficients = zeros(2, 2, 3)
        coefficients[:, :, 1] .= [1.0 0.01; 1.0 0.01]
        coefficients[:, 1, 2] .= 2.0
        ms[:gain_curve] = XRadio.subdataset(
            :gain_curve; roster..., mount = collect(ax[:mount]), telescope_name = collect(ax[:telescope_name]),
            poly_term = [0, 1], gain_curve_type = fill("POWER(EL)", 3), gain_curve = coefficients,
            gain_curve_sensitivity = [0.1 0.5 NaN; 0.2 0.5 NaN], gain_curve_interval = fill(150.0, 3),
            metadata = (; measured_date = "1858-11-17T00:00:00.000"),
        )
        return ms
    end

    @testset "from datasets laid out as fitsidi2msv4 writes them" begin
        ms = recorded()
        @test isempty(XRadio.check(ms))
        apriori_calibrate!(ms)
        V = parent(ms[:visibility])
        for t in 1:4, (p, (fa, fb)) in pairs(feeds)
            aa = tsys[fa, scan_of(t), 1] / ((fa == 1 ? 0.1 : 0.2) * gain_aa)
            mg = tsys[fb, scan_of(t), 2] / (0.5 * 2.0)
            @test all(V[p, :, 1, t] .≈ sqrt(aa * mg) / η_aa_mg)
        end
    end

    @testset "quantization efficiency" begin
        tabulated = from_antab!(uncalibrated())
        function unrecorded()
            ms = uncalibrated()
            delete!(DimensionalData.branches(ms)[:antenna], :digitizer_levels)
            return ms
        end
        A = XRadio.AntennaName

        per_antenna = Dict("AA" => 2 / π, "MG" => 0.8825, :ZZ => 0.5, "XX" => 0.7)
        given = from_antab!(unrecorded(); quantization_efficiency = per_antenna)
        @test parent(given[:visibility]) ≈ parent(tabulated[:visibility])
        @test parent(given[:weight]) ≈ parent(tabulated[:weight])

        unit = from_antab!(unrecorded(); quantization_efficiency = 1)
        V, W = parent(tabulated[:visibility]), parent(tabulated[:weight])
        @test V[:, :, 1, :] ≈ parent(unit[:visibility])[:, :, 1, :] ./ η_aa_mg
        @test W[:, :, 1, :] ≈ parent(unit[:weight])[:, :, 1, :] .* η_aa_mg^2
        uniform = from_antab!(unrecorded(); quantization_efficiency = 0.5)
        @test parent(uniform[:visibility])[:, :, 1, :] ≈ parent(unit[:visibility])[:, :, 1, :] ./ 0.25

        @test_throws "no value for antenna ZZ" from_antab!(
            unrecorded(); quantization_efficiency = Dict("AA" => 2 / π, "MG" => 0.8825)
        )
        @test_throws "tabulated quantization efficiency for every antenna; `quantization_efficiency` cannot also be given" from_antab!(uncalibrated(); quantization_efficiency = 2 / π)
        @test_throws "pass `quantization_efficiency` (e.g. `2/π` for 2-level sampling)" from_antab!(unrecorded())
        # An untabulated level count: the keyword supplies that antenna's η, and
        # only that antenna's.
        function eight()
            ms = uncalibrated()
            DimensionalData.branches(ms)[:antenna][:digitizer_levels][A(At("MG"))] = 8
            return ms
        end
        @test_throws "antennas MG have 8 digitizer levels, for which no quantization efficiency is tabulated" from_antab!(eight())
        filled = from_antab!(eight(); quantization_efficiency = Dict("MG" => 0.8825))
        @test parent(filled[:visibility]) ≈ parent(tabulated[:visibility])
        scalar = from_antab!(eight(); quantization_efficiency = 0.8825)
        @test parent(scalar[:visibility]) ≈ parent(tabulated[:visibility])
        @test_throws "gives antennas AA, whose `digitizer_levels` fix it" from_antab!(
            eight(); quantization_efficiency = Dict("AA" => 2 / π, "MG" => 0.8825)
        )
    end

    @testset "allocates within a small multiple of the data" begin
        wide() = uncalibrated(; frequencies = 2.3e11 .+ 2.0e6 .* (0:511))
        from_antab!(wide())
        ms = wide()
        bytes = @allocated from_antab!(ms)
        @test bytes < 4 * _layer_bytes(ms)
    end

    @testset "what it refuses" begin
        @test_throws "records no system temperatures; `apriori_calibrate!(ms, read_antab(path))`" apriori_calibrate!(uncalibrated())
        @test_throws "records no gain curves" apriori_calibrate!(recorded(; curves = false))

        written(text) = (p = tempname(); write(p, text); p)
        gains_only = read_antab(written("GAIN AA ELEV DPFU = 0.1 POLY = 1.0 /\n"))
        @test_throws "has no TSYS block with a system temperature" apriori_calibrate!(uncalibrated(), gains_only; ifs)
        others = read_antab(
            written(
                "GAIN AA ELEV DPFU = 0.1 POLY = 1.0 /\nGAIN QQ ELEV DPFU = 0.1 POLY = 1.0 /\n" *
                    "TSYS QQ INDEX = 'R1|L1' /\n63 00:00:00 100.0\n/\n"
            )
        )
        @test_throws "gives no system temperature for an antenna of spectral window `spw_0`" apriori_calibrate!(
            uncalibrated(), others; ifs
        )
        elsewhere = read_antab(
            written(
                "GAIN AA ELEV FREQ = 86000, 87000 DPFU = 0.1 POLY = 1.0 /\n" *
                    "TSYS AA INDEX = 'R1|L1' /\n63 00:00:00 100.0\n/\n"
            )
        )
        @test_throws "gives no gain curve for an antenna of spectral window `spw_0`" apriori_calibrate!(
            uncalibrated(), elsewhere; ifs
        )
    end
end
