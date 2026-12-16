# Standalone CSR solver (Layer 1) and tracking layer (Layer 2)
# tests, including a subprocess check with Beamlines not loaded.

@testset "Standalone CSR" begin
  e_sp = Species("electron")
  p_sp = Species("proton")
  D = ForwardDiff.Dual

  @testset "csr_scalar and scalar_array" begin
    d1 = D{:a}(1.25, 0.5)
    d2 = D{:o}(D{:i}(1.25, 0.5), D{:i}(0.25, -0.1))
    desc = Descriptor(2, 2)
    Δ = @vars(desc)
    tp = 1.25 + 0.3 * Δ[1] - 0.1 * Δ[2]^2

    @test (@inferred BeamTracking.csr_scalar(1.25)) === 1.25
    @test (@inferred BeamTracking.csr_scalar(1.25f0)) === 1.25f0
    @test (@inferred BeamTracking.csr_scalar(3)) === 3
    @test (@inferred BeamTracking.csr_scalar(3 // 4)) === 3 // 4
    @test (@inferred BeamTracking.csr_scalar(d1)) === 1.25
    @test (@inferred BeamTracking.csr_scalar(d2)) === 1.25
    @test (@inferred BeamTracking.csr_scalar(tp)) === 1.25

    vf = [1.0, 2.0, 3.0]
    svf = SVector(1.0, 2.0)
    subf = view(vf, 2:3)
    @test (@inferred BeamTracking.scalar_array(vf)) === vf
    @test (@inferred BeamTracking.scalar_array(svf)) === svf
    @test (@inferred BeamTracking.scalar_array(subf)) === subf

    vd = [d1, D{:a}(2.5, 0.2)]
    @test (@inferred BeamTracking.scalar_array(vd)) == [1.25, 2.5]
    @test (@inferred BeamTracking.scalar_array(view(vd, 1:1))) ==
          [1.25]
    vnd = [d2, D{:o}(D{:i}(2.5, 0.2), D{:i}(0.0, 0.0))]
    @test (@inferred BeamTracking.scalar_array(vnd)) == [1.25, 2.5]
    svd = SVector(d1, D{:a}(2.5, 0.2))
    @test (@inferred BeamTracking.scalar_array(svd)) ===
          SVector(1.25, 2.5)
    vt = [tp, 2.0 + Δ[1]]
    @test (@inferred BeamTracking.scalar_array(vt)) == [1.25, 2.0]
    @test (@inferred BeamTracking.scalar_array([1, 2])) == [1, 2]

    geom = CSRGeometry([0.4, 0.8], [0.0, 0.1], zeros(3, 6))
    @test (@inferred BeamTracking.csr_scalar(geom)) === geom
    @test (@inferred Beamlines.scalarize(geom)) === geom
    e_info = geom.ele[2]
    @test (@inferred BeamTracking.csr_scalar(e_info)) isa
          CSRElementInfo{Float64}
    @test (@inferred Beamlines.scalarize(e_info)) isa
          CSRElementInfo{Float64}

    # Dual CSRElementInfo & CSRGeometry scalarize to Float64
    f0 = (; r = SVector(d1, d1, d1), theta = d1, s = d1)
    ed = CSRElementInfo(d1, d1, f0, f0, f0, f0, d1, d1,
                        SVector(d1, d1, d1, d1), d1)
    es = @inferred BeamTracking.csr_scalar(ed)
    @test es isa CSRElementInfo{Float64}
    @test es.L === 1.25 && es.ref_floor0.r === SVector(1.25, 1.25,
                                                       1.25)
    gd = CSRGeometry(f0, [ed], false,
                     BeamTracking.csr_segments([ed]))
    gs = @inferred BeamTracking.csr_scalar(gd)
    @test gs isa CSRGeometry{Float64}
    @test gs.start.r === SVector(1.25, 1.25, 1.25)
    @test (@inferred Beamlines.scalarize(gd)) isa CSRGeometry{Float64}
  end

  @testset "R_to_gamma" begin
    for sp in (e_sp, p_sp), sgn in (-1, 1), T in (Float64, Float32)
      R = T(sgn * 0.5)
      g = @inferred BeamTracking.R_to_gamma(sp, R)
      @test g === Beamlines.R_to_E(sp, R) / massof(sp)
      @test g > 1
    end
  end

  @testset "Layer 2 tracking helpers and csr_pz_kick!" begin
    L = [0.4, 0.8, 0.4]
    g = [0.0, 0.1, 0.0]
    ref_exit = planar_survey(L, g)
    centroid = zeros(4, 6)
    np = 200
    v0 = zeros(np, 6)
    v0[:, BeamTracking.ZI] .= 1e-3 .* sin.(1:np) .* cos.(0.31 .*
                                                         (1:np))
    v0[:, BeamTracking.PZI] .= 1e-4 .* cos.(1:np)
    b = Bunch(copy(v0), nothing, fill(1e5, np); species = e_sp,
              p_over_q_ref = -0.5)

    rec = Any[]
    S_rec = CSRSettings(; n_bin = 24, record = rec)
    @test_throws ErrorException BeamTracking.csr_init_state(
      S_rec, b, L, g, ref_exit)
    st = BeamTracking.csr_init_state(S_rec, b, L, g, ref_exit,
                                     centroid)
    @test st.first_bend == 2
    @test st.geom isa CSRGeometry
    @test st.replay_ix === nothing

    cb, c0 = BeamTracking.csr_centroid_start(S_rec, b)
    @test size(cb.coords.v) == (1, 6)
    @test vec(cb.coords.v) == c0

    boom = () -> error("should not run")
    @test (@inferred BeamTracking.csr_should_kick(
      st, 2, 1, 1, 0.0, boom)) === false
    @test (@inferred BeamTracking.csr_should_kick(
      st, 2, 1, 1, D{:a}(0.0, 1.0), boom)) === false
    @test (@inferred BeamTracking.csr_should_kick(
      st, 1, 1, 1, 0.4, boom)) === false
    @test (@inferred BeamTracking.csr_should_kick(
      st, 2, 1, 1, 0.8, false)) === false
    @test (@inferred BeamTracking.csr_should_kick(
      st, 2, 1, 1, 0.8, () -> false)) === false
    @test (@inferred BeamTracking.csr_should_kick(
      st, 2, 1, 1, 0.8)) === true
    @test (@inferred BeamTracking.csr_should_kick(
      Ref(st), 3, 1, 1, 0.4, () -> true)) === true

    # Compute slice kick table (s0 = 0.4 inside bend -> nonzero kick)
    c = (; st, ix = 2, k = 2, n_slices = 2)
    table = BeamTracking.csr_table(b, c, 0.4, 0.4)
    @test length(rec) == 1

    # Replay policy: hit, miss, n_slices mismatch error
    S_rep = CSRSettings(; n_bin = 24, replay = rec)
    st_rep = BeamTracking.csr_init_state(S_rep, b, L, g, ref_exit)
    @test st_rep.geom === nothing
    @test (@inferred BeamTracking.csr_should_kick(
      st_rep, 2, 2, 2, 0.4)) === true
    @test (@inferred BeamTracking.csr_should_kick(
      st_rep, 2, 1, 2, 0.4)) === false
    @test_throws ErrorException BeamTracking.csr_should_kick(
      st_rep, 2, 2, 3, 0.4)

    # Launch csr_pz_kick!: SIMD == non-SIMD == explicit linear interp
    # (truncation toward zero, lost particles untouched), 0 allocs, JET
    zc, kick_v, dz = table
    pz_ref = copy(v0[:, BeamTracking.PZI])
    b_simd = deepcopy(b)
    b_simd.coords.state[[3, 50, 117]] .= STATE_LOST
    for i in findall(b_simd.coords.state .== STATE_ALIVE)
      zv = v0[i, BeamTracking.ZI]
      i0 = trunc(Int, (zv - zc[1]) / dz) + 1
      r1 = (zv - zc[i0]) / dz
      pz_ref[i] += (1 - r1) * kick_v[i0] + r1 * kick_v[i0+1]
    end
    b_nosimd = deepcopy(b_simd)
    kc = make_kernel_call(BeamTracking.csr_pz_kick!, (table,))
    BeamTracking.launch!(b_simd.coords, kc; use_explicit_SIMD = true)
    BeamTracking.launch!(b_nosimd.coords, kc;
                         use_explicit_SIMD = false)
    @test isequal(b_simd.coords.v, b_nosimd.coords.v)
    @test b_simd.coords.v[:, BeamTracking.PZI] == pz_ref
    @test any(b_simd.coords.v[:, BeamTracking.PZI] .!=
              v0[:, BeamTracking.PZI])

    coords_b = b_simd.coords
    @test (@ballocated BeamTracking.launch!(
      $coords_b, $kc; use_explicit_SIMD = true)) == 0
    @test (@ballocated BeamTracking.launch!(
      $coords_b, $kc; use_explicit_SIMD = false)) == 0
    @test_opt target_modules = (BeamTracking,) BeamTracking.launch!(
      b_simd.coords, kc; use_explicit_SIMD = true)
  end

  @testset "Geometry edge cases, isbits, inference, and eval cap" begin
    # isbits GPU-readiness and work-struct field-type preservation
    for T in (Float64, Float32)
      @test isbitstype(typeof(CSR.csr_kick1(T)))
      gT = CSRGeometry(T[0.2, 0.3, 0.2], T[0.0, 1.5, 0.0],
                       zeros(T, 4, 6))
      @test isbitstype(typeof(csr_kick_point(gT, 2, T(0.1), T(200))))
      @test isbitstype(CSRElementInfo{T})
    end
    k = CSR.csr_kick1(Float64; ix_ele_source = 3, dz_particles = 1e-3)
    k2 = convert(typeof(k), merge(k, (; L = 2, ix_ele_source = 1)))
    @test k2.L === 2.0 && k2.ix_ele_source == 1 &&
          k2.dz_particles == 1e-3 && k.L == 0

    # Zero-length element L_chord == 0
    c0 = zeros(4, 6)
    c0[:, 1] .= [1e-4, 2e-4, 2e-4, 3e-4]
    g0 = CSRGeometry([0.3, 0.0, 0.3], [1.0, 0.0, 1.0], c0)
    @test g0.ele[2].L_chord == 0

    # > pi arc CSRSegments fallback & backstep n_back check
    big = CSRGeometry(circle_lattice(10.0, 0.1, 350)...)
    dr = big.ele[end].floor1.r - big.ele[1].floor0.r
    th = atan(dr[1], dr[3])
    @test !first(CSR.segment_excess(big.seg, 1, 350, th))
    @test CSR.middle_excess(0.0, big, 1:350, th) ===
          CSR.middle_excess_loop(0.0, big, 1:350, th)
    arc = CSRGeometry(circle_lattice(10.0, 0.1, 80)...)
    sg = arc.seg
    nb = copy(sg.n_back); nb[31:end] .+= 1
    sgb = CSRSegments(sg.seg, sg.start, sg.theta_ref, sg.phi_max,
                      sg.sums, nb)
    @test !first(CSR.segment_excess(sgb, 20, 40, 0.3))
    @test first(CSR.segment_excess(sgb, 31, 40, 0.3))

    # @inferred on public entry points (Float64, Float32 scalars, Dual)
    L3 = [0.2, 0.3, 0.2]; g3 = [0.0, 1.5, 0.0]
    c3 = zeros(4, 6)
    c3[:, 1] = [0.0, 4e-4, 1.1e-3, 2e-3]
    c3[:, 2] = [2e-3, 1.5e-3, 3e-3, 3e-3]
    z, q, alive = gaussian_line_bunch(1e-3, 1e-9, 200)
    p = CSRSettings(; n_bin = 20)
    dd(x) = D{:a}(x, 1.0)
    for (f32, fd) in ((identity, identity), (Float32, identity),
                      (identity, dd))
      g = @inferred CSRGeometry(fd.(L3), fd.(g3), fd.(c3))
      kp = @inferred csr_kick_point(g, 3, f32(fd(0.1)), f32(fd(200));
                                    kick_factor = f32(fd(0.5)))
      kpi = @inferred csr_kick_point(g, 3, f32(fd(0.1)),
                                     f32(fd(200));
                                     y_source = f32(fd(0.01)))
      @inferred csr_wake_table(g, kp, f32(1e-4), 20)
      @inferred csr_image_table(g, kpi, f32(1e-4), 20;
                                bin_integrate = true)
      bk = @inferred csr_binned_kick(fd.(z), fd.(q), alive, g, 2,
                                     f32(fd(0.1)), f32(fd(0.17)),
                                     f32(fd(200.0)), e_sp, p;
                                     kick_factor = f32(fd(0.5)))
      @inferred csr_step_result(bk)
    end

    # Round-off-level first-bin quadgk evaluation cap allocation guard
    c6 = zeros(6, 6)
    c6[:, 1] = 1e-4 .- 1e-5 .* [0.0, 1.0, 1.5, 3.5, 4.0, 5.0]
    c6[:, 2] .= -1e-5
    g6 = CSRGeometry([1.0, 0.5, 2.0, 0.5, 1.0],
                     [0.0, 0.1, 0.0, -0.1, 0.0], c6)
    function bin1(ix, s)
      kp = csr_kick_point(g6, ix, s, 300.0)
      f() = csr_wake_table(g6, kp, 8.3e-5, 1; n_block = 1)[2][1]
      v = f()
      return v, @allocated(f())
    end
    real_kicks = [bin1(ix, s) for (ix, s) in ((3, 0.2), (4, 0.2),
                                              (5, 0.1))]
    top = maximum(abs ∘ first, real_kicks)
    v, bytes = bin1(2, 0.0)
    @test abs(v) < 1e-12 * top
    @test bytes < 5 * maximum(last, real_kicks)
  end

  @testset "Subprocess isolation (no Beamlines)" begin
    script = """
    using BeamTracking, AtomicAndPhysicalConstants, ForwardDiff, GTPSA
    @assert Base.get_extension(BeamTracking,
      :BeamTrackingBeamlinesExt) === nothing
    @assert !isdefined(Main, :Beamlines)
    D = ForwardDiff.Dual
    desc = Descriptor(1, 1)
    Δ = @vars(desc)
    sp = Species("electron")
    L = [0.4, 0.8, 0.4]; g = [0.0, 0.1, 0.0]
    surv = planar_survey(L, g)
    @assert length(surv) == 3
    centroid = zeros(4, 6)
    geom = CSRGeometry(L, g, centroid)
    np = 100
    z = 1e-3 .* sin.(1:np) .* cos.(0.31 .* (1:np))
    q = fill(1e-9 / np, np)
    alive = collect(trues(np))
    S = CSRSettings(; n_bin = 20)
    Si = CSRSettings(; n_bin = 20, n_shield_images = 1,
                     beam_chamber_height = 0.02)
    bins = csr_bin_particles(z, q, alive, S)
    kp = csr_kick_point(geom, 2, 0.4, 1000.0)
    wt = csr_wake_table(geom, kp, bins.dz, S.n_bin)
    kpi = csr_kick_point(geom, 2, 0.4, 1000.0; y_source = 0.02)
    it = csr_image_table(geom, kpi, bins.dz, S.n_bin)
    coef = csr_kick_coef(sp, 1000.0, 0.4)
    r64 = csr_binned_kick(z, q, alive, geom, 2, 0.4, 0.4, 1000.0,
                          sp, Si)
    sr = csr_step_result(r64)
    @assert length(sr.kick_per_meter) == 20 && coef > 0
    @assert length(wt[1]) == 20 && length(it[1]) == 41

    # Nested Dual and TPS inputs give bitwise equal kick
    nd(x) = D{:o}(D{:i}(x, 1.0), D{:i}(0.5, 0.0))
    rd = csr_binned_kick(nd.(z), nd.(q), alive,
      CSRGeometry(nd.(L), nd.(g), nd.(centroid)), 2, nd(0.4),
      nd(0.4), nd(1000.0), sp, Si)
    rt = csr_binned_kick(z .+ Δ[1], q .+ Δ[1], alive,
      CSRGeometry(L .+ Δ[1], g .+ Δ[1], centroid .+ Δ[1]), 2,
      0.4 + Δ[1], 0.4 + Δ[1], 1000.0 + Δ[1], sp, Si)
    @assert isequal(rd.kick, r64.kick)
    @assert isequal(rt.kick, r64.kick)

    # Layer 2 without Beamlines
    v = zeros(np, 6); v[:, BeamTracking.ZI] .= z
    b = Bunch(v, nothing, fill(1e5, np); species = sp,
              p_over_q_ref = -0.5)
    st = BeamTracking.csr_init_state(S, b, L, g, surv, centroid)
    @assert BeamTracking.csr_should_kick(st, 2, 2, 2, 0.4)
    @assert !BeamTracking.csr_should_kick(st, 1, 1, 1, 0.4,
      () -> error("should not run"))
    tab = BeamTracking.csr_table(b, (; st, ix = 2, k = 2,
                                     n_slices = 2), 0.4, 0.4)
    kc = BeamTracking.make_kernel_call(BeamTracking.csr_pz_kick!,
                                       (tab,))
    BeamTracking.launch!(b.coords, kc; use_explicit_SIMD = true)
    @assert any(b.coords.v[:, BeamTracking.PZI] .!= 0.0)
    """
    sep = Sys.iswindows() ? ";" : ":"
    cmd = addenv(`$(Base.julia_cmd()) --startup-file=no
                  --project=$(Base.active_project()) -e $script`,
                 "JULIA_LOAD_PATH" => join(LOAD_PATH, sep))
    @test success(pipeline(cmd; stdout, stderr))
  end
end
