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

    # Launch csr_pz_kick!: SIMD == non-SIMD, 0 allocs, JET clean
    b_simd = deepcopy(b)
    b_nosimd = deepcopy(b)
    kc = make_kernel_call(BeamTracking.csr_pz_kick!, (table,))
    BeamTracking.launch!(b_simd.coords, kc; use_explicit_SIMD = true)
    BeamTracking.launch!(b_nosimd.coords, kc;
                         use_explicit_SIMD = false)
    @test isequal(b_simd.coords.v, b_nosimd.coords.v)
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
