# Input checks: γ > 1 at the kick point and in the kick coefficient
# (also Dual and TPS γ); equal input lengths, live particles and
# finite z in binning; CSRSettings and kick inputs.

@testset "Input checks" begin
  L3 = [0.2, 0.3, 0.2]
  c3 = zeros(4, 6)
  c3[:, 1] = [0.0, 4e-4, 1.1e-3, 2e-3]
  c3[:, 2] = [2e-3, 1.5e-3, 3e-3, 3e-3]
  c3[:, 6] = [0.0, 1e-3, -2e-3, 0.0]
  electron = Species("electron")

  @testset "γ > 1" begin
    geom = CSRGeometry(L3, [0.0, 1.5, 0.0], c3)
    for g in (1.0, NaN)
      @test_throws "gamma must be > 1" csr_kick_point(geom, 3, 0.1, g)
      @test_throws "gamma must be > 1" csr_kick_coef(electron, g,
          0.01)
      @test_throws "gamma must be > 1" csr_kick_coef(electron, g,
          0.01; bmad_compat = true)
    end
    # Dual gamma: the check uses the scalarized value
    @test_throws "gamma must be > 1" csr_kick_point(geom, 3, 0.1,
        ForwardDiff.Dual(1.0, 1.0))
    @test csr_kick_point(geom, 3, 0.1, 1.0001) isa NamedTuple
  end

  @testset "Binning inputs" begin
    z, q, alive = gaussian_line_bunch(1e-3, 1e-9, 400)
    params = CSRSettings(n_bin = 40)
    @test_throws ErrorException csr_bin_particles(zeros(5), ones(5),
        fill(true, 5), params)
    @test_throws "no live particles" csr_bin_particles(z, q,
        fill(false, length(z)), params)
    @test_throws "equal lengths" csr_bin_particles(z, q[1:end-1],
        alive, params)
    z2 = copy(z)
    z2[findfirst(alive)] = NaN
    @test_throws "non-finite" csr_bin_particles(z2, q, alive, params)
    z2[findfirst(alive)] = Inf
    @test_throws "non-finite" csr_bin_particles(z2, q, alive, params)
    z3 = copy(z)
    a3 = copy(alive)
    z3[1] = NaN
    a3[1] = false
    @test csr_bin_particles(z3, q, a3, params) isa CSR.CSRBins
  end

  @testset "CSRSettings" begin
    @test_throws ErrorException CSRSettings(n_bin = 5,
        particle_bin_span = 2)
    @test CSRSettings(n_bin = 6, particle_bin_span = 2).n_bin == 6
    @test_throws ErrorException CSRSettings(n_shield_images = -1)
    @test_throws ErrorException CSRSettings(n_shield_images = 2)
    @test_throws ErrorException CSRSettings(n_shield_images = 2,
        beam_chamber_height = -0.01)
    p = CSRSettings(n_shield_images = 2, beam_chamber_height = 0.01)
    @test p.n_shield_images == 2 && p.beam_chamber_height == 0.01
    @test CSRSettings().image_sum_order == 8
    @test_throws ErrorException CSRSettings(image_sum_order = -1)
    @test_throws ErrorException CSRSettings(image_sum_order = 61)
    # Without images the chamber height is ignored
    z, q, alive = gaussian_line_bunch(1e-3, 1e-9, 401)
    geom = CSRGeometry(circle_lattice(10.0, 0.1, 10)...)
    r1 = csr_kick!(zeros(401), z, q, alive, geom, 10, 0.1, 0.05, 1e3,
                   electron, CSRSettings(n_bin = 40))
    r2 = csr_kick!(zeros(401), z, q, alive, geom, 10, 0.1, 0.05, 1e3,
                   electron,
                   CSRSettings(n_bin = 40, beam_chamber_height = 0.01))
    @test r1.kick_per_meter == r2.kick_per_meter
    @test_throws MethodError CSRSettings(; ds_step = 0.02)
  end

  @testset "Kick inputs" begin
    geom = CSRGeometry([0.1], [0.1], zeros(2, 6))
    z, q, alive = gaussian_line_bunch(1e-3, 1e-9, 401)
    zz, qq, aa = gaussian_line_bunch(1e-3, 1e-9, 50)
    @test_throws "less than n_bin" csr_kick!(zeros(50), zz, qq, aa,
        geom, 1, 0.1, 0.05, 100.0, electron, CSRSettings(n_bin = 100))
    @test_throws "bmad_compat differ" csr_kick!(zeros(401), z, q,
        alive, geom, 1, 0.1, 0.05, 100.0, electron,
        CSRSettings(n_bin = 40, bmad_compat = true))
    @test_throws "ds must be > 0" csr_kick!(zeros(401), z, q, alive,
        geom, 1, 0.0, 0.05, 100.0, electron, CSRSettings(n_bin = 40))
  end

  # Keep last: Descriptor(...) changes GTPSA.desc_current.
  @testset "TPS cases" begin
    d = Descriptor(1, 1)
    x = @vars(d)
    geom = CSRGeometry(L3, [0.0, 1.5, 0.0], c3)
    @test_throws "gamma must be > 1" csr_kick_point(geom, 3, 0.1,
        1.0 + x[1])
    @test csr_kick_point(geom, 3, 0.1, 200.0 + x[1]) isa NamedTuple
  end
end
