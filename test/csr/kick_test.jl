@testset "CSR kick" begin
  electron = Species("electron")
  sigma = 1e-3; Q = 1e-9
  z, q, alive = gaussian_line_bunch(sigma, Q, 20001)

  @testset "csr_kick_coef" begin
    # Electrons: ds * r_e / (e β² γ); Bmad (compat) ds * r_e / (e
    # γ)
    gamma = 100.0
    beta2 = 1 - 1 / gamma^2
    @test csr_kick_coef(electron, gamma,
                        0.01) ≈ 0.01 * R_ELECTRON / (E_CHARGE *
                            beta2 * gamma)
    @test csr_kick_coef(electron, gamma, 0.01;
                        bmad_compat = true) ≈ 0.01 * R_ELECTRON /
                            (E_CHARGE * gamma)
    @test csr_kick_coef(Species("positron"), gamma,
                        0.01) == csr_kick_coef(electron, gamma, 0.01)
    # Same field, same γ: Δpz ∝ 1/m. Bmad's has an extra
    # 1/rel_mass.
    proton = Species("proton")
    rel_mass = massof(proton) / massof(electron)
    @test csr_kick_coef(proton, gamma,
                        0.01) ≈ csr_kick_coef(electron, gamma,
                            0.01) / rel_mass rtol = 1e-14
    @test csr_kick_coef(proton, gamma, 0.01; bmad_compat = true) ≈
          csr_kick_coef(proton, gamma,
                        0.01) * beta2 / rel_mass rtol = 1e-14
    @test_throws ErrorException csr_kick_coef(Species("neutron"),
        100.0, 0.01)
  end

  @testset "Steady state in a long bend" begin
    # ρ = 10 m, 80 bends of 0.1 m. Overtaking length for 6σ is
    # (24ρ²·6σ)^(1/3) ≈ 2.4 m < 8 m, so the kick at the end is
    # in the steady-state regime. γ = 1e4 makes 1/γ² terms
    # negligible.
    rho = 10.0; L_ele = 0.1; n_ele = 80; gamma = 1e4
    params = CSRSettings(n_bin = 200, particle_bin_span = 2)
    ds_kick = L_ele
    geom = CSRGeometry(circle_lattice(rho, L_ele, n_ele)...)
    pz = zeros(length(z))
    res = csr_kick!(pz, z, q, alive, geom, n_ele, ds_kick, L_ele / 2,
                    gamma, electron, params)

    N = Q / E_CHARGE
    dl(x) = dgaussian(x, sigma)
    expected(x) = steady_state_dpz_ds(x, dl, rho, N, gamma;
                                      u_max = (12sigma)^(2/3))
    core = findall(x -> abs(x) <= 2sigma, res.z_center)
    W = expected.(res.z_center[core])
    scale = maximum(abs, W)
    err = maximum(abs.(res.kick_per_meter[core] .- W)) / scale
    @test err < 2e-2

    # Kick applied to particles = interpolated bin kick × step length
    ds = L_ele * geom.ele[n_ele].L_chord / L_ele
    i_mid = (length(z) + 1) ÷ 2
    @test pz[i_mid] ≈ expected(0.0) * ds rtol = 2e-2

    # Charge per meter integrates to the bunch charge
    @test sum(res.charge_per_meter) * (res.z_center[2] -
                                       res.z_center[
        1]) ≈ Q rtol = 1e-10

    # Qualitative: tail and core lose energy, head gains
    @test res.kick_per_meter[core[1]] < 0
    @test maximum(res.kick_per_meter) > 0

    # bmad_compat: same geometry (c3 = 0 on axis) but Bmad's first-bin
    # approximation
    pz2 = zeros(length(z))
    params_c = CSRSettings(n_bin = 200, particle_bin_span = 2,
                         bmad_compat = true)
    geom_c = CSRGeometry(circle_lattice(rho, L_ele, n_ele)...;
                         bmad_compat = true)
    res2 = csr_kick!(pz2, z, q, alive, geom_c, n_ele, ds_kick,
                     L_ele / 2, gamma, electron, params_c)
    # Differs by the source fields at zbrent's last evaluation vs. the
    # root (tolerance 1e-8 m) and by the small-angle path excess
    # (Ls²/(80ρ²) relative, ~7e-4 at the longest lags here)
    @test res2.I_csr_per_meter ≈ res.I_csr_per_meter rtol = 1e-3
    err_c = maximum(abs.(res2.kick_per_meter[core] .- W)) / scale
    @test err_c > err

    # Every bin by quadrature (default) vs first bin only
    res_a = csr_kick!(zeros(length(z)), z, q, alive, geom, n_ele,
                      ds_kick, L_ele / 2, gamma, electron,
                      CSRSettings(n_bin = 200, particle_bin_span = 2,
                                all_bin_quadrature = false))
    err_a = maximum(abs.(res_a.kick_per_meter[core] .- W)) / scale
    @test err < err_a
    @test res_a.I_csr_per_meter == res.I_csr_per_meter

    # Half kick at element ends
    pz3 = zeros(length(z))
    csr_kick!(pz3, z, q, alive, geom, n_ele, ds_kick, L_ele / 2,
              gamma, electron, params; kick_factor = 0.5)
    @test pz3 ≈ pz / 2 rtol = 1e-12

    # all_bin_quadrature = false: trapezoid for bins >= 2
    kp = CSR.csr_kick_point(geom, n_ele, L_ele / 2, gamma)
    I_csr, I_int, _ = CSR.csr_wake_table(geom, kp, 1e-4, 40;
                                         all_bin_quadrature = false)
    @test I_int[2:end] ==
          (I_csr[2:end] .+ I_csr[1:end-1]) .* 1e-4 ./ 2
    # bmad_compat ignores all_bin_quadrature (Bmad: trapezoid)
    kc(ab) = csr_kick!(zeros(length(z)), z, q, alive, geom_c, n_ele,
                       ds_kick, L_ele / 2, gamma, electron,
                       CSRSettings(n_bin = 40, all_bin_quadrature = ab,
                                   bmad_compat = true)).kick_per_meter
    @test kc(true) ≈ kc(false) rtol = 1e-12

  end

  @testset "Straight drift: no CSR" begin
    gamma = 100.0
    params = CSRSettings(n_bin = 100, particle_bin_span = 2)
    geom = CSRGeometry(fill(0.5, 20), zeros(20), zeros(21, 6))
    pz = zeros(length(z))
    res = csr_kick!(pz, z, q, alive, geom, 20, 0.5, 0.25, gamma,
                    electron, params)
    # Compare with the bend kick scale for the same bunch and step
    N = Q / E_CHARGE
    bend_scale = abs(steady_state_dpz_ds(0.0, x -> dgaussian(x,
        sigma), 10.0, N, gamma; u_max = (12sigma)^(2/3)))
    @test maximum(abs, res.kick_per_meter) < 1e-6 * bend_scale
  end
end
