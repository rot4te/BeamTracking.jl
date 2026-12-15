# Beamlines.scalarize of the CSR solver types (csr_scalar in
# BeamTracking, src/csr/scalar.jl)
Beamlines.scalarize(e::CSRElementInfo) = BeamTracking.csr_scalar(e)
Beamlines.scalarize(g::CSRGeometry) = BeamTracking.csr_scalar(g)

# The CSR kick of a slice in its kernel chain (as ibs_kick): the kick
# table is computed host-side from the bunch at the slice entrance (a
# PreParameter when preparing, so at the call; csr_table in
# src/csr/tracking.jl), then csr_pz_kick! (src/kernels/csr_kick.jl)
# interpolates it per particle. c is (; st, ix, k, n_slices), st from
# csr_setup (csr/setup.jl).
@inline function csr_kick(kc, bunch, c, s0, L_slice, preparing)
  if preparing
    table = PreParameter(csr_table, (c, s0, L_slice))
  else
    table = csr_table(bunch, c, s0, L_slice)
  end
  return push(kc, make_kernel_call(csr_pz_kick!, (table,)))
end
