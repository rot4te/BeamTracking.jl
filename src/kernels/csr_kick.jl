# Particle kick kernel for 1D CSR: interpolates Δpz from a
# host-computed slice kick table (csr_table, src/csr/tracking.jl).

# A table column in the number type T of the particles zs, on their
# device
csr_table_array(zs, T, x) = get_backend(zs) isa CPU ?
  convert(Vector{T}, x) :
  copyto!(similar(zs, T, length(x)), convert(Vector{T}, Array(x)))

# Δpz of one particle at the scalar value of z, and whether it is
# inside the table (kick_cell)
@inline function csr_dpz(zp, z_center, kick, dz)
  zp = csr_scalar(zp)
  i0, inside = kick_cell(zp, z_center, dz)
  inside || return zero(dz), false
  @inbounds begin
    r1 = (zp - z_center[i0]) / dz
    r0 = 1 - r1
    dk = r0 * kick[i0] + r1 * kick[i0+1]
  end
  return dk, true
end

# A SIMD vector of particles: the same cells and arithmetic per lane,
# the table read by gathers (30% faster than a loop over the lanes for
# 10^5 particles, bitwise equal; 2026-11-29). A NaN, Inf or far-away z
# is outside before the conversion to Int (fptosi)
@inline function csr_dpz(zp::SIMD.Vec{N}, z_center, kick,
                         dz) where {N}
  S = SIMD
  T = eltype(zp)
  n = length(z_center)
  u = (zp - z_center[1]) / dz
  ok = abs(u) < T(n + 1)
  # (truncation toward zero, as kick_cell)
  i0 = convert(S.Vec{N,Int}, S.vifelse(ok, u, zero(u))) + 1
  in_range = ok & (i0 >= 1) & (i0 < n)
  j = S.vifelse(in_range, i0, one(i0))
  r1 = (zp - S.vgather(z_center, j)) / dz
  inside = in_range & (r1 >= T(-0.01)) & (r1 <= T(1.01))
  r0 = 1 - r1
  dk = r0 * S.vgather(kick, j) + r1 * S.vgather(kick, j + 1)
  return S.vifelse(inside, dk, zero(dk)), inside
end

# pz += Δpz for live particles inside the table (all, see csr_table).
# The kick is a real number: only the value of pz changes
@makekernel fastgtpsa=false function csr_pz_kick!(i, coords::Coords,
                                                  table)
  v = coords.v
  alive = (coords.state[i] == STATE_ALIVE)
  dk, inside = csr_dpz(v[i, ZI], table...)
  pz = v[i, PZI]
  v[i, PZI] = vifelse(alive & inside, pz + dk, pz)
end
