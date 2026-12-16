# Deposit and edge-gradient kernels (triangle shape function, as
# Bmad's csr_bin_particles).

"""
    triangle_overlap(zp, dz_particle, zb0, zb1)

Fraction of a unit-area triangular distribution centered at `zp` with
base `dz_particle` that lies in `[zb0, zb1]`.

# Arguments
- `zp`: particle position [m], `z[i]`.
- `dz_particle`: triangle base [m], `particle_bin_span * dz`
  (`CSRSettings`, bin width `dz`).
- `zb0`, `zb1`: lower and upper bin edge [m] (for grid bin `ib`:
  `z_min + (ib - 1) * dz` and `zb0 + dz`).

# Returns
- the overlap fraction, in the number type of `zp` and the edges.
"""
function triangle_overlap(zp, dz_particle, zb0, zb1)
  zp0 = zp - dz_particle / 2
  zp1 = zp + dz_particle / 2
  inv_dz2 = 1 / dz_particle^2
  overlap = zero(zp * inv_dz2)
  z1 = max(zp0, zb0)
  z2 = min(zp, zb1)
  z2 > z1 && (overlap += 2 * ((z2 - zp0)^2 - (z1 - zp0)^2) * inv_dz2)
  z1 = max(zp, zb0)
  z2 = min(zp1, zb1)
  z2 > z1 && (overlap += 2 * ((z1 - zp1)^2 - (z2 - zp1)^2) * inv_dz2)
  return overlap
end

"""
    deposit_particle!(add!, charge, n_particle, n_outside, zp, qp,
                      z_min, dz, dz_particle, pbs)

Spread one particle over bins ix0 : ix0 + span + 1. Bins outside the
grid are counted in n_outside.

# Arguments
- `add!`: scatter-add functor `add!(A, i, v)`, `AtomicAdd()` or
  `PlainAdd()`.
- `charge`: bin charges [C], `bins.charge` (modified).
- `n_particle`: overlap sum per bin, `bins.n_particle`
  (modified).
- `n_outside`: one-element `Int32` counter (modified: `+1` per bin
  of the loop outside `1:n_bin`).
- `zp`, `qp`: position [m] and charge [C] of the particle, `z[i]`,
  `q[i]`.
- `z_min`: lower edge [m] of bin 1 (`bins.z0_edge[1]`).
- `dz`: bin width [m].
- `dz_particle`: triangle base [m], `pbs * dz`.
- `pbs`: `params.particle_bin_span` (`CSRSettings`); the `span`
  above.
"""
@inline function deposit_particle!(add!, charge, n_particle,
                                   n_outside, zp, qp, z_min, dz,
                                   dz_particle, pbs)
  n_bin = length(charge)
  ix0 = nint((zp - dz_particle / 2 - z_min) / dz)
  for j in 0:pbs+1
    ib = j + ix0
    if 1 <= ib <= n_bin
      zb0 = z_min + (ib - 1) * dz
      overlap = triangle_overlap(zp, dz_particle, zb0, zb0 + dz)
      add!(n_particle, ib, overlap)
      add!(charge, ib, overlap * qp)
    else
      add!(n_outside, 1, one(eltype(n_outside)))
    end
  end
  return nothing
end

# Particles per chunk of the CPU deposit (fixed, so the sums do not
# depend on the number of threads) and work items per group of the
# GPU deposit
const DEPOSIT_CHUNK = 4096
const DEPOSIT_GROUP = 256

"""
    csr_deposit_local_kernel!(charge, n_particle, n_outside, z, q,
                              alive, z_min, dz, dz_particle, pbs,
                              ::Val{NB})

GPU deposit (`csr_bin_particles`): each group of `DEPOSIT_GROUP` work
items (one per particle) deposits into its own `NB` bins in
group-local memory with atomic adds, then adds them to `charge` and
`n_particle` with one atomic add per bin. With all particles adding to
the same global bins, the atomics contended: 208 ms per kick for
10^6 particles on Metal, 1.6 ms this way. The order of the sums varies
between runs, as with any GPU atomics.

# Arguments
- `charge`, `n_particle`, `n_outside`, `z_min`, `dz`, `dz_particle`,
  `pbs`: as in `deposit_particle!`.
- `z`, `q`, `alive`: particle positions [m], charges [C], live mask.
- `Val(NB)`: the number of bins, `length(charge)` (the size of the
  local arrays).
"""
@kernel unsafe_indices = true function csr_deposit_local_kernel!(
    charge, n_particle, n_outside, @Const(z), @Const(q), @Const(alive),
    z_min, dz, dz_particle, pbs, ::Val{NB}) where {NB}
  li = @index(Local, Linear)
  i = (@index(Group, Linear) - 1) * DEPOSIT_GROUP + li
  T = eltype(charge)
  lch = @localmem T (NB,)
  lnp = @localmem T (NB,)
  lno = @localmem Int32 (1,)
  for j in li:DEPOSIT_GROUP:NB
    lch[j] = zero(T)
    lnp[j] = zero(T)
  end
  li == 1 && (lno[1] = Int32(0))
  @synchronize
  if i <= length(z) && alive[i]
    deposit_particle!(AtomicAdd(), lch, lnp, lno, z[i], q[i], z_min,
                      dz, dz_particle, pbs)
  end
  @synchronize
  for j in li:DEPOSIT_GROUP:NB
    Atomix.@atomic charge[j] += lch[j]
    Atomix.@atomic n_particle[j] += lnp[j]
  end
  li == 1 && (Atomix.@atomic n_outside[1] += lno[1])
end

"""
    csr_edge_gradient_kernel!(edge, charge, dz)

One work item per bin (`_csr_edge_gradient_kernel!` for bin `ib`;
see `csr_launch!`): charge-density gradient at the left bin edge,
`(charge[i] - charge[i-1]) / dz²` (0 for `i = 1`). Launched by
`csr_bin_particles`.

# Arguments
- `edge`: gradient per bin (overwritten),
  `bins.edge_dcharge_density_dz` (`CSRBins`).
- `charge`: bin charges [C], `bins.charge` after the deposit.
- `dz`: bin width [m], `bins.dz`.
"""
@kernel function csr_edge_gradient_kernel!(edge, @Const(charge), dz)
  ib = @index(Global)
  @inline _csr_edge_gradient_kernel!(ib, edge, charge, dz)
end

@inline function _csr_edge_gradient_kernel!(ib, edge, charge, dz)
  @inbounds edge[ib] = ib == 1 ? zero(eltype(edge)) : (charge[ib] -
      charge[ib-1]) / dz^2
  return nothing
end
