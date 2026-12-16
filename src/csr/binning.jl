# Longitudinal binning (host side). Port of the charge part of Bmad's
# csr_bin_particles.

"""
    bin_centers(bins::CSRBins)

Bin centers [m], `bins.z0_edge .+ bins.dz / 2` (a new array on the
backend of `bins`).
"""
bin_centers(bins::CSRBins) = bins.z0_edge .+ bins.dz / 2

"""
    csr_bin_particles(z, q, alive, params) -> CSRBins

Bin the live particles (`alive[i] == true`) with longitudinal
positions `z` [m] and charges `q` [C]. Each particle is spread as a
triangle of base `particle_bin_span * dz`. The grid is centered on the
live-particle z range, with empty padding bins at both ends. Errors if
the array lengths differ, no particle is live, a live particle has
a non-finite `z`, or the live z range has zero width.

Runs on the backend of `z`. `Float32`/`Float64` charges are deposited in
`DEPOSIT_CHUNK`-particle chunks on CPU threads (in chunk order, so
reproducible across thread counts) or by `csr_deposit_local_kernel!` on
GPUs (atomic adds, last bits can vary). Other element types are
deposited serially on the CPU.

`z` and `q` may hold ForwardDiff `Dual` or GTPSA TPS numbers: they
are scalarized (`csr_scalar`), and the bins hold real
numbers.

# Arguments
- `z`: longitudinal particle positions [m] (user array).
- `q`: macroparticle charges [C], same length.
- `alive`: live-particle mask (`AbstractVector{Bool}`), same
  length.
- `params`: `CSRSettings` (uses `n_bin`, `particle_bin_span`).

# Returns
- `CSRBins` with `params.n_bin` bins on the backend of `z`.
"""
function csr_bin_particles(z::AbstractVector, q::AbstractVector,
                           alive::AbstractVector{Bool},
                           params::CSRSettings)
  z = scalar_array(z)
  q = scalar_array(q)
  length(z) == length(q) == length(alive) || error(
    "csr_bin_particles: z, q, alive must have equal lengths " *
    "(got $(length(z)), $(length(q)), $(length(alive)))")
  n_bin = params.n_bin
  pbs = params.particle_bin_span
  n_bin_eff = n_bin - 2 - (pbs + 1)
  backend = get_backend(z)

  any(alive) || error("csr_bin_particles: no live particles")
  z_maxval = mapreduce((zi, a) -> a ? zi : oftype(zi, -Inf), max, z,
                       alive)
  z_minval = mapreduce((zi, a) -> a ? zi : oftype(zi, Inf), min, z,
                       alive)
  isfinite(z_maxval) && isfinite(z_minval) ||
      error("csr_bin_particles: non-finite z of a live particle")
  z_maxval > z_minval ||
      error("csr_bin_particles: longitudinal width of beam is zero")

  # 1.0000001 prevents round-off problems (Bmad). Grid in the
  # particles' float type (no Float64 on some GPUs).
  dz = oftype(float(z_maxval),
              1.0000001) * (z_maxval - z_minval) / n_bin_eff
  z_center = (z_maxval + z_minval) / 2
  z_min = z_center - n_bin * dz / 2
  dz_particle = pbs * dz

  Tz = typeof(dz)
  Tq = promote_type(Tz, eltype(z), eltype(q))
  z0_edge = KernelAbstractions.allocate(backend, Tz, n_bin)
  # not range arithmetic: Float32 ranges carry Float64 internals
  z0_edge .= (i -> z_min + i * dz).(0:n_bin-1)
  bins = CSRBins(dz, z0_edge,
                 KernelAbstractions.zeros(backend, Tq, n_bin),
                 KernelAbstractions.zeros(backend, Tz, n_bin),
                 KernelAbstractions.allocate(backend, Tq, n_bin))

  # Int32: no 64-bit atomics on some GPUs
  n_outside = KernelAbstractions.zeros(backend, Int32, 1)
  if supports_atomic_add(bins.charge) &&
      supports_atomic_add(bins.n_particle)
    n = length(z)
    if backend isa CPU
      nc = cld(n, DEPOSIT_CHUNK)
      pch = zeros(Tq, n_bin, nc)
      pnp = zeros(Tz, n_bin, nc)
      pno = zeros(Int32, nc)
      let z = z, q = q, alive = alive, z_min = z_min, dz = dz,
          dz_particle = dz_particle, pbs = pbs, pch = pch,
          pnp = pnp, pno = pno, n = n
        Threads.@threads for c in 1:nc
          cch = view(pch, :, c)
          cnp = view(pnp, :, c)
          cno = view(pno, c:c)
          hi = min(c * DEPOSIT_CHUNK, n)
          @inbounds for i in (c - 1) * DEPOSIT_CHUNK + 1:hi
            alive[i] && deposit_particle!(PlainAdd(), cch, cnp, cno,
                                          z[i], q[i], z_min, dz,
                                          dz_particle, pbs)
          end
        end
      end
      @inbounds for c in 1:nc, j in 1:n_bin
        bins.charge[j] += pch[j, c]
        bins.n_particle[j] += pnp[j, c]
      end
      n_outside[1] += sum(pno)
    else
      csr_deposit_local_kernel!(backend, DEPOSIT_GROUP)(bins.charge,
        bins.n_particle, n_outside, z, q, alive, z_min, dz,
        dz_particle, pbs, Val(n_bin);
        ndrange = cld(n, DEPOSIT_GROUP) * DEPOSIT_GROUP)
      KernelAbstractions.synchronize(backend)
    end
  else
    backend isa CPU || error(
      "csr_bin_particles: element type $Tq needs the CPU backend " *
      "(no atomic add)")
    for i in eachindex(z)
      alive[i] && deposit_particle!(PlainAdd(), bins.charge,
                                    bins.n_particle, n_outside, z[i],
                                    q[i], z_min, dz,
                                    dz_particle, pbs)
    end
  end
  csr_launch!(csr_edge_gradient_kernel!, _csr_edge_gradient_kernel!,
              backend, n_bin, bins.edge_dcharge_density_dz, bins.charge,
              dz)
  Array(n_outside)[1] == 0 || error(
    "csr_bin_particles: particle outside bin range (internal error)")
  return bins
end
