# Tracking layer for 1D CSR (no Beamlines): bunch helpers, tracking
# state initialization, slice kick policy, and per-slice kick tables.

"""
    R_to_gamma(species::Species, R)

Lorentz factor γ of `species` at magnetic rigidity `R` (`p / q`,
signed or unsigned).
"""
R_to_gamma(species::Species, R) =
  sqrt((R * C_LIGHT * chargeof(species))^2 + massof(species)^2) /
  massof(species)

"""
    csr_state(st)

The CSR setup state (from `csr_init_state`): `st` itself, or the state
in the `Ref` `st` that prepared tracking renews at each call.
"""
csr_state(st) = st
csr_state(st::Base.RefValue) = st[]

"""
    macro_weights(bunch)

Real particles per macroparticle as a vector (`weight = nothing`
means 1), on the host.
"""
function macro_weights(bunch)
  wt = bunch.coords.weight
  N = size(bunch.coords.v, 1)
  isnothing(wt) && return ones(N)
  wt isa Number && return fill(float(wt), N)
  return Array(float.(wt))
end

"""
    bunch_centroid(v, w, alive)

Charge-weighted mean of the live particles' coordinates.

# Arguments
- `v`: the coordinates (a host array, rows are particles).
- `w`: weights (`macro_weights`).
- `alive`: live-particle mask (a host array).
"""
function bunch_centroid(v, w, alive)
  any(alive) || error("CSRSettings: no live particles")
  wa = w .* alive
  csr_scalar(sum(wa)) > 0 ||
    error("CSRSettings: the live particles have zero total weight")
  # (lost particles as 0: their coordinates may be NaN or Inf)
  vl = ifelse.(alive, v, zero(eltype(v)))
  return vec(sum(vl .* wa; dims = 1)) ./ sum(wa)
end

"""
    csr_charges(bunch)

Charges [C] per macroparticle, `weight × |q|`, on the device of the
particles (`to_backend`).
"""
csr_charges(bunch) = to_backend(get_backend(bunch.coords.v),
  csr_scalar.(macro_weights(bunch)) .*
  abs(chargeof(bunch.species; C = true)))

"""
    centroid_bunch(bunch, c0)

Single-particle bunch at `c0` for the centroid orbit, with the
species, reference and weight number type of `bunch` (weight 1), on
the host (also for a bunch on a GPU: one particle).
"""
function centroid_bunch(bunch, c0)
  wt = bunch.coords.weight
  w1 = isnothing(wt) ? nothing : wt isa Number ? one(wt) :
       fill(one(eltype(wt)), 1)
  return Bunch(reshape(c0, 1, 6), nothing, w1;
               species = bunch.species,
               p_over_q_ref = bunch.p_over_q_ref,
               t_ref = bunch.t_ref)
end

"""
    csr_centroid_start(settings::CSRSettings, bunch::Bunch)
      -> (cb, c0)

Initial centroid coordinates `c0` (from `settings.centroid_start` or
the charge-weighted live mean of `bunch`, promoted with the coordinate
type of `bunch`) and single-particle host `Bunch` `cb`
(`centroid_bunch`) ready for centroid orbit tracking.
"""
function csr_centroid_start(settings::CSRSettings, bunch::Bunch)
  cs = settings.centroid_start
  if isnothing(cs)
    w = macro_weights(bunch)
    alive = Array(bunch.coords.state) .== STATE_ALIVE
    c0 = bunch_centroid(Array(bunch.coords.v), w, alive)
  else
    c0 = collect(float.(cs))
  end
  Tc = promote_type(eltype(bunch.coords.v), eltype(c0))
  eltype(c0) == Tc || (c0 = convert(Vector{Tc}, c0))
  return centroid_bunch(bunch, c0), c0
end

"""
    csr_replay_index(rp)

Lookup `Dict{Tuple{Int,Int},Int}` mapping `(ix, k)` to the first
matching recorded kick index in `rp`.
"""
csr_replay_index(rp) = Dict{Tuple{Int,Int},Int}((p.ix, p.k) => i
  for (i, p) in reverse(collect(enumerate(rp))))

"""
    csr_init_state(settings::CSRSettings, bunch::Bunch, L, g,
                   ref_exit, centroid = nothing) -> NamedTuple

Build the CSR tracking state `(; settings, geom, q, first_bend,
replay_ix)` from unpacked element lengths `L`, reference curvatures
`g`, reference exit floor positions `ref_exit`, and (unless
`settings.replay` is set) the `(n+1) × 6` `centroid` orbit matrix.
"""
function csr_init_state(settings::CSRSettings, bunch::Bunch, L, g,
                        ref_exit, centroid = nothing)
  first_bend = something(findfirst(!iszero, g), length(g) + 1)
  # (on the device of the particles, for the binning)
  q = csr_charges(bunch)
  rp = settings.replay
  if !isnothing(rp)
    return (; settings, geom = nothing, q, first_bend,
            replay_ix = csr_replay_index(rp))
  end
  !isnothing(centroid) ||
    error("csr_init_state: centroid is required unless replay is set")
  geom = CSRGeometry(L, g, ref_exit, centroid;
                     bmad_compat = settings.bmad_compat)
  return (; settings, geom, q, first_bend, replay_ix = nothing)
end

@inline _csr_enabled(b::Bool) = b
@inline _csr_enabled(f) = f()::Bool

"""
    csr_should_kick(st, ix, k, n_slices, L_slice, enabled = true)
      -> Bool

Whether slice `k` (of `n_slices`, length `L_slice`) of element `ix`
gets a CSR kick: `csr_scalar(L_slice) > 0`, at or after
`st.first_bend`, `enabled` (`Bool` or zero-argument predicate,
evaluated lazily after the length and `first_bend` checks), and, for a
replay, a recorded kick at `(ix, k)` (erroring if recorded with
another `n_slices`).
"""
@inline function csr_should_kick(st, ix, k, n_slices, L_slice,
                                 enabled::E = true) where {E}
  st = csr_state(st)
  csr_scalar(L_slice) > 0 || return false
  ix >= st.first_bend || return false
  _csr_enabled(enabled) || return false
  isnothing(st.replay_ix) && return true
  i = get(st.replay_ix, (ix, k), 0)
  i == 0 && return false
  m = st.settings.replay[i].n_slices
  m == n_slices || error("CSRSettings: element $ix has " *
    "$n_slices slice(s), but $m when the kicks were recorded")
  return true
end

"""
    csr_table(bunch, c, s0, L_slice) -> (z_center, kick, dz)

Kick table of one slice for the bunch as it is now: the bins and the
Δpz per bin from `csr_binned_kick` (one kick covering `L_slice` at
`s0` from the element entrance, with γ from `bunch.p_over_q_ref`),
or, for a replay, those recorded. Calls `settings.diagnostics` and
appends to `settings.record`. In the number type of the scalar `z`
coordinates, on their device. Errors with fewer than `n_bin` live
particles (computed kick), or if a live particle lies outside a
replayed table (a computed table covers the live particles: its grid
extends at least 1.5 bins beyond them, `csr_bin_particles`).

# Arguments
- `bunch`: the `Bunch` at the slice entrance.
- `c`: `(; st, ix, k, n_slices)`: `st` from `csr_init_state` (or a
  `Ref` of it, `csr_state`), the element index, the slice number and
  the number of slices.
- `s0`: slice entrance [m] from the element entrance.
- `L_slice`: slice length [m].
"""
function csr_table(bunch, c, s0, L_slice)
  st = csr_state(c.st)
  s = st.settings
  v = bunch.coords.v
  alive = bunch.coords.state .== STATE_ALIVE
  zs = scalar_array(view(v, :, ZI))
  if isnothing(s.replay)
    n_live = count(alive)
    n_live >= s.n_bin || error("CSRSettings: $n_live live " *
      "particle(s) at the kick of element $(c.ix), slice $(c.k); " *
      "n_bin = $(s.n_bin) needs at least as many")
    species = bunch.species
    gamma = R_to_gamma(species, csr_scalar(bunch.p_over_q_ref))
    r = csr_binned_kick(zs, st.q, alive, st.geom, c.ix, L_slice, s0,
                        gamma, species, s)
    bins, kick = r.bins, r.kick
    isnothing(s.diagnostics) ||
      s.diagnostics(c.ix, c.k, float(s0), csr_step_result(r))
    isnothing(s.record) || push!(s.record, (; ix = c.ix, k = c.k,
      n_slices = c.n_slices, bins, kick))
  else
    p = s.replay[st.replay_ix[(c.ix, c.k)]]
    bins, kick = p.bins, p.kick
  end
  zc = bin_centers(bins)
  if !isnothing(s.replay)
    n = count_outside(get_backend(zs), zs, alive, zc, bins.dz)
    n == 0 || error("CSRSettings: $n live particle(s) outside the " *
      "bin range of the replayed kick in element $(c.ix)")
  end
  T = eltype(zs)
  return (csr_table_array(zs, T, zc),
          csr_table_array(zs, T, kick), T(bins.dz))
end
