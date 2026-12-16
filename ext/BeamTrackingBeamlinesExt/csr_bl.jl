# Beamlines unpacking and prepared-tracking glue for 1D CSR (Layer 3):
# - Layer 1 (src/csr/): standalone 1D CSR solver.
# - Layer 2 (src/kernels/csr_kick.jl, src/csr/tracking.jl): particle
#   kick kernel, tracking state, kick policy and slice kick tables.
# - Layer 3 (this file): unpacks Beamlines parameter groups, runs the
#   Beamline survey and single-particle centroid track! loop, and
#   wires PreParameter and CSRSetupAtCall into universal! and prepare.

Beamlines.scalarize(e::CSRElementInfo) = csr_scalar(e)
Beamlines.scalarize(g::CSRGeometry) = csr_scalar(g)

"""
    csr_ref_curvature(bp, ix)

Reference curvature [1/m] in the horizontal plane of element `ix`
(`g_ref`, sign from `tilt_ref ∈ {0, π}`), scalarized. Bends out of
the horizontal plane are not supported by the planar geometry
(error).

# Arguments
- `bp`: the element's `BendParams` (evaluated), or `nothing`.
- `ix`: element index, for the error message.
"""
function csr_ref_curvature(bp, ix)
  isactive(bp) || return 0.0
  g = Beamlines.scalarize(float(bp.g_ref))
  g == 0 && return 0.0
  tilt = Beamlines.scalarize(bp.tilt_ref)
  abs(sin(tilt)) < 1e-12 || error("CSRSettings: element $ix bends " *
    "out of the horizontal plane (tilt_ref = $(bp.tilt_ref))")
  return g * sign(cos(tilt))
end

"""
    csr_ref_exit(f, L, g, pp, ix = 0)

Reference floor position `(; r, theta, s)` at the exit of an element
entered at `f`. The survey is planar: errors for a patch rotating
about the x or z axis (`dx_rot`, `dz_rot` nonzero), which would take
the following elements out of the horizontal plane.

# Arguments
- `f`: floor position at the entrance.
- `L`: element length [m].
- `g`: reference curvature [1/m] (`csr_ref_curvature`).
- `pp`: the element's `PatchParams` (evaluated), or `nothing`.
- `ix`: element index, for the error message.
"""
function csr_ref_exit(f::NamedTuple, L, g, pp, ix = 0)
  isactive(pp) || return advance_floor(f, L, g)
  rot = Beamlines.scalarize.((pp.dx_rot, pp.dy_rot, pp.dz_rot))
  abs(rot[1]) < 1e-12 && abs(rot[3]) < 1e-12 ||
    error("CSRSettings: element $ix (patch) rotates out of the " *
          "horizontal plane (dx_rot = $(pp.dx_rot), " *
          "dz_rot = $(pp.dz_rot))")
  ez = BeamTracking.quat_rotate((0, 0, 1), rot_quaternion(rot...))
  dr = Beamlines.scalarize.((pp.dx, pp.dy, pp.dz))
  return advance_floor_patch(f, dr, ez, L)
end

"""
    csr_group(ele, G, context)

Parameter group `G` of `ele` evaluated in `context`, or `nothing` if
the element has none or ignores it (`ignore_params`), as tracking
reads it.
"""
function csr_group(ele, G, context)
  ip = ele.IgnoreParams
  !isnothing(ip) && G in ip.ignore_params && return nothing
  return deval(getproperty(ele, nameof(G)), context)
end

# Whether a parameter value varies in time: a non-constant
# TimeDependentParam, also in arrays and tuples. (Field functions,
# em_field and four_potential, get the element-local time, the same at
# every call.)
csr_varies(x::TimeDependentParam) = !x._isconst
csr_varies(x::Union{AbstractArray,Tuple,NamedTuple}) =
  any(csr_varies, x)
csr_varies(x) = false

# The parameter groups that tracking reads
const CSR_TRACKED_GROUPS = (UniversalParams, AlignmentParams,
  BendParams, BMultipoleParams, PatchParams, ApertureParams,
  MapParams, RFParams, FourPotentialParams, EMultipoleParams,
  EMFieldParams, IBSParams)

"""
    csr_time_dependent(bl) -> Bool

Whether a parameter of an element of `bl` that tracking reads (not
ignored) depends on time (`TimeDependentParam`), so that the centroid
orbit can differ between tracking calls.
"""
function csr_time_dependent(bl::Beamline)
  for ele in bl.line, G in CSR_TRACKED_GROUPS
    p = csr_group(ele, G, bl.context)
    isnothing(p) && continue
    for f in fieldnames(typeof(p))
      csr_varies(getfield(p, f)) && return true
    end
  end
  return false
end

"""
    csr_setup(settings, bunch, bl; kwargs...) -> NamedTuple

Reference survey of `bl.line` (with patches), macroparticle charges,
and, unless `settings.replay` is set, the centroid orbit (one
particle tracked element by element without CSR, with the keywords
`kwargs` of the tracking call) and `CSRGeometry`. Called once per
`track!(bunch, bl; csr)` or `prepare(bunch, bl; csr)` call, after the
reference is resolved, and by prepared tracking at each call when the
line depends on time (`CSRSetupAtCall`; otherwise it renews only the
charges). Empties `settings.record` (unless `empty_record = false`).
Errors if the centroid particle is lost.

# Arguments
- `settings`: the `CSRSettings` of the call.
- `bunch`: the `Bunch` tracked (or prepared for).
- `bl`: the `Beamline`.
- `empty_record`: whether to empty `settings.record` (`false` when
  prepared tracking rebuilds the setup at a call: the record keeps
  the points of earlier calls).
- `kwargs`: keywords of the tracking call, passed on to the
  centroid's `track!`.

# Returns
- `(; settings, geom, q, first_bend, replay_ix)` from
  `csr_init_state`.
"""
function csr_setup(settings::CSRSettings, bunch::Bunch, bl::Beamline;
                   empty_record::Bool = true, kwargs...)
  line = bl.line
  context = bl.context
  n = length(line)
  empty_record && !isnothing(settings.record) &&
    empty!(settings.record)

  # Reference geometry
  L = Vector{Float64}(undef, n)
  g = Vector{Float64}(undef, n)
  f = (; r = SVector(0.0, 0.0, 0.0), theta = 0.0, s = 0.0)
  ref_exit = Vector{typeof(f)}(undef, n)
  for (i, ele) in enumerate(line)
    L[i] = Beamlines.scalarize(
      float(csr_group(ele, UniversalParams, context).L))
    pp = csr_group(ele, PatchParams, context)
    g[i] = isactive(pp) ? 0.0 :
           csr_ref_curvature(csr_group(ele, BendParams, context), i)
    f = csr_ref_exit(f, L[i], g[i], pp, i)
    ref_exit[i] = f
  end

  if !isnothing(settings.replay)
    # A replay needs neither the centroid nor the geometry
    return csr_init_state(settings, bunch, L, g, ref_exit)
  end

  # Centroid orbit (no CSR)
  cb, c0 = csr_centroid_start(settings, bunch)
  centroid = Matrix{Float64}(undef, n + 1, 6)
  centroid[1, :] = csr_scalar.(c0)
  for (i, ele) in enumerate(line)
    track!(cb, ele; context, notify = false, kwargs...)
    cb.coords.state[1] == BeamTracking.STATE_ALIVE ||
      error("CSRSettings: centroid orbit lost in element $i")
    centroid[i+1, :] = csr_scalar.(cb.coords.v[1, :])
  end
  return csr_init_state(settings, bunch, L, g, ref_exit, centroid)
end

"""
    csr_kicked(st, ele, tm, ix, k, n_slices, L_slice) -> Bool

Whether slice `k` of element `ix` gets a CSR kick (`csr_should_kick`
with `!(tm isa SaganCavity) && settings.on(ele)`).

# Arguments
- `st`: from `csr_setup` (or a `Ref` of it, `csr_state`).
- `ele`: the `LatElement`.
- `tm`: its tracking method.
- `ix`, `k`, `n_slices`: element index, slice number, number of
  slices.
- `L_slice`: slice length [m].
"""
function csr_kicked(st, ele, tm, ix, k, n_slices, L_slice)
  return csr_should_kick(st, ix, k, n_slices, L_slice,
    () -> !(tm isa SaganCavity) &&
          csr_state(st).settings.on(ele)::Bool)
end

# The CSR kick of a slice in its kernel chain (as ibs_kick): the kick
# table is computed host-side from the bunch at the slice entrance (a
# PreParameter when preparing, so at the call; csr_table in
# src/csr/tracking.jl), then csr_pz_kick! (src/kernels/csr_kick.jl)
# interpolates it per particle. c is (; st, ix, k, n_slices), st from
# csr_setup.
@inline function csr_kick(kc, bunch, c, s0, L_slice, preparing)
  if preparing
    table = PreParameter(csr_table, (c, s0, L_slice))
  else
    table = csr_table(bunch, c, s0, L_slice)
  end
  return push(kc, make_kernel_call(csr_pz_kick!, (table,)))
end

"""
    CSRSetupAtCall(cell, bl, kwargs, full)

First chain of `prepare(bunch, bl; csr)`: `run!` renews the CSR setup
in `cell` (the `Ref` the kick tables read, `csr_state`) from the bunch
at the start of each call, as `track!(bunch, bl; csr)` does, and
launches nothing. With `full` (the reference energy or an element
parameter depends on time, `csr_time_dependent`: the centroid orbit
depends on the call) the whole setup is rebuilt, the record keeping
the points of earlier calls; otherwise only the charges
(`csr_charges`).

# Fields
- `cell`: `Ref` of the setup (`csr_setup`).
- `bl`: the `Beamline`.
- `kwargs`: the keywords `csr_setup` got at `prepare`.
- `full`: whether to rebuild the whole setup.
"""
struct CSRSetupAtCall{C,B,K}
  cell::C
  bl::B
  kwargs::K
  full::Bool
end

function run!(bunch::Bunch, p::PreKernelChain{<:CSRSetupAtCall},
              opts::Base.RefValue)
  r = p.kc
  st = r.cell[]
  r.cell[] = r.full ?
    csr_setup(st.settings, bunch, r.bl; empty_record = false,
              r.kwargs...) :
    merge(st, (; q = csr_charges(bunch)))
  return nothing
end
