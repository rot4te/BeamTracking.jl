# Free-space kick integrand I_csr, its bin integrals, and the
# wake-table kernels (Bmad I_csr).

"""Kick integrand for the source geometry stored in `k` (Bmad I_csr
formula).

# Arguments
- `k`: work struct (`csr_kick1`) describing the source (uses
  `dz_particles` (nonzero), `dL`, `L`, `theta_sl`, `theta_lk`), from
  `s_source_calc`.
- `kp`: kick point, from `csr_kick_point` (uses `kp.gamma2` and
  `kp.kick_factor`).

# Returns
- the integrand value, including `kp.kick_factor`.
"""
function I_csr_value(k::NamedTuple, kp::NamedTuple)
  z = k.dz_particles
  return -kp.kick_factor * 2 * (k.dL / z + kp.gamma2 * k.theta_sl *
                                k.theta_lk / (1 + kp.gamma2 *
      k.theta_sl^2)) / k.L
end

"""
    I_csr_calc(k, geom, kp) -> k

Bmad `I_csr` for the first bin: `k` with the CSR kick integral `I_csr`
for separation `k.dz_particles` and its integral from 0, `I_int_csr`,
by Bmad's closed form over the kick element, which handles the
near-field log singularity, plus (if the source is upstream of the
kick element) the rest of the bin by quadrature (`I_csr_integral`;
Bmad's approximation with `geom.bmad_compat`). The bins `i > 1`:
`csr_wake_table`.

# Arguments
- `k`: work struct (`csr_kick1`) describing the source for the lag
  `k.dz_particles` [m], from `s_source_calc`.
- `geom`: centroid geometry, from `CSRGeometry`.
- `kp`: kick point, from `csr_kick_point`.

# Returns
- `k` with `I_csr` and `I_int_csr` set (both 0 for
  `k.dz_particles ≤ 0`).
"""
function I_csr_calc(k::NamedTuple, geom::CSRGeometry, kp::NamedTuple)
  # No kick when the source particle is ahead of the kicked particle
  z = k.dz_particles
  z <= 0 &&
    return convert(typeof(k), merge(k, (; I_csr = 0.0, I_int_csr = 0.0)))

  gamma2 = kp.gamma2
  I_csr = I_csr_value(k, kp)
  I_int_csr = zero(I_csr)

  ix_ele_kick = kp.ix_ele_kick
  s_chord_kick = kp.s_chord_kick
  # At the element entrance: use the end of the previous element
  while s_chord_kick == 0
    ix_ele_kick -= 1
    # No kick from before the beginning of the lattice
    ix_ele_kick == 0 &&
      return convert(typeof(k), merge(k, (; I_csr, I_int_csr)))
    s_chord_kick = geom.ele[ix_ele_kick].L_chord
  end

  ek = geom.ele[ix_ele_kick]
  spl = ek.spline
  g_bend = spline_curvature(spl, s_chord_kick)
  # Ls/z of a straight line: 2γ² with Bmad's retardation, γ²(1 +
  # β) exact, so the log vanishes there
  straight = geom.bmad_compat ? 2gamma2 : gamma2 * (1 + kp.beta)

  if k.ix_ele_source == ix_ele_kick
    Ls = k.L + k.dL
    I_int_csr = -kp.kick_factor * ((g_bend * Ls / 2)^2 -
                                   log(straight * z / Ls) / gamma2)
  else
    # Source point in another element: first integrate over the
    # element containing the kick point, then add the rest.
    if geom.bmad_compat
      L = s_chord_kick
      dtheta_L = spline_secant(spl, zero(L), L)
      # = Ls - L
      dL = path_excess(0.0, L, spl, dtheta_L; bmad_compat = true)
      Ls = L + dL
      zz = L / (2gamma2) + dL
    else
      # zz: the lag of a source at the element entrance
      # (ddz_calc_csr, so that the quadrature starts where the
      # source search crosses into the previous element); Ls: arc
      # length from the entrance to the kick point.
      k_entry = convert(typeof(k), merge(k, (;
          ix_ele_source = ix_ele_kick,
          dz_particles = zero(k.dz_particles))))
      k_entry, zz = ddz_calc_csr(k_entry, 0.0, geom, kp)
      Ls = path_excess(0.0, s_chord_kick, spl) + s_chord_kick
    end
    I_int_csr = -kp.kick_factor * ((g_bend * Ls / 2)^2 -
                                   log(straight * zz / Ls) / gamma2)
    if geom.bmad_compat
      # Bmad approximates the rest of the integral with I_csr held
      # at its value at z. In steady state (I ∝ u^(-1/3), zz ≪
      # z) this gives 2/3 of the integral.
      I_int_csr += I_csr * (z - zz)
    else
      # First node: the entrance source itself, not a search for lag
      # zz (which may return the previous element's end, the same
      # point but other numbers)
      k0 = convert(typeof(k_entry),
                   merge(k_entry, (; dz_particles = zz)))
      I_int_csr += I_csr_integral(zz, z, geom, kp; k0)
    end
  end
  return convert(typeof(k), merge(k, (; I_csr, I_int_csr)))
end

# Bin integrals of I_csr: Gauss-Legendre panels in t = u^(1/3)
# between breakpoint lags (forward-cone peaks, element boundaries).

# Forward-cone peak breakpoints of I_csr: samples per element,
# bracket tolerance, and gamma * theta_sl levels (0 and +-0.3 * 3^n).
const CSR_BREAK_NSAMPLE = 16
const CSR_BREAK_STOL = 1e-3
const CSR_BREAK_LEVEL = 0.3
const CSR_BREAK_RATIO = 3

"""Gauss-Legendre nodes and weights on [-1, 1], 4 and 8 points
(`I_csr_gl`)."""
const GL4 = map(Tuple, gauss(4))
const GL8 = map(Tuple, gauss(8))

"""Bins `2:CSR_GL8_LAST`, and later bins with a breakpoint inside,
are integrated with `GL8`, the other bins with `GL4`
(`csr_wake_table`)."""
const CSR_GL8_LAST = 4

"""Tolerance of the adaptive integral of bin 1 (`I_csr_integral`),
relative to the integral of `|I_csr|` over its range."""
const CSR_BIN1_RTOL = 1e-8

"""Maximum evaluations of `I_csr` per panel of bin 1
(`I_csr_integral`). Where the integral is above round-off they
converge within ~400. Where it is round-off (with an off-axis
centroid: the entrance of the first bend, drifts far from any bend)
`CSR_BIN1_RTOL` cannot be met, and the cap stops the subdivision."""
const CSR_BIN1_MAXEVALS = 1000

"""
    csr_lag_theta(k, ix, s, geom, kp) -> (u, theta_sl)

Lag `u` [m] of a source at chord position `s` of lattice element
`ix` and the angle `theta_sl` there (`ddz_calc_csr` with target lag
0). No source search.

# Arguments
- `k`: work struct (`csr_kick1`), a template.
- `ix`: element index in `1:length(geom.ele)`.
- `s`: chord position [m] in element `ix`.
- `geom`: centroid geometry, from `CSRGeometry`.
- `kp`: kick point, from `csr_kick_point`.
"""
@inline function csr_lag_theta(k, ix, s, geom, kp)
  k = convert(typeof(k), merge(k, (; ix_ele_source = ix,
                                   dz_particles = zero(k.L))))
  k, u = ddz_calc_csr(k, s, geom, kp)
  return u, k.theta_sl
end

"""
    csr_level_breaks!(br, at, s0, t0, s1, t1, gamma) -> br

Appends to `br` the lags where the angle crosses the breakpoint levels
(`CSR_BREAK_LEVEL`) between the source positions `s0` and `s1`, by
bisection to 10% of the level (of the first level for 0). No
breakpoints if the angle jumps by more than 1 rad (a fold of
`modulo2`).

# Arguments
- `br`: vector of lags [m] (appended to).
- `at`: function of the source position, returning its lag [m] and
  `theta_sl` in units of `1/gamma`.
- `s0`, `s1`: source positions [m], with `theta_sl` monotonic between
  them.
- `t0`, `t1`: `theta_sl` there, in units of `1/gamma`.
- `gamma`: relativistic gamma of the kicked particle.
"""
function csr_level_breaks!(br, at::F, s0, t0, s1, t1, gamma) where {F}
  abs(t1 - t0) < gamma || return br
  top = max(abs(t0), abs(t1))
  c = zero(t0)
  while c < top
    for lev in (c, -c)
      if (t0 < lev) != (t1 < lev)
        lo, hi, tl, th = s0, s1, t0, t1
        while abs(th - tl) > max(c, CSR_BREAK_LEVEL) / 10
          m = (lo + hi) / 2
          lo < m < hi || break
          t = at(m)[2]
          (t < lev) == (tl < lev) ? (lo = m; tl = t) : (hi = m; th = t)
        end
        push!(br, at((lo + hi) / 2)[1])
      end
      c == 0 && break
    end
    c = c == 0 ? oftype(c, CSR_BREAK_LEVEL) : c * CSR_BREAK_RATIO
  end
  return br
end

"""
    csr_wake_breaks(k, z0, z1, geom, kp) -> br

Sorted breakpoint lags [m] for the integral of `I_csr` from `z0` to
`z1`: the forward-cone peaks of every lattice element in the source
range (where `gamma * theta_sl` crosses the `csr_level_breaks!` levels
or `|theta_sl|` has a minimum on `CSR_BREAK_NSAMPLE` element intervals,
independent of block count) and element entrances, plus the upstream
drift peak (`across / tan(c / gamma)`). `I_csr` is smooth between
them. Contains lags outside `(z0, z1)` (`I_csr_gl` skips them).

# Arguments
- `k`: work struct (`csr_kick1`) whose `ix_ele_source` starts the
  source searches for `z0` and `z1`.
- `z0`, `z1`: lag bounds [m], `0 < z0 < z1`.
- `geom`: centroid geometry, from `CSRGeometry`.
- `kp`: kick point, from `csr_kick_point`.
"""
function csr_wake_breaks(k::NamedTuple, z0, z1, geom::CSRGeometry,
                         kp::NamedTuple)
  br = typeof(k.L)[]
  k0 = convert(typeof(k), merge(k, (; dz_particles = z0)))
  k0, _ = s_source_calc(k0, geom, kp)
  k1 = convert(typeof(k), merge(k0, (; dz_particles = z1)))
  k1, _ = s_source_calc(k1, geom, kp)
  n = CSR_BREAK_NSAMPLE
  g = (sqrt(5) - 1) / 2
  for ix in max(k1.ix_ele_source, 1):min(k0.ix_ele_source,
                                         length(geom.ele))
    push!(br, csr_lag_theta(k, ix, zero(k.L), geom, kp)[1])
    L = geom.ele[ix].L_chord
    L > 0 || continue
    a, b = zero(L), L
    tol = max(CSR_BREAK_STOL * L, 4eps(max(L, one(L))))
    at = let ix = ix, k = k, geom = geom, kp = kp
      s -> begin
        u, t = csr_lag_theta(k, ix, s, geom, kp)
        return u, t * kp.gamma
      end
    end
    th(s) = at(s)[2]
    h = (b - a) / n
    sm = s0 = a
    tm = t0 = th(a)
    for j in 1:n
      s1 = j == n ? b : a + j * h
      t1 = th(s1)
      csr_level_breaks!(br, at, s0, t0, s1, t1, kp.gamma)
      if j >= 2 && abs(t0) <= abs(tm) && abs(t0) <= abs(t1) &&
         sign(tm) == sign(t0) == sign(t1)
        lo, hi = sm, s1
        x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
        f1, f2 = abs(th(x1)), abs(th(x2))
        while hi - lo > tol
          if f1 < f2
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = abs(th(x1))
          else
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = abs(th(x2))
          end
        end
        x = (lo + hi) / 2
        u, t = at(x)
        push!(br, u)
        if x < s0
          csr_level_breaks!(br, at, sm, tm, x, t, kp.gamma)
          csr_level_breaks!(br, at, x, t, s0, t0, kp.gamma)
        else
          csr_level_breaks!(br, at, s0, t0, x, t, kp.gamma)
          csr_level_breaks!(br, at, x, t, s1, t1, kp.gamma)
        end
      end
      sm, tm = s0, t0
      s0, t0 = s1, t1
    end
  end
  if k1.ix_ele_source < 1
    f0 = geom.start
    d = kp.floor_k.r - f0.r
    sn, cs = sincos(f0.theta)
    along = d[1] * sn + d[3] * cs
    across = abs(d[1] * cs - d[3] * sn)
    if across > 0
      Lsz0 = drift_path_length(geom, kp, true)
      c = CSR_BREAK_LEVEL
      while c < kp.gamma
        s = along - across / tan(c / kp.gamma)
        s < 0 || break
        ku = drift_source_at(k, s, Lsz0, geom, kp, true)
        push!(br, ku.dL + ku.L / (kp.gamma2 * (1 + kp.beta)))
        c *= CSR_BREAK_RATIO
      end
    end
  end
  return unique!(sort!(br))
end

"""
    I_csr_gl(k, z0, z1, br, geom, kp, rule) -> (k, integral)

`∫ I_csr(u) du` from `z0` to `z1` in `t = u^(1/3)` (which makes the
near-field `u^(-1/3)` behaviour smooth), by the Gauss-Legendre rule
`rule` on each panel between the breakpoints `br` in `(z0, z1)`. Each source
search starts at the previous node's source (nodes in increasing
lag); searches end in the same element whatever the start element.

# Arguments
- `k`: work struct (`csr_kick1`) describing a source at a lag
  `≤ z0`, from `csr_kick1` or a previous call.
- `z0`, `z1`: lag bounds [m].
- `br`: sorted breakpoint lags [m] (`csr_wake_breaks`).
- `geom`: centroid geometry, from `CSRGeometry`.
- `kp`: kick point, from `csr_kick_point`.
- `rule`: `(nodes, weights)` on [-1, 1] (`GL4`, `GL8`).

# Returns
- `(k, integral)`: the work struct of the last node (a warm start
  for lags above it) and the integral.
"""
function I_csr_gl(k::NamedTuple, z0, z1, br, geom::CSRGeometry,
                  kp::NamedTuple, rule)
  x, w = rule
  i = searchsortedlast(br, z0) + 1
  t0 = cbrt(z0)
  acc = zero(k.L)
  while true
    last = i > length(br) || br[i] >= z1
    t1 = last ? cbrt(z1) : cbrt(br[i])
    h = (t1 - t0) / 2
    for j in eachindex(x)
      t = t0 + h * (1 + x[j])
      k = convert(typeof(k), merge(k, (; dz_particles = t^3)))
      k, _ = s_source_calc(k, geom, kp)
      acc += h * w[j] * I_csr_value(k, kp) * 3t^2
    end
    last && break
    t0 = t1
    i += 1
  end
  return k, acc
end

"""
    I_csr_integral(z0, z1, geom, kp; k0 = nothing)

`∫ I_csr(u) du` from `z0` to `z1` (the part of bin 1 outside the kick
element, `I_csr_calc`) in `t = u^(1/3)`, by adaptive Gauss-Kronrod
(`quadgk`) on each panel between the breakpoints of
`csr_wake_breaks`, to `CSR_BIN1_RTOL` times `∫ |I_csr| du` (estimated
by `GL8` on the panels) or `CSR_BIN1_MAXEVALS` evaluations per panel.
The first source search starts at `k0` (or
in the kick element), each later one at the previous node's source.

# Arguments
- `z0`, `z1`: lag bounds [m].
- `geom`: centroid geometry, from `CSRGeometry`.
- `kp`: kick point, from `csr_kick_point`.
- `k0 = nothing`: `nothing` or a `csr_kick1` describing the source at
  `z0` (`I_csr_calc` passes the source at the kick element's
  entrance, from `ddz_calc_csr`).

# Returns
- the integral (a number).
"""
function I_csr_integral(z0, z1, geom::CSRGeometry, kp::NamedTuple;
                        k0 = nothing)
  k = k0 === nothing ? csr_kick1(geom, kp) : k0
  br = csr_wake_breaks(k, z0, z1, geom, kp)
  # each search starts at the previous node's source (the search walks
  # either way; the result does not depend on the start element)
  kc = Ref(k)
  function f(t)
    kk = convert(typeof(k), merge(kc[], (; dz_particles = t^3)))
    kk, _ = s_source_calc(kk, geom, kp)
    kc[] = kk
    return I_csr_value(kk, kp) * 3t^2
  end
  ts = [cbrt(z0); cbrt.(filter(u -> z0 < u < z1, br)); cbrt(z1)]
  x, w = GL8
  scale = zero(k.L)
  for j in 1:length(ts)-1
    h = (ts[j+1] - ts[j]) / 2
    for i in eachindex(x)
      scale += h * w[i] * abs(f(ts[j] + h * (1 + x[i])))
    end
  end
  scale > 0 || return zero(k.L)
  atol = CSR_BIN1_RTOL * scale / (length(ts) - 1)
  acc = zero(k.L)
  for j in 1:length(ts)-1
    acc += first(quadgk(f, ts[j], ts[j+1]; atol, rtol = 0,
                        maxevals = CSR_BIN1_MAXEVALS))
  end
  return acc
end
