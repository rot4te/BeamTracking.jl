# Kick tables per lag (host side): free-space wake table and
# image-charge tables.

"""
    table_type(geom, kp, dz)

Number type of the kick tables: promoted from the geometry, the kick
point and the bin width.

# Arguments
- `geom`: `CSRGeometry`.
- `kp`: `csr_kick_point`, from `csr_kick_point(geom, ...)`.
- `dz`: bin width [m] (`bins.dz` from `csr_bin_particles`).

# Returns
- the float type promoted from the number types of `geom` and `kp`
  and `typeof(dz)`.
"""
table_type(geom::CSRGeometry{T}, kp::NamedTuple,
           dz) where {T} = float(promote_type(T, typeof(kp.gamma),
                                              typeof(dz)))

"""
    csr_blocks(f, n_blocks)

`f(b)` for `b in 1:n_blocks`, on the threads (`Threads.@threads`),
or directly for a single block (no task overhead).

- `f`: function of the block number.
- `n_blocks`: number of blocks.
"""
function csr_blocks(f::F, n_blocks) where {F}
  if n_blocks == 1
    f(1)
  else
    Threads.@threads for b in 1:n_blocks
      f(b)
    end
  end
  return nothing
end

"""
    csr_wake_table(geom, kp, dz, n_bin; n_block,
                   all_bin_quadrature = false) -> (I_csr, I_int,
                       s_source)

Kick integral `I_csr`, its integral over each bin `I_int`, and the
reference s of the source point, for lags `i * dz`, `i = 1:n_bin`, at
kick point `kp`. The lags are split into at most `n_block` blocks (one
CPU thread each, `csr_blocks`); a block reuses the previous lag's
source element as the start of the next search. Lag 1 with its bin
integral (`I_csr_calc`) runs in its own task if `n_block > 1`.
Default: `Threads.nthreads()` blocks; the tables do not depend on it.
CPU only: `CSRGeometry` is not isbits (its element vector), and the
source search raises errors and recurses (adaptive quadrature). The
tables are in `table_type(geom, kp, dz)`.

`I_int` for bins `i ≥ 2`: trapezoid in `I_csr`, or with
`all_bin_quadrature` Gauss-Legendre in `u^(1/3)` (8 points for bins
`2:CSR_GL8_LAST` and bins with a breakpoint, else 4) on each panel
between breakpoints around the forward-cone peaks and at the element
entrances of the sources, in blocks as above.

# Arguments
- `geom`: centroid geometry, from `CSRGeometry`.
- `kp`: kick point, from `csr_kick_point(geom, ...)`.
- `dz`: bin width [m] (`bins.dz` from `csr_bin_particles`).
- `n_bin`: number of lags (`params.n_bin`).
- `n_block`: maximum number of blocks (default `min(n_bin,
  Threads.nthreads())`).
- `all_bin_quadrature`: bin integral by quadrature (above).

# Returns
- `I_csr`, `I_int`, `s_source` [m]: length-`n_bin` CPU arrays of
  element type `table_type(geom, kp, dz)`.
"""
function csr_wake_table(geom::CSRGeometry, kp::NamedTuple, dz,
                        n_bin;
                        n_block = min(n_bin, Threads.nthreads()),
                        all_bin_quadrature::Bool = false)
  T = table_type(geom, kp, dz)
  I_csr = zeros(T, n_bin)
  I_int = zeros(T, n_bin)
  s_source = zeros(T, n_bin)
  first_bin = let I_csr = I_csr, I_int = I_int, s_source = s_source,
                  geom = geom, kp = kp, dz = dz
    () -> begin
      k = csr_kick1(geom, kp)
      k = convert(typeof(k), merge(k, (; dz_particles = dz)))
      k, s_chord = s_source_calc(k, geom, kp)
      k = I_csr_calc(k, geom, kp)
      @inbounds I_csr[1] = k.I_csr
      @inbounds I_int[1] = k.I_int_csr
      @inbounds s_source[1] = source_s(geom, k.ix_ele_source, s_chord)
      return nothing
    end
  end
  task = n_block > 1 ? Threads.@spawn(first_bin()) : first_bin()
  n_lag = cld(n_bin, n_block)
  let I_csr = I_csr, s_source = s_source, geom = geom, kp = kp,
      dz = dz, n_lag = n_lag, n_bin = n_bin
    csr_blocks(cld(n_bin, n_lag)) do b
      k = csr_kick1(geom, kp)
      for i in max(2, (b - 1) * n_lag + 1):min(b * n_lag, n_bin)
        k = convert(typeof(k), merge(k, (; dz_particles = i * dz)))
        k, s_chord = s_source_calc(k, geom, kp)
        @inbounds I_csr[i] = I_csr_value(k, kp)
        @inbounds s_source[i] = source_s(geom, k.ix_ele_source,
                                         s_chord)
      end
    end
  end
  if all_bin_quadrature && n_bin > 1
    n_q = cld(n_bin - 1, min(n_bin - 1, n_block))
    let I_int = I_int, geom = geom, kp = kp, dz = dz, n_q = n_q,
        n_bin = n_bin
      csr_blocks(cld(n_bin - 1, n_q)) do b
        k = csr_kick1(geom, kp)
        i0 = (b - 1) * n_q + 2
        i1 = min(b * n_q + 1, n_bin)
        i1 >= i0 || return nothing
        br = csr_wake_breaks(k, (i0 - 1) * dz, i1 * dz, geom, kp)
        for i in i0:i1
          z0, z1 = (i - 1) * dz, i * dz
          j = searchsortedlast(br, z0) + 1
          rule = i <= CSR_GL8_LAST ||
                 (j <= length(br) && br[j] < z1) ? GL8 : GL4
          k, v = I_csr_gl(k, z0, z1, br, geom, kp, rule)
          @inbounds I_int[i] = v
        end
      end
    end
  end
  isnothing(task) || wait(task)
  if !all_bin_quadrature
    @inbounds for i in 2:n_bin
      I_int[i] = (I_csr[i] + I_csr[i-1]) * dz / 2
    end
  end
  return I_csr, I_int, s_source
end

"""
    csr_image_table(geom, kp, dz, n_bin; n_block,
                    bin_integrate = false, rtol = 1e-6) -> (image,
                        s_source)

Image-charge kick (`image_charge_kick`) and reference s of the source
point for lags `i * dz`, `i = -n_bin:n_bin` (index `i + n_bin + 1`),
at kick point `kp` with `kp.y_source ≠ 0`. Blocks of lags as in
`csr_wake_table`, on the CPU.

`bin_integrate = false` samples the kernel at the lags (Bmad).
`bin_integrate = true` integrates it against the hat function of width
`2dz` centred on each lag (the charge density interpolated linearly
between bin centres), over the source position, element by element
(`image_interval_moments`): adaptive panels, to the smaller of the
element's share of `rtol * dz * max|K|` per interval (sampled at the
lags and at `±dz/2^j > 0.01 |y|/γ`) and `IMAGE_SRC_RTOL` of the
element's own integral. Only lattices with an element of zero chord
length use adaptive Simpson in the lag, down to lag widths of
`0.01 |y|/γ`. The kernel's structure can be much finer than a bin
(`~y/γ` on a drift, `~Ls³/24ρ²` in a bend), which point sampling does
not resolve. `s_source` is at the lags in both cases.

# Arguments
- `geom`: centroid geometry, from `CSRGeometry`.
- `kp`: kick point with `y_source ≠ 0`, from `csr_kick_point(geom,
  ...; y_source)`.
- `dz`: bin width [m] (`bins.dz` from `csr_bin_particles`).
- `n_bin`: number of bins (`params.n_bin`).
- `n_block`: maximum number of blocks (default `min(2n_bin + 1,
  Threads.nthreads())`).
- `bin_integrate`: hat-weighted bin integral (above).
- `rtol`: relative tolerance of the bin integrals (above).

# Returns
- `image`, `s_source` [m]: length-`2n_bin + 1` CPU arrays of
  element type `table_type(geom, kp, dz)`.
"""
function csr_image_table(geom::CSRGeometry, kp::NamedTuple, dz,
                         n_bin;
                         n_block = min(2n_bin + 1,
                                       Threads.nthreads()),
                         bin_integrate::Bool = false,
                         rtol = 1e-6)
  n = 2n_bin + 1
  T = table_type(geom, kp, dz)
  image = zeros(T, n)
  s_source = zeros(T, n)
  n_lag = cld(n, n_block)
  let image = image, s_source = s_source, geom = geom, kp = kp,
      dz = dz, n_lag = n_lag, n_bin = n_bin, n = n
    csr_blocks(cld(n, n_lag)) do b
      ka = csr_kick1(geom, kp)
      for j in (b - 1) * n_lag + 1:min(b * n_lag, n)
        ka = convert(typeof(ka),
                     merge(ka, (; dz_particles = (j - n_bin - 1) * dz)))
        ka, s_chord = s_source_calc(ka, geom, kp)
        @inbounds begin
          image[j] = image_charge_kick(ka, geom, kp)
          s_source[j] = source_s(geom, ka.ix_ele_source, s_chord)
        end
      end
    end
  end
  bin_integrate || return image, s_source

  u_min = 0.01 * abs(kp.y_source) / kp.gamma
  k = csr_kick1(geom, kp)
  K = maximum(abs, image)
  x = dz / 2
  while x > u_min
    k, Kp = image_kernel_at(k, x, geom, kp)
    k, Km = image_kernel_at(k, -x, geom, kp)
    K = max(K, abs(Kp), abs(Km))
    x /= 2
  end
  tol = rtol * K * dz

  rise = zeros(T, n + 1)
  fall = zeros(T, n + 1)
  n_int = cld(n + 1, min(n + 1, n_block))
  let rise = rise, fall = fall, geom = geom, kp = kp, dz = dz,
      tol = tol, u_min = u_min, n_int = n_int, n_bin = n_bin, n = n
    csr_blocks(cld(n + 1, n_int)) do b
      kb = csr_kick1(geom, kp)
      for j in (b - 1) * n_int + 1:min(b * n_int, n + 1)
        kb, mom = image_interval_moments(kb, geom, kp, j - n_bin - 2,
                                         dz, tol, u_min)
        @inbounds rise[j] = mom[1]
        @inbounds fall[j] = mom[2]
      end
    end
  end
  @inbounds for j in 1:n
    image[j] = (rise[j] + fall[j+1]) / dz
  end
  return image, s_source
end
