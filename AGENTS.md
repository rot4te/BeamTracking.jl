# Working on BeamTracking.jl

BeamTracking-specific guide for contributors and AI coding agents: the architecture of the 
Beamlines extension, the physics conventions, the performance rules, how to verify changes and the 
current status. **The rules for how to work (mindset, environment, verification) are in 
`../SciBmad/AGENTS.md`**, which `CLAUDE.md` imports together with this file; they apply here 
strictly. This file is the core; what only some work needs is in topic files in `agents/` (index
at the end). Read both cores, and the topic file of what you change, before changing code. Keep
them up to date: new facts go into the topic file they belong to.

BeamTracking.jl contains the tracking kernels and, in `ext/BeamTrackingBeamlinesExt/`, the code that 
tracks a `Bunch` through a [Beamlines.jl](https://github.com/bmad-sim/Beamlines.jl) `Beamline` or 
`LatElement`. Both packages are part of [SciBmad](https://github.com/bmad-sim/SciBmad.jl). Most work 
touches both repositories; their versions are coupled (BeamTracking 0.10.5 needs Beamlines 0.14.2,
with `HardEdge(cylindrical_dipole)`).

## Environment

- Scratch environment: `Pkg.develop` `~/.julia/dev/BeamTracking`, `~/.julia/dev/Beamlines` (and 
  AtomicAndPhysicalConstants if checked out) and add the test dependencies (BenchmarkTools, JET, 
  GTPSA, StaticArrays, ReferenceFrameRotations, SIMD, KernelAbstractions, ForwardDiff, Distributions, 
  LinearAlgebra, Profile, Test). Run tests from it:
  `BEAMTRACKING_TEST_GROUP=<core|symplectic|batch_time> julia --project=<env> -e 'using Pkg; Pkg.test("BeamTracking")'`
  (no group: all of them). With unregistered Beamlines versions, `Pkg.test()` from the repo's own 
  project cannot resolve Beamlines.
- Single test files: run this script as `julia --project=<env> runsome.jl BeamlinesExt/beamlines_utils_test.jl …` 
  (paths relative to `test/`; it keeps the header of `test/runtests.jl`). A failing top-level 
  `@testset` stops the rest of its file, so for a negative control run the testset of interest alone.
  ```julia
  cd(joinpath(ENV["HOME"], ".julia/dev/BeamTracking/test"))
  src = read("runtests.jl", String)
  src = replace(src, "foreach(include, TEST_FILES)" => "foreach(f->include(joinpath(@__DIR__, f)), $(repr(ARGS)))")
  include_string(Main, src, joinpath(pwd(), "runtests.jl"))
  ```
- GPU launches are asynchronous: `launch!` does not wait for the kernel; `track!` (all three methods)
  waits once at its end with `synchronize_launches` (only when KernelAbstractions launched). A wait
  per kernel made Metal tracking host-bound (ESR: ~1 s per turn for 2,000 or 20,000 particles, now
  0.15 s); kernels on one queue run in order, and Metal waits before host access (IBS statistics).
- GPU (Apple silicon): an environment with Metal.jl; track a Float32 `Bunch(MtlArray(v))` and compare 
  with the same Bunch on the CPU; both should be about equally far from a Float64 run (ESR, 10^4
  particles of rms 1e-4, prepared, Dec 14 2026: rms of Float32 - Float64 after one turn x 2.0e-9,
  py 1.8e-8, z 1.8e-9; after 10 turns x 1.6e-8, py 1.8e-7, z 1.1e-8, spin max |dq| 1.9e-4 (100
  particles); Metal the same; before the integrator weight fix x 3.0e-9, py 3.5e-8 and 2.7e-8,
  4.7e-7; before the Float32 fixes z 2.0e-5 and 5.3e-5, spin 1.9e-2; Float32 rules in
  `agents/kernels.md`). Test with `spin=true` too. 
  Metal has no Float64, so any Float64 constant reaching a kernel fails ("unsupported use of double 
  value"). Integer division is one: `1/2` and `sgn/2` are Float64. Write `x/2`, or for a standalone 
  constant a `@generated` function returning the literal in the coordinate precision, like 
  `c_light(T)` and `one_half(T)` in `src/utils/float32.jl` (`1//2` fails with SIMD `Vec`s). 
  To find the source, print `(e[1], e[2])` for `e in err.errors` of the `InvalidIRError` (the 
  message's own stack trace stops at "multiple call sites").
- CI (`.github/workflows/CI.yml`) runs Julia `lts` (1.10) and `1` (latest release) on Linux, macOS 
  and Windows, x64 and aarch64, sharded into the three test groups.
- Error message style: `"<Method> is not compatible with elements containing <XParams>. Try <Other> instead"`.

## Architecture of `ext/BeamTrackingBeamlinesExt/`

### Files

- `BeamTrackingBeamlinesExt.jl`: imports, the two `track!` methods (`track!(bunch, ::Beamline)` and 
  `track!(bunch, ::LatElement)`), includes.
- `utils_bl.jl`: `TrackReference`, `resolve_reference!`, `get_strengths`/`get_integrated_strengths`/
  `get_e_strengths`, `rf_omega_calc`, `rf_phi0_calc`, `rf_step_calc`, `drift_params(species, p_over_q_ref) -> (tilde_m, gamsqr_0, beta_0)`.
- `unpack_bl.jl`: `_SliceUniversalParams`, `LoweredElement`, `_track!` 
  (dynamic layer), `universal!` (after the function barrier).
- `prepared_bl.jl`: kernel chains (see "Kernel chains and prepared tracking"): `PreParameter`, 
  `PreKernelChain`, `process_preparameter(s)`, `run_chain!`, `run!`, `push_chain!`, `prepare`, 
  `track!(bunch, ::Vector{PreKernelChain})`. Not exported.
- `general_bl.jl`: `ibs_kick`, `alignment(kc, alignmentparams, bendparams, L, s, entering)`, `aperture`. 
  `ibs_kick` computes the bunch statistics and the number of particles from the live particles 
  only (`weights` zero for lost ones; `w`/`w_inv` there are the bend tilt rotations).
- `symplectic_bl.jl`: `integration_launcher(ker, params, photon_params, tm, universalparams)` 
  (for `AbstractSymplectic` and `Exact`; picks `order_{two,…,ten}_integrator!` statically).
- One file per tracking method, each defining `body(tm, kc, bunch, ele)` (the body only: the
  magnetic edges are kernels of their own, pushed by `universal!`): 
  `driftkick_bl.jl`, `matrixkick_bl.jl`, `solenoidkick_bl.jl`, `bendkick_bl.jl`, `implicit_bl.jl`, 
  `exact_bl.jl`, `rk4_bl.jl`. `sagancavity_bl.jl` has its own `universal!(…, tm::SaganCavity, …)` 
  with the same signature.

### Pipeline

1. `track!(bunch, bl)` resolves the reference once per call (`resolve_reference!` → 
   `TrackReference(species_ref, p_over_q_ref, field_scale)`), builds the `Val`s of the call-wide 
   flags once (`ramp_particle_energy_without_rf`, `ramp_update_each_particle`, `shift_time = bunch.species != species_ref`), 
   and calls `@noinline _track!` per element (a static call).
2. `_track!` is the **dynamic layer**:
   - Fetches all parameter groups in one pass over the element's `pdict` and then its parents' 
     (through `InheritParams`), child first, comparing types with `===`. This replaces ~15 
     `ele.X` lookups per element. A `ProtectParams` errors as in Beamlines' `getproperty`.
   - Applies `IgnoreParams` (`(ignoreparams::IgnoreParams).ignore_params`: **the assertion is 
     essential**, see "Performance rules"), `deval`s each group, replaces inactive groups and 
     `RFParams` with `rf_on = false` by `nothing`, optionally scalarizes (also `ref`).
   - `tm = universalparams.tracking_method` (error if `nothing`).
   - Calls `@noinline universal!(bunch, tm, ele, _SliceUniversalParams(universalparams, k), <groups 
     positionally>, ref, <Vals>, batch_start, sink)` once per slice (k = 1 of 1 for a whole element, 
     see "Slices").
3. `universal!` (after the barrier, all types known):
   - Evaluates `p_over_q_ref` at `bunch.t_ref` (a number; time dependent references are only kept 
     as functions for the per-particle ramp) and computes the reference times and energies at full 
     precision. **Only the `RefState` gets values lowered** to the coordinate number type 
     (`num_lower`); `push` lowers kernel arguments itself, and host-side differences (times, 
     energies, `bunch.t_ref`) must not be rounded to e.g. Float32 (the default `t_ref` of a `Bunch`
     is `0.0` for every coordinate type, see `agents/kernels.md`).
   - Builds `KernelChain(Val{13}(), refstate)` and pushes, in order: IBS, entrance ramp 
     (`reference_momentum_shift!`), entrance aperture/alignment (with the `tilt_ref` roll), the
     entrance magnetic edge, `body`, the exit magnetic edge, exit aperture/alignment, exit ramp
     (per-particle ramp only), `reference_time_shift!` (different species only). The
     `LoweredElement` is built just before the edges (`edge`, `fringe_bl.jl`).
   - Tracking (`sink` is the Bunch): `@noinline run_chain!(bunch, kc)` (evaluates the `PreParameter`s, 
     launches), then sets `bunch.t_ref` and `bunch.p_over_q_ref`. Otherwise `push_chain!(sink, …)` 
     (see "Kernel chains and prepared tracking").
   - `ref` (`TrackReference`) is the only source of the tracking `p_over_q_ref`. In 
     `body` and the edges, `ele.ref.p_over_q_ref` is that value evaluated at the element entrance, 
     except with the per-particle ramp, where it is the `TimeDependentParam` (so everything derived 
     from it, e.g. `drift_params` and `omega`, is evaluated per particle). SaganCavity gets the 
     unevaluated `ref`.

### `body` conventions, kernels

The conventions of the `body` builders: `agents/body.md`. The kernels in `src/`, kernel chains
and prepared tracking: `agents/kernels.md`. Its first section lists the expressions whose form
matters (accuracy, bitwise equalities, measured speed): read it before rewriting any kernel
expression or changing `@FastGTPSA`, which is applied to kernels for every number type.

## Physics conventions

### Reference energy and species

- A Beamline has one `p_over_q_ref` (possibly a `TimeDependentParam`), the **signed** rigidity 
  R = pc/(c q), negative for electrons. It is stored in the first element's `InitialBeamlineParams`; 
  `trygetproperty(bl, :p_over_q_ref)` gives it or a `GetError`.
- Inheritance (`resolve_reference!`): an unset Bunch species/energy is taken from the Beamline, an 
  unset Beamline one from the Bunch; both unset is an error, and so is a Bunch `p_over_q_ref` 
  whose sign differs from its charge. If both energies are set but differ, the Bunch is ramped to 
  the Beamline reference at the first element.
- **A Bunch of a different species than `species_ref`** (e.g. positrons in an electron ring) sees 
  physically fixed fields, as in a real machine:
  - It is tracked at the same |Bρ| with the sign of its own charge: `TrackReference.p_over_q_ref` 
    = Beamline R × `field_scale` (±1). Normalized strengths are multiplied by `field_scale`, 
    unnormalized ones divided by the tracking R (`get_strengths`). For `field_scale == -1`, 
    normalized custom RK4 fields get the factor `-1.0` in place of `Val(true)` (`normalized_field_at`), 
    and normalized Implicit potentials go through the unnormalized path with `p_over_q_ref = -1.0` 
    (exact division; the kernels use `p_over_q_ref` for nothing else). No wrapper types.
  - Everything about the particle uses `bunch.species` (mass, charge, anomaly, radiation, IBS); 
    machine settings use `species_ref` (harmonic RF frequency, RF phase convention, design clock).
  - **Design clock:** `bunch.t_ref` is the time of the reference-species particle. The kernels 
    measure z against the Bunch reference particle; at the end of each element (slice) 
    `reference_time_shift!` re-references z to the design clock.
  - **RF slip:** in a cavity the Bunch reference drifts from the design particle by `s*slip`, 
    `slip = 1/v_bunch - 1/v_design` (0 for the same species); `cavity!` adds 
    `omega*(s + L/2)*slip` to the phase.
  - SaganCavity: the Bunch reference changes by the same rigidity `dp_over_q_ref` as the design 
    particle (its own `dE_ref`); the kernels add the slip per drift from the design momenta passed 
    as `design_params = (mass_d, P0c_d, dE_d)` (`nothing` for the same species). Its `universal!` 
    stores the exit reference in `bunch.p_over_q_ref` after the launch, as the general one does 
    (it never did: with `dE_ref ≠ 0` the next Beamline then ramped the Bunch a second time).
  - `beta_0` cannot simply be changed instead: `tilde_m` must be the Bunch's, and the high precision 
    z formulas assume `beta_0 = 1/sqrt(1 + tilde_m^2)`.

### RF phase

- Every cavity method gives the energy gain `qV cos(rf_phi0_calc + omega*dt)`, `dt` the arrival time 
  after the reference particle (z < 0 is late): SaganCavity `cos(omega*(t_phi0 + dt))` with 
  `t_phi0 = rf_phi0_calc/omega`, `cavity_kick!` `sin(phi0 + omega*dt)` with 
  `phi0 = rf_phi0_calc - 3pi/2` (`-3pi/2` rather than `+pi/2` makes `phi0` exactly 0 for 
  `AboveTransition`, `rfparams.phi0 = 0` and a negative `species_ref`, so ESR tracks as before; 
  the other zero crossings give -pi or -2pi), whose sine and cosine the builder computes in 
  Float64 (a time dependent `phi0`: per particle, in the coordinates' type); the kernel adds 
  `omega*dt` by the angle sum formulas (Float32 accuracy: `agents/kernels.md`). 
  `rf_phi0_calc` adds `pi` (a Float64) for a negative `species_ref` and the `zero_phase` offset: 
  `Accelerating` 0, `AboveTransition` +pi/2, `BelowTransition` -pi/2.
- Physics check of the names (Beamlines' `PhaseRef` docstring): above transition a late particle 
  must lose energy. ESR (`AboveTransition`, above transition) has a stable one-turn longitudinal 
  map (trace 1.902) with both SolenoidKick and SaganCavity; with the zero crossings swapped it is 
  unstable (2.098). Tested in `beamlines_utils_test.jl` ("RF phase convention").
- Bmad's own elements differ in the time direction: lcavity `cos(2pi(phi0 + f dt))`, rfcavity 
  `sin(2pi(phi0 - f dt))`. `Accelerating` equals lcavity exactly; the zero crossings equal rfcavity 
  at `phi0 = 0` (the `bmad_maps/pure_rf.jl` check), with the opposite sign of `phi0` otherwise.
- Before `followups2`, SaganCavity had the zero crossings swapped and DriftKick/SolenoidKick 
  decelerated at `Accelerating`. The SaganCavity tests swap `AboveTransition`/`BelowTransition` 
  in their lattice instead, so they keep their numbers.

### Slices (`n_slices > 1`)

- Each slice is tracked like an element of length `L/n_slices` with its own `launch!`: the reference 
  is re-evaluated (ramped) and IBS recomputed at its start; the entrance fringe and aperture only 
  in the first slice, the exit ones only in the last; misalignments transform in at the slice 
  entrance and out at its exit, so the Bunch is in the lab frame between slices.
- `_SliceUniversalParams{A,RD,RF,FIRST,LAST}` (also for a whole element, k = 1 of 1; it replaced 
  `_ConcreteUniversalParams`) has the element `L`, per-slice `n_steps`/`ds_step`, `s0`, `L_slice`
  (the fringe models of the slice's ends are arguments of `universal!`; until Dec 8 2026 a type
  parameter `F` held which ends have one). Its `getproperty` returns `s0 = 0` (an `Int` 
  constant) for a first slice and `L_slice = L` for a whole element, as `_ConcreteUniversalParams` 
  did, so results and types are unchanged (38 tracking cases, ESR and sliced-FODO `twiss`/`track` 
  bitwise). Write the conditions as nested ternaries on the type parameters 
  (`key === :s0 ? (FIRST ? 0 : getfield(up, :s0)) : …`): with `key === :s0 && FIRST ? 0 : …` 
  `s0` was inferred `Union{Int, Float64}` and the `KernelChain` was boxed (+0.7 MB per ESR turn). 
  A whole element's struct is built by `_whole_element`, which branches on `rad_damping` and
  `rad_fluctuations` (4 cases; 16 with `fringe_at` before) so that each branch builds a type known at 
  compile time: built from those run-time values, the type is looked up in Julia's type cache at 
  every element, and the lookup grows with the number of type parameters (`_ConcreteUniversalParams` 
  124 ns per element, with `FIRST`/`LAST` 144-152 ns, `_whole_element` 24 ns). `track!` for one 
  particle on ESR: 3.78-3.82 ms with `_ConcreteUniversalParams`, 3.89-4.36 with the run-time 
  slice type, 3.16-3.20 ms now (allocations 3.36 -> 3.26 MB); compile time unchanged; results 
  bitwise equal (38 cases, ESR and sliced-FODO `twiss`/`track`).
- RF needs no `s0`: the kick phase is relative to the reference particle at the kick, and the 
  per-slice time shift re-aligns z with the design clock, so the slip restarts. Verified for all 
  `zero_phase`s, `phi0 ≠ 0`, DriftKick/SolenoidKick and a different species (sliced == pieces, 
  bitwise; the energy gain is independent of `n_slices`).
- Not supported: SaganCavity; elements with `PatchParams` or `MapParams`.
- The number of integrator steps (and of callbacks) of an element is always `n_slices*n_steps`: 
  elements tracked in one step (patches, maps, SaganCavity, whose kicks are set by `n_cells`) 
  error for `n_steps > 1`, and Beamlines forces `n_steps = n_slices = 1` for zero length. SciBmad's 
  `twiss` relies on this to know where each callback is.

### Misalignment geometry (verified)

- Straight elements: the body frame is shifted by `d = (x_offset, y_offset, z_offset)` and rotated 
  by `W = rot_quaternion(x_rot, y_rot, tilt)` = R_y(y_rot) R_x(x_rot) R_z(tilt) about the element 
  center. `track_alignment_straight_at_s!` works at any face `s`.
- Bends (Bmad convention): the rigid motion `x → C + d + W(x - C)` in the untilted frame at the 
  arc midpoint, `C` the chord midpoint (`coord_alignment_bend_mid`, `coord_alignment_bend_at_s`).
- Equivalent pieces: a half of a misaligned element (frame `P + Q y` at its own midpoint) has 
  rotation `Qᵀ W Q` and offsets `Qᵀ(C + d + W(P - C) - P) - C_h + Qᵀ W Q C_h` (straight: `Q = I`, 
  `C = 0`).

## Performance rules

In `agents/performance.md` (hot path, SIMD lanes, GPU launches, callbacks, compile cost, package
image size). Read it before changing anything that runs per particle or per element.

## Verification

### Correctness

- **Bitwise checks against the previous state:** a script that tracks a fixed bunch, e.g. 
  `v0 = [1e-3 1e-4 -1e-3 2e-4 1e-3 1e-4; -2e-3 0 1e-3 -1e-4 0 -2e-4]`, two turns through 
  ESR (`include("test/lattices/esr.jl")`) in Float64 and Float32 and as positrons; through a ramped 
  ring (`E_ref = E*(1 + a*Time())`) for both species with `ramp_update_each_particle` false and 
  true; and through short lines with time dependent strengths (uniform, mixed normalized/unnormalized, 
  mixed integrated, with DriftKick and MatrixKick); plus the cavities of 
  `test/lattices/sagan_cavity_lat.jl` and the batch tests when relevant. It `serialize`s every 
  `(coords.v, t_ref)` to a file given as argument. Run it before (`git stash`, or `git stash push -- <dir>`, 
  then `git stash pop`) and after, and compare with `isequal` per case. Commits by the maintainer 
  between rounds are the "before" state.
- **Equivalence tests** are the strongest physics checks, e.g. `test/BeamlinesExt/beamlines_slices_test.jl`: 
  an element with `n_slices = k` tracks bitwise like k elements of length `L/k`; a misaligned 
  element like adjusted halves; s/t-dependent fields like elements with shifted fields; a tilted 
  electric dipole with a rotated particle like an untilted one. Explain any non-bitwise residual 
  (e.g. differently rounded lever arms: a few ulps of `L`) and include a negative control.
- Tests in `test/` are grouped in `test/runtests.jl` (`TEST_GROUPS`); every `*_test.jl` file must 
  be in a group. Inside a `@testset`, nested functions share its locals, so don't reuse names.

### Performance

- Benchmark: ESR (`include("test/lattices/esr.jl")`, `ring`, 4,891 elements), 1 and 10 particles, 
  after a first `track!` so the Bunch has its reference. Timings drift ±0.5 ms between processes: 
  alternate A/B runs (`git stash`/file swaps) at least twice, use the minimum.
- Identical code compiled as separate types differs by up to 7-10% (code placement), and absolute 
  times of the same code drift 5-8% between sessions: compare only runs alternated within one 
  session, report mean ± standard error (8 fresh processes per side resolve ~1%), and call 
  differences under 2σ not established. Variants that can be loaded together (e.g. callbacks) 
  are compared in one process with several copies each (distinct wrapper types, interleaved in 
  random order): about a minute instead of 20 for fresh processes. Check that no other process 
  uses a core (a hung process once ran through a day of benchmarks).
- Tools: split the cost into unpacking ("front") and chain building plus kernels ("back") by 
  redefining `universal!` with the same signature as a no-op; `Profile` flat output with `C=true`, 
  attributing `ijl_apply_generic` samples to the first Julia caller to find dynamic dispatch; JET 
  `@report_opt target_modules=(ext, BeamTracking) universal!(…)` with real arguments per element kind.
- `test/performance_test.jl` (core group) has the hardware-independent regression checks: 
  allocations of `track!` independent of the number of particles, allocation upper bounds per 
  Julia version (update them when allocations drop or for new Julia versions), JET `@test_opt` on 
  a drift's `universal!`, and timing ratios on the same machine. It cannot catch a uniform slowdown 
  with unchanged allocations; that needs a same-machine comparison of absolute timings:
- Compile cost (for changes to inlining, kernels or the kernel chain): the time of the first 
  `track!` in a fresh process (ESR, and a line with every tracking method), and the SciBmad 
  precompile workload with `precompile_workload = true` in a separate environment whose compiled 
  caches go to a scratch depot (`JULIA_DEPOT_PATH=<scratch depot>:~/.julia`, delete 
  `<scratch depot>/compiled` before each run), under `/usr/bin/time -l` (wall time, maximum 
  resident set size) plus the size of `compiled/v1.10/SciBmad/*.dylib`. Do not turn the workload 
  on in the environments used otherwise.
- `benchmark/benchmarks.jl` (`SUITE`, BenchmarkTools) and `.github/workflows/Benchmark.yml` 
  (AirspeedVelocity.jl: PR vs base on the same runner, results in the job summary). Locally: 
  `include("benchmark/benchmarks.jl"); run(SUITE)`.

## Beamlines facts

- Tracking methods live in Beamlines and hold only integrator settings: `DriftKick`, `MatrixKick`, 
  `BendKick`, `SolenoidKick` (`order`, `opt_scheme`), `Implicit` (also `use_newton`), `Exact`, 
  `SaganCavity`, `RK4`. There is no default: kind constructors choose one (Solenoid/RFCavity/
  CrabCavity → SolenoidKick, SBend → BendKick, Quadrupole → MatrixKick, Sextupole/Octupole/
  Multipole/Drift/kickers → DriftKick, Marker/BPM/Patch/Map and zero length → Exact, 
  BeamBeam → Implicit).
- Element settings in `UniversalParams`: `n_steps`/`ds_step` (per slice, one independent 
  variable), `n_slices`, `fringe_at`, `fringe_in`, `fringe_out` (`Union{Nothing,HardEdge}`, the
  models; `fringe_at` the ends that use them), `rad_damping`, `rad_fluctuations`; IBS in 
  `IBSParams` (`ibs_model::IBSModel.T`). Setting `L = 0` switches to `Exact()`.
- Every element in a `Beamline` is an `InheritParams` child of the element it was made from. 
  Setting a property on a child writes to the shared parent; only a group put in the child's 
  `pdict` overrides.
- `BMultipoleParams{T,N}` stores `SizedVector`s with one eltype for all strengths and tilts, so 
  once one is a `DefExpr{T}`, the constant ones are wrapped as `DefExpr`s of the promoted type. 
  `DefExpr(f)` infers `T` with `Base.promote_op` (so `DefExpr(()->a)` with a non-`const` global `a`, 
  or `DefExpr(c->c.k)`, is a `DefExpr{Any}`, and makes them all `DefExpr{Any}`); with an explicit 
  `DefExpr{Float64}(…)` (or an inferable return type) they are all `DefExpr{Float64}`. `deval` of 
  a group with `DefExpr`s builds a new group (copying such arrays); of a group without any, it 
  returns the group itself (statically for concretely typed fields, by an `isa DefExpr` check for 
  untyped ones), so never mutate a `deval`ed group.
- `rawget(ele_or_group, key)` (exported, like `deval`) returns an independent variable as stored 
  (e.g. the `DefExpr`), defined per parameter group with a default for `AbstractParams`; dependent 
  ones (e.g. `Kn1L`/`Bn1` when `Kn1` was set last, `ds_step` when `n_steps` was set, `E_ref` when 
  `p_over_q_ref` was set, `s`) error and name the independent variable. A raw dependent quantity 
  would be stale as soon as another independent variable it uses changes (e.g. `p_over_q_ref` for `Bn1`).
- Energy conversions (`E_to_R`, `R_to_v`, `pc_to_R`, delta conversions, …) are in Beamlines 
  (unexported). BeamTracking has `beta_gamma_to_v` and unexported
  `R_to_gamma` (`src/csr/tracking.jl`, bitwise equal to
  `Beamlines.R_to_E(sp, R) / massof(sp)`).
- AtomicAndPhysicalConstants: `gyromagnetic_anomaly` is `NaN` for atomic species (spin tracking 
  gives NaN); `Species` equality compares every field.

## CSR (`src/csr/`, `src/kernels/csr_kick.jl`, `csr_bl.jl`)

Moved from CSR.jl (archived) and split into three layers. Every
difference from Bmad is behind `bmad_compat`. User documentation: the
`CSRSettings` docstring.

- Three-layer split:
  1. **Standalone 1D solver (`src/csr/`, no `Beamlines`)**: types
     (`types.jl`), pure scalarization (`scalar.jl`: `csr_scalar`,
     `scalar_array`), `utils/*`, `geometry.jl`, `binning.jl`,
     `tables.jl`, `kick.jl`, `kernels/*`. Exported from `BeamTracking`:
     `CSRSettings`, `CSRGeometry`, `CSRElementInfo`, `CSRSegments`,
     `CSRBins`, `planar_survey`, `csr_bin_particles`, `csr_kick_point`,
     `csr_wake_table`, `csr_image_table`, `csr_binned_kick`,
     `csr_kick_coef`, `csr_step_result`.
  2. **Tracking & kick layer (`src/kernels/csr_kick.jl`,
     `src/csr/tracking.jl`, no `Beamlines`)**: particle kick kernel
     (`csr_pz_kick!`, `csr_dpz`, `csr_table_array`), unexported
     `R_to_gamma`, bunch/state helpers (`csr_state`, `macro_weights`,
     `bunch_centroid`, `csr_charges`, `csr_centroid_start`,
     `csr_init_state`), slice kick policy (`csr_should_kick`, lazy
     `enabled` predicate), and `csr_table`.
  3. **Thin Beamlines extension
     (`ext/BeamTrackingBeamlinesExt/csr_bl.jl`)**: `Beamlines.scalarize`
     forwarders, Beamlines parameter unpacking (`csr_group`,
     `CSR_TRACKED_GROUPS`, `csr_time_dependent`, `csr_ref_curvature`,
     `csr_ref_exit`), Beamline survey & centroid `track!` driver
     (`csr_setup`), and prepared glue (`CSRSetupAtCall`, `run!`).
- Path: `csr_setup` (survey, charges, and unless replaying the centroid
  orbit and geometry; per `track!` call; in `prepare` once, with the
  `CSRSetupAtCall` first chain renewing the charges at each call, or the
  whole setup if the reference or an element parameter depends on time)
  -> per slice `csr_should_kick` (in `unpack_bl.jl`) -> `csr_pz_kick!`
  pushed first in the chain, with the table from `csr_table` (a
  `PreParameter` when preparing) -> `csr_binned_kick` (binning on the
  bunch's device, tables on CPU threads, convolution).
- CSR works host-side between launches; the kernel only interpolates the
  table. `csr = nothing` must leave `track!` and `prepare` unchanged
  (bitwise snapshot).
- Scalarize at the entry points only (`csr_scalar` / `scalar_array` in
  `csr_binned_kick`, `csr_bin_particles`, `CSRGeometry`,
  `csr_kick_point`, `csr_dpz`); the kick changes only the value of `pz`.
- Deposit: CPU chunks of 4096 particles summed in chunk order; tables in one lag block per
  thread (`Threads.nthreads()`): the tables do not depend on the block count (searches end on the
  same bracket whatever the warm start; tested), so CPU results are independent of the
  thread count. Fewer blocks are cheaper (warm starts, shared quadrature nodes). GPU
  group-local bins with atomics (last bits vary).
- Read element parameters with `csr_group` (applies `ignore_params`, as `_track!`), not
  `ele.X`.
- Source search: the path-length excess of whole elements between source and kick
  (`middle_excess`) comes from per-segment sums (`CSRSegments` in `CSRGeometry.seg`, segments
  of chord angles within `CSR_SEGMENT_PHI = 0.05` rad of a reference): one `sincos` per
  segment instead of one per element, by an exact angle-addition identity (round-off only:
  ~eps (α² + φ²) L; ESR wake tables within 5e-13 of the element loop, 6.2x faster). A single
  reference angle for the whole line (prefix sums) lost precision near straights (2.8e-5 in
  image tables on ESR). Falls back to the element loop for `bmad_compat`, backsteps and angles
  near π/2.
- Image tables (`bin_integrate`, i.e. not `bmad_compat`): the hat moments are integrated
  over the source position (`image_interval_moments`: lattice element by element, the
  infinite drifts by distance), not the lag: the lag-domain Simpson
  fallback (used for zero-length elements) missed the forward-cone
  spikes and the cancellation of wiggler elements (~1e-4 of each): a parallel-plate
  wiggler had Re Z of 361/529 Ω below the cutoff (80/158 periods), now 0.3/0.6 Ω at
  k = 5 /m. Element tolerance 1e-8 relative to its own integral.
- Free-space wake bins (not `bmad_compat`; `wake.jl`): integrated in t = u^(1/3) between
  breakpoints around the forward-cone peaks of `I_csr` and at element entrances (kinks of the
  integrand). Bin 1's rest (`I_csr_integral`) by `quadgk` to 1e-8 of ∫|I_csr|, bins 2-4 and
  later bins with a breakpoint by GL8, the others by GL4 (QuadGK is a runtime dependency).
  A peak is ~1/γ wide in θ_sl but can be < 1% of a bin in lag, with slowly falling tails, so
  one breakpoint at its centre is not enough: breakpoints are where γθ_sl crosses 0, ±0.3,
  ±0.9, ±2.7, ... (signed: |θ_sl| between samples hides a crossing pair), and at minima of
  |θ_sl|. On the infinite upstream drift θ_sl falls to 0 without reaching it; there the levels
  have a closed form. 240 kick points (bends, chicane, short line, wiggler; γ 100 to 2e4)
  against dense `quadgk`: worst bin 7.1e-5 of the largest. Previous rules: zeros of θ_sl only
  5e-2 (above 1e-3 at half of the chicane kick points), 8-interval Simpson 8.7e-2. Ratio 2
  or GL4 everywhere: no better or worse (1.6e-4 to 2e-3). Against Saldin et al. single bins
  near the peak differ by up to 8.5e-3: their small-angle lag Rφ³/6 (the code agrees with
  the exact R(φ - sin φ) to 1e-6). The peak search samples whole
  elements: sampling only the part inside a block's lag range made tables depend on the
  thread count (5e-5; the block-count test has that case now). Source searches warm-start
  at the previous node, also inside `quadgk` (the search walks either way; bitwise equal,
  bin 1 2-8x faster). Cost: far-field wiggler test pass 30.0 -> 40.5 s at -t1.
  Bin 1 runs in its own task beside the other lags, and `quadgk` stops at 1000 evaluations
  per panel (`CSR_BIN1_MAXEVALS`): where bin 1 is round-off (off-axis centroid: entrance of
  the first bend, drifts far downstream) its tolerance cannot be met, and with the previous
  cap of 1e5 one kick took 11 ms on the chicane and 1-7 s in the exit drifts of a wiggler.
  Panels above round-off need ≤ ~400. Not bitwise against the old cap (bins of ~1e-16 change;
  pz by ≤ 4e-18); an on-axis centroid does not show any of this.
- Wiggler tests (`test/csr/wiggler_test.jl`, lattices `test/lattices/wigglers.jl` from the
  papers, helpers in `test/csr/utils.jl`): Wu et al. (2003) G(ζ) and its long-range mean
  (low-frequency Re Z), the far-field lobe vs Stupakov & Zhou (2010), the code's work over
  wiggler + 1 km drift vs the far-field radiated energy (`farfield_ReZ`, Jackson 14.67), the
  1D kernel vs the exact Liénard–Wiechert field, and the plate resonance. Findings: theory
  ∝ θ0² must use the model orbit's own K (`wiggler_K_eff`, 0.997 K at 32 pieces per period;
  0.95 K at 8); S&Z's free-space formula (v_z = c) gives only the wide-angle lobe, the code
  matches the full far field; between plates the resonance needs many image layers (cooler,
  20 periods: 16/32/64/128 layers 11.72/11.37/11.24/11.193 GHz vs S&Z 11.191). Open: k = 500
  /m 4% above the far field (cooler), resonance peak height 6.5% above S&Z.
- Geometry: one cubic chord spline per element. Validated against Saldin et al., NIM A 398
  (1997) 373 and Sagan et al., PRST-AB 12, 040703 (2009) (kernels to the papers' own
  approximation error; shielded steady state 0.15-0.43%): the spline adds no measurable error
  up to ~0.1 rad per bend element, ~0.5% at 0.2 rad, up to 88% near the entrance of a
  0.67 rad element (user decision: documented limit, no splitting in `csr_setup`).
- SIMD vs `use_KA`/scalar loop: not bitwise once pz varies (the bend kernels, ~1e-16, also
  without CSR); compare the KA path with its own recorded kicks applied by hand.
- Tests: group `csr` (`test/csr/`); `test/csr/standalone_test.jl` tests
  `csr_scalar`, `R_to_gamma`, `csr_should_kick`, Layer 2, and a
  subprocess check without `Beamlines`; `csr_kick!` in
  `test/csr/utils.jl` is a test helper. Changes to results need bitwise
  before/after snapshots of kicks, tables and tracking.
- Cost (Apple M1 Pro, Julia 1.13, chicane, 56 kicks, `n_bin = 100`; Dec 13 2026), ms per pass
  at 10^3/10^4/10^5 particles: 41/64/316 at -t1, 24/44/193 at -t8 (without CSR, -t1:
  1.1/9.9/101). Metal, 10^6 Float32 particles: 261 ms (22 without CSR).
- Untested: the KernelAbstractions kernels (CPU runs host loops; GPU kernels only on Metal
  with KA 0.10), CUDA; the GPU deposit's group memory (`2 n_bin` floats) limits `n_bin`
  (not checked). Not supported: `Branch` tracking, bends
  out of the horizontal plane.

## Status (Nov 2026)

The restructured extension (`n-slices`), Beamlines 0.12 and `followups2` (Float32 time dependence 
and batches, also on Metal; Dual/TPS element lengths; one RF phase convention for all cavity 
methods) are merged. Branch `noinline2`: integrators with one kernel call site (`integrate_steps!`, 
see "Performance rules"); it replaces the old `noinline` branch (PR #365).

ESR, Julia 1.10, Apple M4, per turn (Nov 2026, branch `prepare`): `track!` 1 particle 3.2 ms 
(3.26 MB allocated); prepared (`prepare`, as SciBmad's `track`/`dynamic_aperture` use it) 1/10/
100/1000 particles 0.50/1.3/8.0/75 ms (Float32 1000: 36 ms), ramp 1.0 ms, per-particle ramp 1.7 ms 
for one particle. Older: `main` 18.8 ms → 3.9 ms (`noinline2`)

Open items:
- SaganCavity does not support a ramped reference (`rf_step_calc` rounds a time dependent 
  `omega`, and the reference energy change between Beamlines would need ramp semantics).
- Further compile-size reductions (not done): every kernel chain is compiled twice for primitive 
  types (explicit SIMD loop and the scalar remainder loop); the remainder could use a masked SIMD 
  step. Of the 315 MB SciBmad binary, at most ~70 MB is tracking code (with no kernel inlined at all 
  it is 245 MB), the rest is SciBmad's own workload.
- Radiation fluctuations (`rad_fluctuations`) allocate 4 times per particle without explicit SIMD 
  (also on `main` before `noinline2`).
- Remaining unpacking costs (ESR profile, before `_whole_element`, which removed most of the first): the `_SliceUniversalParams` construction (dynamic 
  type with runtime type parameters) ~11%, data-dependent unions after the barrier ~6% (fixing 
  them must not slow down general multipoles), the barrier dispatch ~5%. `deval` of a parameter 
  group without any `DefExpr` returns the group itself (~4 ns; it used to rebuild it, 50 ns for 
  `UniversalParams` and array copies for `BMultipoleParams`).
- Per-particle ramp: mostly per-particle evaluation of time-function chains. Making all strengths 
  one common `TimeDependentParam` type halves setup but makes normalized strengths `Vec`s in the 
  kernels (30% slower for 1000 particles), so it was not done.
- Possibly: error in `resolve_reference!` for spin tracking of species with a `NaN` anomaly.
- The pre-restructuring code differs from the current one by ~2e-10 after one ESR turn from a 
  nonzero start: only in the RF cavities, which it integrated at order 2 (`SciBmadStandard`); 
  `RFCavity` now defaults to `SolenoidKick` (order 4). With `DriftKick(order=2)` the results are 
  bitwise equal; order 4 is converged to ~1e-17 per cavity, order 2 was off by ~1e-11.

## Topic files (`agents/`)

| File | Read when working on |
|---|---|
| `agents/body.md` | the `body` builders of `ext/BeamTrackingBeamlinesExt/`: arguments, strengths, edge cases, normalization |
| `agents/kernels.md` | the kernels in `src/`, Float32 accuracy, kernel chains, `prepare` and prepared tracking (turns, threads) |
| `agents/performance.md` | the hot path, SIMD lanes, GPU launches, callbacks, compile cost, package image size |
