module BeamTracking
using GTPSA,
      ReferenceFrameRotations,
      StaticArrays, 
      SIMD,
      SIMDMathFunctions,
      HostCPUFeatures,
      Unrolled,
      MacroTools,
      Adapt,
      Accessors,
      SpecialFunctions,
      AtomicAndPhysicalConstants,
      Random,
      EnumX,
      Statistics,
      LinearAlgebra,
      TPSAInterface,
      ForwardDiff

using KernelAbstractions
import Atomix
using QuadGK: quadgk, gauss

import GTPSA: sincu, sinhcu

export Species
export Bunch, State, ParticleView, Time, TimeDependentParam, BatchParam
export TrackPoint, transforms_out!, transforms_in!
export track!
export CSRSettings, CSRGeometry, CSRElementInfo, CSRSegments, CSRBins
export planar_survey, csr_bin_particles, csr_kick_point,
       csr_wake_table, csr_image_table, csr_binned_kick,
       csr_kick_coef, csr_step_result

include("utils/float32.jl")
include("utils/coord_transforms.jl")
include("utils/math_simd.jl")
include("utils/quaternions.jl")
include("utils/z_to_time.jl")
include("utils/beam_statistics.jl")
include("utils/ibs_integrals.jl")
include("utils/random.jl")

include("types.jl")
include("time.jl")
include("batch.jl")
include("callbacks.jl")
include("kernels/ramp_P0.jl")
include("kernel.jl")

include("kernels/kernel_utils.jl")
include("kernels/alignment.jl")
include("kernels/aperture.jl")
include("kernels/bend_kick.jl")
include("kernels/drift_kick.jl")
include("kernels/map.jl")
include("kernels/multipole.jl")
include("kernels/patch.jl")
include("kernels/quadrupole_kick.jl")
include("kernels/radiation.jl")
include("kernels/rfcavity_kick.jl")
include("kernels/sagan_cavity.jl")
include("kernels/solenoid_kick.jl")
include("kernels/spin.jl")
include("kernels/transforms.jl")
include("kernels/integrators.jl")
include("kernels/ibs_kick.jl")
# 1D CSR solver and tracking layer (src/csr/, src/kernels/csr_kick.jl;
# Beamlines unpacking is in ext/BeamTrackingBeamlinesExt/csr_bl.jl)
include("csr/types.jl")
include("csr/scalar.jl")
include("kernels/implicit.jl")
include("kernels/thin.jl")
include("kernels/fringe.jl")
include("kernels/elsep.jl")

include("fields.jl")
include("kernels/runge_kutta.jl")

include("utils/find_stuff.jl")

# The rest of the CSR solver and tracking layer (after the tracking
# code, where the extension included it)
include("csr/utils/math.jl")
include("csr/utils/backend.jl")
include("csr/utils/spline.jl")
include("csr/utils/floor.jl")
include("csr/utils/chord_coordinates.jl")
include("csr/utils/root_finding.jl")
include("csr/utils/image_layers.jl")
include("csr/utils/kick_setup.jl")
include("csr/geometry.jl")
include("csr/binning.jl")
include("csr/tables.jl")
include("csr/kick.jl")
include("csr/kernels/binning.jl")
include("csr/kernels/source_point.jl")
include("csr/kernels/wake.jl")
include("csr/kernels/image_charges.jl")
include("csr/kernels/convolve.jl")
include("csr/kernels/kick.jl")
include("kernels/csr_kick.jl")
include("csr/tracking.jl")

# Empty tracking method to be imported+implemented by package extensions
function track! end

end
