# CSR (ported from CSR.jl): the standalone solver and tracking layer
# live in BeamTracking (CSR = BeamTracking); Beamlines unpacking and
# prepare live in the Beamlines extension (BTBL).
const CSR = BeamTracking
const BTBL = Base.get_extension(BeamTracking,
                                :BeamTrackingBeamlinesExt)
using BeamTracking: dspline_len

include("csr/utils.jl")

@testset "CSR" begin
  include("csr/standalone_test.jl")
  include("csr/geometry_test.jl")
  include("csr/binning_test.jl")
  include("csr/wake_test.jl")
  include("csr/kick_test.jl")
  include("csr/kernels_test.jl")
  include("csr/shielding_test.jl")
  include("csr/tps_collective_test.jl")
  include("csr/type_stability_test.jl")
  include("csr/input_checks_test.jl")
  include("csr/track_test.jl")
  include("csr/track_cases_test.jl")
  include("csr/track_edge_cases_test.jl")
  include("csr/wiggler_test.jl")
end
