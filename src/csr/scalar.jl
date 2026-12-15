# Entry-point scalarization of the CSR solver: the solver computes in
# real numbers, so ForwardDiff Duals and GTPSA TPSs passed to it are
# replaced by their values (no derivatives through CSR).

"""
    csr_scalar(x)

Value of `x` with derivative parts removed: a ForwardDiff `Dual` is
unwrapped at every nesting level, a GTPSA TPS gives its scalar part,
arrays are processed elementwise (a new array), `CSRElementInfo` and
`CSRGeometry` field by field (`geom` itself, no copy, for an
`AbstractFloat` number type); any other value is returned unchanged.
Floor positions (NamedTuples) are scalarized with
`map(csr_scalar, f)`.

# Arguments
- `x`: a number, array, `CSRElementInfo` or `CSRGeometry`.

# Returns
- `x` with real numbers.
"""
csr_scalar(x) = x
csr_scalar(x::ForwardDiff.Dual) = csr_scalar(ForwardDiff.value(x))
csr_scalar(x::TPS) = csr_scalar(TPSAInterface.scalar(x))
csr_scalar(x::AbstractArray) = csr_scalar.(x)

csr_scalar(e::CSRElementInfo) =
  CSRElementInfo(csr_scalar(e.L),
                 csr_scalar(e.g),
                 map(csr_scalar, e.ref_floor0),
                 map(csr_scalar, e.ref_floor1),
                 map(csr_scalar, e.floor0),
                 map(csr_scalar, e.floor1),
                 csr_scalar(e.theta_chord),
                 csr_scalar(e.L_chord),
                 csr_scalar.(e.spline),
                 csr_scalar(e.dL_s))
csr_scalar(geom::CSRGeometry{<:AbstractFloat}) = geom
csr_scalar(geom::CSRGeometry) =
  CSRGeometry(map(csr_scalar, geom.start),
              map(csr_scalar, geom.ele),
              geom.bmad_compat)

"""
    scalar_array(x)

Entry-point scalarization of an array of numbers: `x` itself (no
copy) for elements of an `AbstractFloat` type, else `csr_scalar.(x)`
(a new array of the scalarized elements).

# Arguments
- `x`: array of numbers (e.g. `z`, `q`, `L`, `centroid`).

# Returns
- an array of real numbers.
"""
scalar_array(x::AbstractArray{<:AbstractFloat}) = x
scalar_array(x::AbstractArray) = csr_scalar.(x)
