using Random
using SparseArrays
using LinearAlgebra
using Logging

# Julia loads the extension only when both packages have been loaded.
function _cuda_extension()
    ext = Base.get_extension(@__MODULE__, :KPMruCUDAExt)
    return ext !== nothing && ext.available() ? ext : nothing
end

"""
Return true when the CUDA extension is loaded and a GPU is available.
"""
whichcore() = _cuda_extension() !== nothing

"""
    maybe_to_device(x, expect_eltype=nothing)

With an active CUDA device, transfer dense arrays to GPU memory and sparse
CSC matrices to GPU CSR storage. A concrete `expect_eltype` requests a
conversion on the GPU path. Otherwise the element type is preserved.
CPU-only calls return the original array without casting. `SubArray`
views pass through unchanged.
"""
function maybe_to_device(x::Union{Array, SparseMatrixCSC}, expect_eltype=nothing)
    ext = _cuda_extension()
    if ext !== nothing
        return ext.to_device(x, expect_eltype)
    end
    if !(eltype(x) <: something(expect_eltype, dt_num))
        @warn "Unexpected element type $(eltype(x)). Leaving the CPU array unchanged."
    end
    return x
end

maybe_to_device(x::SubArray, expect_eltype=dt_num) = x
"""
    maybe_to_host(x)

Copy a CUDA array to a Julia `Array` or a CUDA CSR/CSC matrix to
`SparseMatrixCSC`. Host arrays, numbers and `SubArray` views are returned
unchanged. Materialize a device view before calling if a host copy is needed.
"""
maybe_to_host(x::Union{Array, SparseMatrixCSC, SubArray, Number}) = x

"""
    maybe_on_device_rand([T,] dims...)

Allocate random values with `CUDA.rand` on an active GPU or `rand` on CPU.
Pass the element type explicitly, for example
`KPMru.maybe_on_device_rand(Float64, NH, NR)`, for consistent precision.
"""
function maybe_on_device_rand(args...)
    ext = _cuda_extension()
    return ext === nothing ? rand(args...) : ext.CUDA.rand(args...)
end

"""
    maybe_on_device_zeros([T,] dims...)

Allocate a zero-filled array with `CUDA.zeros` on an active GPU or `zeros`
on CPU. Pass an explicit element type for consistent precision, for example
`KPMru.maybe_on_device_zeros(ComplexF64, NH, NR)`.
"""
function maybe_on_device_zeros(args...)
    ext = _cuda_extension()
    return ext === nothing ? zeros(args...) : ext.CUDA.zeros(args...)
end

on_host_rand(args...) = rand(args...)
on_host_zeros(args...) = zeros(args...)
