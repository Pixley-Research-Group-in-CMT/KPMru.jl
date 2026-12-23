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
maybe_to_host(x::Union{Array, SparseMatrixCSC, SubArray, Number}) = x

function maybe_on_device_rand(args...)
    ext = _cuda_extension()
    return ext === nothing ? rand(args...) : ext.CUDA.rand(args...)
end

function maybe_on_device_zeros(args...)
    ext = _cuda_extension()
    return ext === nothing ? zeros(args...) : ext.CUDA.zeros(args...)
end

on_host_rand(args...) = rand(args...)
on_host_zeros(args...) = zeros(args...)
