module KPMruCUDAExt

using KPMru
using CUDA
using CUDA.CUSPARSE
using SparseArrays
using LinearAlgebra

available() = CUDA.functional() && !isempty(CUDA.devices())
device_type(x, T) = T === nothing || !isconcretetype(T) ? eltype(x) : T
to_device(x::SparseMatrixCSC, T) = CuSparseMatrixCSR{device_type(x, T)}(x)
to_device(x::Array, T) = CuArray{device_type(x, T)}(x)

function KPMru.maybe_to_device(x::CuArray, T=nothing)
    return device_type(x, T) === eltype(x) ? x : T.(x)
end

function KPMru.maybe_to_device(x::CuSparseMatrixCSR, T=nothing)
    device_type(x, T) === eltype(x) && return x
    y = similar(x, T)
    nonzeros(y) .= nonzeros(x)
    return y
end

KPMru.maybe_to_host(x::CuArray) = Array(x)
KPMru.maybe_to_host(x::Union{CuSparseMatrixCSC, CuSparseMatrixCSR}) = SparseMatrixCSC(x)

# --- CUDA-specialized algorithm overloads (kept out of CPU default path) ---

function KPMru.chebyshevT_xn(x_grid::CuArray{T, 1} where {T <: KPMru.dt_num}, n_grid::CuArray{Int64, 1})
    Nx = length(x_grid)
    Nn = length(n_grid)
    T_xn = similar(x_grid, Nx, Nn)
    @cuda threads=(16, 16) blocks=(8, 8) chebyshevT_xn_cuda!(x_grid, n_grid, T_xn, Nx, Nn)
    return T_xn
end

function chebyshevT_xn_cuda!(x_grid, n_grid, T_xn, Nx, Nn)
    index0_m = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    index0_n = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    stride_m = blockDim().x * gridDim().x
    stride_n = blockDim().y * gridDim().y
    for nx = index0_m:stride_m:Nx
        for nn = index0_n:stride_n:Nn
            @inbounds T_xn[nx, nn] = KPMru.chebyshevT_cu(n_grid[nn], x_grid[nx])
        end
    end
    return nothing
end

function KPMru.chebyshev_lin_trans(x_grid::CuArray, n_grid::CuArray, mu_tilde::CuArray)
    Nx = length(x_grid)
    Nn = length(n_grid)
    y = complex(x_grid) * 0
    @cuda threads=32 blocks=16 chebyshev_lin_trans_cuda!(x_grid, n_grid, mu_tilde, Nx, Nn, y)
    return y
end

function chebyshev_lin_trans_cuda!(x_grid, n_grid, mu_tilde, Nx, Nn, y)
    index0 = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x
    for nx = index0:stride:Nx
        for nn = 1:Nn
            y[nx] += KPMru.chebyshevT_cu(n_grid[nn], x_grid[nx]) * mu_tilde[nn]
        end
    end
    return nothing
end

function KPMru.chebyshev_iter!(H,
                        ψviews::Array{T} where {T <: CuArray},
                        n::Int64)
    for i in 3:n
        KPMru.chebyshev_iter_single!(H, ψviews[i-2], ψviews[i-1], ψviews[i])
    end
end

function KPMru.chebyshev_iter_single!(H, V_all::CuArray, i_pp_in::Int64, i_p_in::Int64)
    V_p_in = @view V_all[:, :, i_p_in]
    V_out = @view V_all[:, :, i_pp_in]
    KPMru.chebyshev_iter_single!(H, V_out, V_p_in)
    return nothing
end

function KPMru.chebyshev_iter_single!(H, V_pp_in::CuArray, V_p_in::CuArray)
    mul!(V_pp_in, H, V_p_in, 2.0+0im, -1.0+0im)
    return nothing
end

function KPMru.chebyshev_iter_single!(H, V_all::CuArray, i_pp_in::Int64, i_p_in::Int64, i_out::Int64)
    (@view V_all[:, :, i_out]) .= (@view V_all[:, :, i_pp_in])
    KPMru.chebyshev_iter_single!(H, V_all, i_out, i_p_in)
end

function KPMru.chebyshev_iter_single!(H, V_pp_in::CuArray, V_p_in::CuArray, V_out::CuArray)
    V_out .= V_pp_in
    KPMru.chebyshev_iter_single!(H, V_out, V_p_in)
end

function KPMru.chebyshev_iter_wrap!(H,
                             ψviews::Array{T} where {T <: CuArray},
                             n::Int64)
    KPMru.chebyshev_iter_single!(H, ψviews[n-1], ψviews[n], ψviews[1])
    KPMru.chebyshev_iter_single!(H, ψviews[n], ψviews[1], ψviews[2])
end

function KPMru.broadcast_dot_reduce_avg_2d_1d!(target::Union{Array, SubArray},
                                             Vls::Array{T, 1} where {T<:CuArray{Ts, 2} where Ts},
                                             Vr::CuArray{T, 2} where T,
                                             NR::Int64, NCcols::Int64;
                                             NC0::Int64=1, NCstep::Int64=1)
    for i in NC0:NCstep:NCcols
        target[i] = dot(Vls[i], Vr) / NR
    end
    return nothing
end

function KPMru.broadcast_dot_1d_1d!(target::Union{Array, SubArray},
                                  Vl::CuArray,
                                  Vr::CuArray,
                                  NR::Int64,
                                  alpha::Number=1.0,
                                  beta::Number=0.0)
    for NRi in 1:NR
        target[NRi] = (dot(view(Vl, :, NRi), view(Vr, :, NRi)) * alpha + beta)
    end
    return nothing
end

function KPMru.broadcast_dot_1d_1d!(target::Union{Array, SubArray},
                                  Vl::CuArray,
                                  Vr::CuArray,
                                  NR::Int64,
                                  alpha::Number,
                                  beta::CuArray)
    for NRi in 1:NR
        target[NRi] = (dot(view(Vl, :, NRi), view(Vr, :, NRi)) * alpha) + beta[NRi]
    end
    return nothing
end

function KPMru.broadcast_dot_1d_1d!(target::Union{Array, SubArray},
                              Vl_arr::Array{T} where {T <: CuArray},
                              Vr_arr::Array{T} where {T <: CuArray};
                              alpha::Number=1.0,
                              beta=0.0)
    target .= dot.(Vl_arr, Vr_arr)
    target .*= alpha
    target .+= KPMru.maybe_to_host(beta)
    return nothing
end

function KPMru.Γnmμnmαβ(μtilde::CuArray, ε::Float64, NC::Int64)
    temp_result = copy(μtilde)
    @cuda threads=(16, 16) blocks=(8, 8) gamma_nm_mu_nm_ab_kernel!(ε, NC, temp_result)
    return sum(temp_result)
end

function gamma_nm_mu_nm_ab_kernel!(ε, NC, temp_result)
    index0_m = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    index0_n = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    stride_m = blockDim().x * gridDim().x
    stride_n = blockDim().y * gridDim().y
    for m = index0_m:stride_m:NC
        for n = index0_n:stride_n:NC
            @inbounds temp_result[m, n] *= KPMru.Γnm_cu(m-1, n-1, ε)
        end
    end
    return nothing
end

function KPMru.broadcast_assign!(y_all::CuArray, y_all_views, x::CuArray, c_all::CuArray, idx_max::Int)
    block_count_x = cld(cld(length(x), 32), 512)
    block_count_y = idx_max
    CUDA.@sync @cuda threads=512 blocks=(block_count_x, block_count_y) cu_broadcast_assign!(y_all, x, c_all)
    return nothing
end

function cu_broadcast_assign!(y_all, x, c_all)
    index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x
    c_idx = blockIdx().y
    x_l = length(x)
    for i = index:stride:x_l
        @inbounds y_all[i + (c_idx - 1) * x_l] += x[i] * c_all[c_idx]
    end
    return nothing
end

end # module
