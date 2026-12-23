using KPMru, Serialization, Test
include("../numerical_fixtures.jl")

length(ARGS) == 2 && ARGS[1] in ("cpu", "gpu") ||
    error("Usage: parity.jl cpu|gpu REFERENCE_PATH")
const gpu = ARGS[1] == "gpu"
if gpu
    import CUDA
    CUDA.functional() || error("A functional CUDA device is required")
    CUDA.allowscalar(false)
    @test Base.get_extension(KPMru, :KPMruCUDAExt) !== nothing
    @show VERSION pkgversion(CUDA) CUDA.name(CUDA.device())
end

function compare(label, actual, expected)
    @test size(actual) == size(expected)
    println(label, " max absolute error = ", maximum(abs, actual .- expected))
    # Full-basis ComplexF64 traces have only roundoff and reduction-order error.
    @test all(isapprox.(actual, expected; atol=1e-12, rtol=1e-10))
end

function spectral(s, energies, a)
    (; T, Ja, NH, NC) = s
    mu1 = real.(tr.(T)) ./ NH
    mu2 = [tr(tm * Ja * tn * Ja) / NH for tn in T, tm in T]
    F(E) = sum((n == 0 ? 1 : 2) * KPMru.JacksonKernel(n, NC) *
               cos(n * acos(E/a)) * T[n+1] for n in 0:NC-1)
    dos = [real(tr(F(E))) / (NH * pi * sqrt(a^2 - E^2)) for E in energies]
    dc = [tr(F(E) * Ja * F(E) * Ja) / (NH * a) for E in energies]
    return (; mu1, dos, mu2, dc)
end

function calculate(s, energies, a)
    (; NH, NC) = s
    H, J, psi = sparse(s.H), sparse(s.Ja), s.psi
    if gpu
        H, J, psi = KPMru.maybe_to_device.((H, J, psi))
        @test psi isa CUDA.CuArray{ComplexF64}
        @test KPMru.maybe_to_host(psi) == s.psi
        for (op, original) in ((H, s.H), (J, s.Ja))
            @test op isa CUDA.CUSPARSE.CuSparseMatrixCSR{ComplexF64}
            host = KPMru.maybe_to_host(op)
            @test host isa SparseMatrixCSC
            @test host == original
        end
        grid = KPMru.chebyshevT_xn(CUDA.CuArray(energies), CUDA.CuArray(collect(0:NC-1)))
        @test eltype(grid) == Float64
        compare("GPU Chebyshev grid", Array(grid), cos.(acos.(energies) .* (0:NC-1)'))
        work = KPMru.maybe_on_device_zeros(ComplexF64, NH, NH, 3)
        @test work isa CUDA.CuArray{ComplexF64,3}
        work[:, :, 1] = psi
        mul!(view(work, :, :, 2), H, psi)
        KPMru.chebyshev_iter_single!(H, work, 1, 2, 3)
        compare("GPU recurrence", Array(work)[:, :, 3], s.T[3])
        # Legacy calls must still dispatch to the CUDA extension.
        KPMru.chebyshev_iter_single(H, work, 2, 3, 1)
        compare("GPU legacy recurrence", Array(work)[:, :, 1], s.T[4])
        target = fill(2.0 + 0im, 3)
        KPMru.broadcast_dot_reduce_avg_2d_1d!(target, [psi, psi, psi], psi, NH, 3; NC0=2, NCstep=2)
        @test target == [2, 1, 2]
    end
    mu1 = KPMru.kpm_1d(H, NC, NH; psi_in=psi)
    _, dos = KPMru.dos(mu1, a; E_grid=energies, N_tilde=length(energies))
    mu2 = KPMru.kpm_2d(H, J, J, NC, NH, NH; psi_in=psi)
    dc = [KPMru.dc_cond_single(mu2, a, E) for E in energies]
    differential = KPMru.d_dc_cond(mu2, a, energies)
    # Real sparse operators with complex workspaces exercise automatic conversion.
    chain = spdiagm(-1 => fill(0.3, NH-1), 1 => fill(0.3, NH-1))
    current = im * (triu(chain) - tril(chain))
    longitudinal = KPMru.kpm_2d(chain, current, current, NC, NH, NH; psi_in=s.psi)

    if gpu
        device_chain = KPMru.maybe_to_device(chain, KPMru.dt_num)
        @test eltype(device_chain) == Float64
        @test KPMru.kpm_2d(device_chain, current, current, NC, NH, NH; psi_in=s.psi) ≈ longitudinal
    end

    # Exercise grid-stride loops beyond the initial 512 energies and 128 orders.
    wide_dos = last(KPMru.dos(mu1, a; N_tilde=520, E_range=[-1.0, 1.0]))
    wide_dc = KPMru.d_dc_cond(repeat(mu2, 17, 17), a, energies)
    return (; mu1, dos, mu2, dc, differential, longitudinal, wide_dos, wide_dc)
end

@testset "KPMru $(ARGS[1]) full-basis traces" begin
    @test KPMru.whichcore() == gpu
    s = small_system()
    energies, a = [-0.7, 0.0, 0.4], 2.0
    result = calculate(s, energies, a)
    exact = spectral(s, energies, a)
    cpu = gpu ? deserialize(ARGS[2]) : nothing
    for key in keys(exact)
        compare("$(ARGS[1]) vs spectral $key", result[key], exact[key])
    end
    if gpu
        for key in keys(result)
            compare("GPU vs CPU $key", result[key], cpu[key])
        end
    end
    gpu || serialize(ARGS[2], result)
end
