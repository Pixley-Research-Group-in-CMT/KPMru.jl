# From the repository root after setting up test/cuda (see README):
# CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 taskset -c 0-31 julia --startup-file=no --project=test/cuda test/cuda/benchmark.jl
# CPUs 0-31 cover distinct physical cores here. Adapt or omit taskset on other hosts.
# Each call starts with host arrays and includes transfers and host output.
using LinearAlgebra, Random, Serialization, SparseArrays

# Separate processes prevent CUDA extension loading from changing the CPU path.
if isempty(ARGS)
    threads = min(Sys.CPU_THREADS, 32)
    julia = `$(Base.julia_cmd()) --startup-file=no --project=$(@__DIR__) --threads=$threads`
    mktempdir() do dir
        for mode in ("cpu", "gpu")
            run(`$julia $(@__FILE__) $mode $dir`)
        end
        cpu, gpu = (deserialize(joinpath(dir, mode)) for mode in ("cpu", "gpu"))
        err = maximum(abs, gpu.moments .- cpu.moments)
        println("Maximum absolute difference across all trials: ", err)
        @assert all(isapprox.(gpu.moments, cpu.moments; atol=1e-12, rtol=1e-10))
        println("CPU median / GPU median: ", cpu.seconds / gpu.seconds)
    end
    exit()
end

using KPMru
const mode, directory = ARGS
const use_gpu = mode == "gpu"
if use_gpu
    import CUDA
    CUDA.allowscalar(false)
    CUDA.versioninfo()
end
@assert KPMru.whichcore() == use_gpu
BLAS.set_num_threads(1)
@show mode VERSION Sys.cpu_info()[1].model Threads.nthreads() BLAS.get_num_threads()

function inputs(L, NR)
    # Periodic square lattice. The unscaled spectrum lies in [-4, 4].
    ring = spdiagm(1 => ones(L-1), -1 => ones(L-1))
    ring[1,L] = ring[L,1] = 1
    id = sparse(I, L, L)
    H = complex.((kron(id, ring) + kron(ring, id)) / -4.1)
    psi = cispi.(2 .* rand(Xoshiro(37), L^2, NR)) ./ L
    return H, psi
end

function measure()
    NC, NR = 256, 32
    H, psi = inputs(512, NR)
    @show size(H) nnz(H) eltype(H) NC NR
    times = Float64[]
    moments = zeros(NC, 5)
    for trial in -1:5
        GC.gc()
        use_gpu && CUDA.synchronize()
        result = @timed begin
            mu = KPMru.kpm_1d(H, NC, NR; psi_in=psi)
            use_gpu && CUDA.synchronize()
            mu
        end
        trial <= 0 && continue  # two full warm-ups, including kernel compilation
        if hasproperty(result, :compile_time)
            @show result.compile_time
            iszero(result.compile_time) || error("Compilation during timing. Increase warm-ups.")
        end
        moments[:, trial] = result.value
        push!(times, result.time)
        println(mode, " trial ", trial, " seconds: ", result.time)
        flush(stdout)
    end
    seconds = sort(times)[3]
    println(mode, " median seconds: ", seconds, " range: ", extrema(times))
    return (; seconds, moments)
end

serialize(joinpath(directory, mode), measure())
