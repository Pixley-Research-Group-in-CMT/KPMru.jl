# Load orders and CPU references must be independent of previous CUDA imports.
julia = `$(Base.julia_cmd()) --startup-file=no --project=$(@__DIR__)`
parity = joinpath(@__DIR__, "parity.jl")
mktempdir() do dir
    reference = joinpath(dir, "cpu.bin")
    run(`$julia $parity cpu $reference`)
    run(`$julia $parity gpu $reference`)
end

cuda_first = """
    using CUDA, KPMru, Test
    @test Base.get_extension(KPMru, :KPMruCUDAExt) !== nothing
    @test KPMru.whichcore()
    @test KPMru.maybe_on_device_rand(Float64, 2) isa CuArray
"""
run(`$julia -e $cuda_first`)

fallback = """
    using CUDA, KPMru, Test
    @test Base.get_extension(KPMru, :KPMruCUDAExt) !== nothing
    @test !KPMru.whichcore()
    x = ones(2)
    @test KPMru.maybe_to_device(x) === x
    @test KPMru.maybe_on_device_zeros(2) isa Array
"""
run(addenv(`$julia -e $fallback`, "CUDA_VISIBLE_DEVICES" => ""))
