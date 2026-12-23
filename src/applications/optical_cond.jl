"""
    Λn(ntuple; E_f=0.0, beta=Inf, δ=1e-5, λ=0.0, quad=f -> quadgk(f, -1+δ, 1-δ))

Integrate `Δn` for the zero-based order in `(n,)` against the Fermi occupation.
Use a `Float64` Fermi energy `E_f` in rescaled band units and inverse temperature
`beta` in reciprocal units (`Inf` for zero temperature). `δ` excludes the band
edges. `λ` is unused. `quad(f)` must return `(integral, error)`. Only the
scalar integral is returned.
"""
function Λn(ntuple; E_f=0.0, beta=Inf, δ=1e-5, λ=0.0, quad=(f->quadgk(f, -1+δ, 1-δ)))
    # Equation 41, 
    # The integral will cover [-1+δ, 1-δ], where Fermi energy is taken care of by fermi function.
    # λ should be much smaller than δ to ensure the value of gn match with the λ->0
    # but usually not be too small to avoid floating point error dominated by large number near 1
    # future plan: if possible, try taking λ→0 analytically.
    #λ = δ / 100
    ff = fermiFunctions(E_f, beta)

    n = ntuple[1]
    # apply cutoffs
    _Δn(ϵ; n) = Δn(ϵ, n, δ)
    f_Δ(ϵ) = _Δn(ϵ; n=n)
    Λn_integrand(ϵ) = f_Δ(ϵ) * ff(ϵ)

    #I, E = quadgk(Λnmp_integrand, -1, E_f) # numerical integration, E is error
    I, E = quad(Λn_integrand)
    return I
end

"""
    Λnm(nm, ω; E_f=0.0, beta=Inf, δ=1e-5, λ=0.0, quad=f -> quadgk(f, -1+δ, 1-δ))

Return the complex Fermi-weighted integral for zero-based orders `(n, m)`.
The retarded and advanced terms sample energies shifted by `+ω` and `-ω`.
Use rescaled energies for `ω`, `E_f` and broadening `λ`, and reciprocal units
for `beta` (`Inf` for zero temperature). Pass `Float64` occupation parameters.
`δ` cuts off each spectral factor near the edges. `quad(f)` supplies
`(integral, error)` and the error estimate is discarded.
"""
function Λnm(nm, ω; E_f=0.0, beta=Inf, δ=1e-5, λ=0.0, quad=(f->quadgk(f, -1+δ, 1-δ)))
    # Equation 42, 
    # The integral will cover [-1+δ, 1-δ], where Fermi energy is taken care of by fermi function.
    # λ should be much smaller than δ to ensure the value of gn match with the λ->0
    # but usually not be too small to avoid floating point error dominated by large number near 1
    # future plan: if possible, try taking λ→0 analytically.
    #λ = δ / 100
    ff = fermiFunctions(E_f, beta)

    n, m = nm

    # apply cutoffs
    _gn_R(ϵ; n) = gn_R(ϵ, n, λ, δ) 
    _gn_A(ϵ; n) = gn_A(ϵ, n, λ, δ)
    _Δn(ϵ; n) = Δn(ϵ, n, δ)

    f_r(ϵ) = _gn_R(ϵ + ω; n=n) * _Δn(ϵ; n=m)
    f_a(ϵ) = _Δn(ϵ; n=n) * _gn_A(ϵ - ω; n=m)
    Λnm_integrand(ϵ) = (f_r(ϵ) + f_a(ϵ)) * ff(ϵ)

    #I, E = quadgk(Λnmp_integrand, -1, E_f) # numerical integration, E is error
    I, E = quad(Λnm_integrand)
    return I
end

"""
    optical_cond1(Gamma, NC, ω; beta=Inf, E_f=0.0, kernel=JacksonKernel, δ=1e-5, Ω=ω/20)

Return the complex one-index optical contribution from a length-`NC` moment
vector. Each order receives `kernel(n, NC)` and its Chebyshev normalization.
Use nonzero `ω` and `Float64` Fermi energy `E_f` in rescaled band units,
and `Float64` inverse temperature `beta` (`Inf` at zero temperature).
The result includes `-im/ω`. `Ω` is unused.
The sum uses edge cutoff `δ` and retains the Gauss–Chebyshev weight
`1/sqrt(1-ϵ²)`, unlike the default `quadgk` integrals. Physical normalization
remains unverified.
"""
function optical_cond1(Gamma, NC, ω; beta=Inf, E_f=0.0, kernel=JacksonKernel, δ=1e-5, Ω=ω/20)
    # Equation 44, last term
    # Gamma is calculated using Hamiltonian that is
    # normalized to have energy bounded by [-1, 1]
    #
    # Unit of -ie^2 / (ħ^2 * ω) is used.

    Gamma_tilde = muND_apply_kernel_and_h(Gamma, NC, kernel;dims=[1])

    # applying specified quad
    nodes, weights = gausschebyshev(NC * 8)
    quad(f) = (
               dot(weights, f.(nodes)),
               nothing # THIS SHOULD BE AN ESTIMATION OF ERROR
              )


    Λn_all = map(n -> Λn(n; δ=δ, E_f=E_f, beta=beta, quad=quad), Iterators.product(0:(NC-1)))

    Gamma_tilde .*= Λn_all
   
    return -1im * sum(Gamma_tilde) / ω
end

"""
    d_optical_cond1(Gamma, NC, ϵ::Float64; δ=1e-5, λ=0.0, kernel=JacksonKernel)
    d_optical_cond1(Gamma, NC; δ=1e-5, λ=0.0, kernel=JacksonKernel, N_int=2NC, e_range=[-1.0, 1.0])

Contract a length-`NC` moment vector with kernel-weighted `Δn` at rescaled
energy `ϵ`. The complex scalar excludes occupation and conductivity prefactors.
`δ` masks band edges and `λ` is unused. Without `ϵ`, return `(energies, values)`
as two `1 × N_int` matrices at equally spaced bin midpoints between the two
`e_range` limits. Keep energies inside `(-1, 1)` for real `acos` and finite denominators.
"""
function d_optical_cond1(Gamma, NC; δ=1e-5, λ=0.0, kernel=JacksonKernel, N_int=NC*2, e_range=[-1.0, 1.0])
    
    ϵ_grid = collect((((0.5:N_int))/N_int * (e_range[2]-e_range[1]) .+ e_range[1])')

    Gamma = maybe_to_device(Gamma)

    res = d_optical_cond1.([Gamma], NC, ϵ_grid; δ=δ, λ=λ, kernel=kernel)
    return (ϵ_grid, res)
end

function d_optical_cond1(Gamma, NC, ϵ::Float64; δ=1e-5, λ=0.0, kernel=JacksonKernel,
               # pre-allocated arrays
               )
    Gamma = maybe_to_device(Gamma)
    
    n_grid = collect((0:(NC-1)))

    kernel_vec = kernel.(n_grid, NC)
    kernel_vec .*= hn.(n_grid)
    kernel_vec = maybe_to_device(kernel_vec)

    n_grid = convert(Vector{Float64}, n_grid)
    n_grid = maybe_to_device(n_grid)

    # each of the following have size (NC,)
    _Δn_ϵ = Δn.(ϵ, n_grid, δ)
    # indices n, m
    f_r = maybe_on_device_zeros(ComplexF64, NC)
    f_r .= reshape(kernel_vec, NC)
    f_r .*= reshape(_Δn_ϵ, NC)

    res = sum(f_r .* Gamma)
    return res
end


"""
    optical_cond2(Gamma, NC, ω; beta=Inf, E_f=0.0, kernel=JacksonKernel, δ=1e-5, Ω=ω/20)

Return the complex two-index optical contribution from an `NC × NC` moment
matrix, applying `kernel` and Chebyshev normalization along both axes.
Use nonzero `ω` and `Float64` Fermi energy `E_f` in rescaled band units,
and `Float64` inverse temperature `beta` (`Inf` at zero temperature).
The result includes `-im/ω`. `Ω` is unused.
The sum uses edge cutoff `δ` and retains the Gauss–Chebyshev weight
`1/sqrt(1-ϵ²)`, unlike the default `quadgk` integrals. Physical normalization
remains unverified.
"""
function optical_cond2(Gamma, NC, ω; beta=Inf, E_f=0.0, kernel=JacksonKernel, δ=1e-5, Ω=ω/20)
    # Equation 44, last term
    # Gamma is calculated using Hamiltonian that is
    # normalized to have energy bounded by [-1, 1]
    #
    # Unit of -ie^2 / (ħ^2 * ω) is used.

    Gamma_tilde = mu2D_apply_kernel_and_h(Gamma, NC, kernel)

    # applying specified quad
    nodes, weights = gausschebyshev(NC * 8)
    quad(f) = (
               dot(weights, f.(nodes)),
               nothing # THIS SHOULD BE AN ESTIMATION OF ERROR
              )


    Λnm_all = map(nm -> Λnm(nm, ω; δ=δ, E_f=E_f, beta=beta, quad=quad), Iterators.product(0:(NC-1), 0:(NC-1)))

    Gamma_tilde .*= Λnm_all
   
    return -1im * sum(Gamma_tilde) / ω
end



"""
    d_optical_cond2(Gamma, NC, ω::Float64, ϵ::Float64; δ=1e-5, λ=0.0, kernel=JacksonKernel)
    d_optical_cond2(Gamma, NC, ω; δ=1e-5, λ=0.0, kernel=JacksonKernel, N_int=2NC, e_range=[-1.0, 1.0])

Contract an `NC × NC` moment matrix with kernel-weighted retarded and advanced
terms at `ϵ ± ω`. The complex scalar excludes occupation and conductivity
prefactors. Use rescaled energies, `Float64` frequency, broadening `λ` and
edge cutoff `δ`. Without `ϵ`, return `(energies, values)` as two `1 × N_int`
matrices at uniform bin midpoints between the two `e_range` limits.
Keep `ϵ` inside `(-1, 1)` and avoid shifted endpoints when `λ=0`.
"""
function d_optical_cond2(Gamma, NC, ω; δ=1e-5, λ=0.0, kernel=JacksonKernel, N_int=NC*2, e_range=[-1.0, 1.0])
    
    ϵ_grid = collect((((0.5:N_int))/N_int * (e_range[2]-e_range[1]) .+ e_range[1])')

    Gamma = maybe_to_device(Gamma)

    res = d_optical_cond2.([Gamma], NC, ω, ϵ_grid; δ=δ, λ=λ, kernel=kernel)
    return (ϵ_grid, res)
end

function d_optical_cond2(Gamma, NC, ω::Float64, ϵ::Float64; δ=1e-5, λ=0.0, kernel=JacksonKernel,
               # pre-allocated arrays
               )
    Gamma = maybe_to_device(Gamma)
    
    n_grid = collect((0:(NC-1)))

    kernel_vec = kernel.(n_grid, NC)
    kernel_vec .*= hn.(n_grid)
    kernel_vec = maybe_to_device(kernel_vec)

    n_grid = convert(Vector{Float64}, n_grid)
    n_grid = maybe_to_device(n_grid)

    # each of the following have size (NC,)
    _Δn_ϵ = Δn.(ϵ, n_grid, δ)

    # indices n, m
    f_r = maybe_on_device_zeros(ComplexF64, NC, NC)
    f_r .= reshape(kernel_vec, NC, 1)
    f_r .*= reshape(kernel_vec, 1, NC)
    f_a = copy(f_r)
    
    gn_ϵ_r = gn_R.(ϵ + ω, n_grid, λ, δ)
    f_r .*= reshape(gn_ϵ_r, NC, 1)

    f_r .*= reshape(_Δn_ϵ, 1, NC)

    f_a .*= reshape(_Δn_ϵ, NC, 1)

    gn_ϵ_a = gn_A.(ϵ .- ω, n_grid, λ, δ)
    f_a .*= reshape(gn_ϵ_a, 1, NC)
    
    res = sum((f_r + f_a) .* Gamma)
    return res
end
