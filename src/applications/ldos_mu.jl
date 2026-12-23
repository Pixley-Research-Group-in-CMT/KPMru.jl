"""
    ldos_mu(H, NC, site; kwargs...)

Return `NC` real local density-of-states moments for the one-based basis
index `site`. For a scaled Hamiltonian `H`, entry `n+1` is the diagonal
element `T_n(H)[site, site]`. Use even `NC ≥ 2`. Extra keywords pass to
[`kpm_1d!`](@ref). Reconstruct the local spectrum with [`dos`](@ref).

    a, Hn = KPMru.normalizeH(H)
    E, local_density = KPMru.dos(KPMru.ldos_mu(Hn, 64, 1), a)
"""
function ldos_mu(
                 H, NC::Int64, site::Int64;
                 kwargs...
                )
    NH = size(H)[1]
    mu = zeros(ComplexF64,1, NC) #on_host_zeros(dt_cplx, NR, NC)
    sitevector = zeros(NH,1)
    sitevector[site] = 1
    psi_in = sitevector #KPMru.maybe_on_device(sitevector)
    KPMru.kpm_1d!(H, NC, 1, NH, mu, psi_in; kwargs...)
    mu = dropdims(mu, dims=1)
    mu = real.(mu)
    return mu
end
