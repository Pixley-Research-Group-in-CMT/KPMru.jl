using KPMru
using Random
using Plots
using LaTeXStrings

include("MnBiTeModel.jl")

function MET0(mu2d, NC, ω; δ=1e-5, λ=0.0, kernel=KPMru.JacksonKernel,
    h = 0.02, Emin= -0.8, Emax = 0.0
    )
    x_all = collect(Emin:h:Emax)
    y_2 = zeros(ComplexF64, length(x_all))
    mu2d_dev = KPMru.maybe_to_device(mu2d[1:NC, 1:NC])

    for (i, x) in enumerate(x_all)
        y_2[i] += KPMru.d_optical_cond2(mu2d_dev, NC, ω, x; δ=δ, λ=λ, kernel=kernel)
    end
    return sum(y_2) * h * (1im)
end

Random.seed!(42)
Nx, Ny, Nz = 4, 4, 2

@time Ham, Jx, Jy, Jz = MnBiTeLattice(Nx,Ny,Nz; m=0.0, bc_z=0.0+0im);
@time rx, ry, rz = MnBiTePositionOp(Nx,Ny,Nz);
NH = size(Ham, 1)

Da = 3.5
H_norm = Ham ./ Da
NC = 32
NR = 2
NH = H_norm.n
Op1 = rx
Op2 = (-Jy*rz-rz*Jy)/2
mu_2d_xx = KPMru.kpm_2d(H_norm,Op1, Op2, NC, NR, NH; verbose=0);
Op1 = rx
Op2 = (Jx*rz+rz*Jx)/2
mu_2d_yy = KPMru.kpm_2d(H_norm,Op1, Op2, NC, NR, NH; verbose=0);
Op1 = rz
Op2 = (rx*Jy-ry*Jx)./2
mu_2d_zz_1 = KPMru.kpm_2d(H_norm,Op1, Op2, NC, NR, NH; verbose=0);
Op1 = rz*ry./2
Op2 = Jx
mu_2d_zz_2 = KPMru.kpm_2d(H_norm,Op1, Op2, NC, NR, NH; verbose=0);
Op1 = rz*rx./2
Op2 = Jy
mu_2d_zz_3 = KPMru.kpm_2d(H_norm,Op1, Op2, NC, NR, NH; verbose=0);
mu_2d_zz = mu_2d_zz_1 + mu_2d_zz_2 - mu_2d_zz_3;

μ = 0
Ef = μ/Da
λ = 0.0/Da
ωs = collect(LinRange(0.02, 1/Da, 6))
res = zeros(ComplexF64, length(ωs),3)
for (i, ω) in enumerate(ωs)
    res[i,1]= MET0(mu_2d_xx, NC, ω;λ=λ,Emax=Ef,Emin=-0.95)
    res[i,2]= MET0(mu_2d_yy, NC, ω;λ=λ,Emax=Ef,Emin=-0.95)
    res[i,3]= MET0(mu_2d_zz, NC, ω;λ=λ,Emax=Ef,Emin=-0.95)
end
Gxxreal = real.(sum(res, dims=2))./Da
Gxximag = imag.(sum(res, dims=2))./Da
ωsreno = ωs*Da
factor = 4*pi^2/3
plot(ylabel = L"(4\pi^2/3)\sum_i G_{ii}^{(z)}",xlabel = L"\hbar \omega(\mathrm{eV})",
     framestyle = :box,grid=false,legend=:bottomleft,
        xtickfontsize=12, ytickfontsize=12,
        xguidefontsize=12, yguidefontsize=12,
        legendfontsize=12,
        )
scatter!(ωsreno, Gxxreal*factor, label="real",markerstrokewidth=0.0)
scatter!(ωsreno, Gxximag*factor, label="imag",markerstrokewidth=0.0)
mkpath(joinpath(@__DIR__, "figures"))
savefig(joinpath(@__DIR__, "figures", "MnBiTeMEcoupling-total.png"))

plot(ylabel = L"\mathrm{Re}\;G_{ii}^{(z)}",xlabel = L"\hbar \omega(\mathrm{eV})",
     framestyle = :box,grid=false,legend=:bottomleft,
        xtickfontsize=12, ytickfontsize=12,
        xguidefontsize=12, yguidefontsize=12,
        legendfontsize=12,
        )
scatter!(ωsreno, real.(res[:,1])./Da, label=L"\mathrm{Re}\;G_{xx}^{(z)}",markerstrokewidth=0.0)
scatter!(ωsreno, real.(res[:,2])./Da, label=L"\mathrm{Re}\;G_{yy}^{(z)}",markerstrokewidth=0.0)
scatter!(ωsreno, real.(res[:,3])./Da, label=L"\mathrm{Re}\;G_{zz}^{(z)}",markerstrokewidth=0.0)
savefig(joinpath(@__DIR__, "figures", "MnBiTeMEcoupling.png"))
