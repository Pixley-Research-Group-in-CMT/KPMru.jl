using KPMru
using Random
using Plots
using LaTeXStrings

include("GrapheneModel.jl") 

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
L = 8
Ham, Jx, Jy,Jxx,Jxy,Jyy = GrapheneLattice(L,L);
rx, ry = GraphenePositionOps(L,L);
rz = sparse(1.0I, 2*L^2, 2*L^2) # Sparse identity matrix

a = 3.5
H_norm = Ham ./ a
NC = 32
NR = 2
NH = H_norm.n
Op1 = ry
Op2 = -Jy
mu_2d_xx = KPMru.kpm_2d(H_norm,Op1, Op2, NC, NR, NH; verbose=0);
Op1 = rx
Op2 = Jx
mu_2d_yy = KPMru.kpm_2d(H_norm,Op1, Op2, NC, NR, NH; verbose=0);
Op1 = rz
Op2 = (rx*Jy-ry*Jx)./2
mu_2d_zz_1 = KPMru.kpm_2d(H_norm,Op1, Op2, NC, NR, NH; verbose=0);
Op1 = ry./2
Op2 = Jx
mu_2d_zz_2 = KPMru.kpm_2d(H_norm,Op1, Op2, NC, NR, NH; verbose=0);
Op1 = rx./2
Op2 = Jy
mu_2d_zz_3 = KPMru.kpm_2d(H_norm,Op1, Op2, NC, NR, NH; verbose=0);
mu_2d_zz = mu_2d_zz_1 + mu_2d_zz_2 - mu_2d_zz_3;

t = 1
μ = 0
Ef = μ/t/a
λ = 0.0/t/a
ωs = collect(LinRange(0.02, 1, 6))
res = zeros(ComplexF64, length(ωs),3)
for (i, ω) in enumerate(ωs)
    res[i,1]= MET0(mu_2d_xx, NC, ω;λ=λ,Emax=Ef,Emin=-0.99)
    res[i,2]= MET0(mu_2d_yy, NC, ω;λ=λ,Emax=Ef,Emin=-0.99)
    res[i,3]= MET0(mu_2d_zz, NC, ω;λ=λ,Emax=Ef,Emin=-0.99)
end
Gxxreal = real.(sum(res, dims=2))./a
Gxximag = imag.(sum(res, dims=2))./a
ωsreno = ωs*t*a

plot(ylabel = L"\sum_i G_{ii}^{(z)}",xlabel = L"\hbar \omega(\mathrm{eV})",
     framestyle = :box,grid=false,legend=:topleft,
        xtickfontsize=12, ytickfontsize=12,
        xguidefontsize=12, yguidefontsize=12,
        legendfontsize=12,
        )
scatter!(ωsreno, Gxxreal, label="real",markerstrokewidth=0.0)
scatter!(ωsreno, Gxximag, label="imag",markerstrokewidth=0.0)
mkpath(joinpath(@__DIR__, "figures"))
savefig(joinpath(@__DIR__, "figures", "MEcoupling-total.png"))

plot(ylabel = L"\mathrm{Re}\;G_{ii}^{(z)}",xlabel = L"\hbar \omega(\mathrm{eV})",
     framestyle = :box,grid=false,legend=:topleft,
        xtickfontsize=12, ytickfontsize=12,
        xguidefontsize=12, yguidefontsize=12,
        legendfontsize=12,
        )
scatter!(ωsreno, real.(res[:,1])./a, label=L"\mathrm{Re}\;G_{xx}^{(z)}",markerstrokewidth=0.0)
scatter!(ωsreno, real.(res[:,2])./a, label=L"\mathrm{Re}\;G_{yy}^{(z)}",markerstrokewidth=0.0)
scatter!(ωsreno, real.(res[:,3])./a, label=L"\mathrm{Re}\;G_{zz}^{(z)}",markerstrokewidth=0.0)
savefig(joinpath(@__DIR__, "figures", "MEcoupling.png"))
