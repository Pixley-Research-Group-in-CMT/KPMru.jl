```@meta
CurrentModule = KPMru
```

# How KPM works

The density of states (DOS) counts how many energy levels lie in each
energy interval. KPMru divides by the Hamiltonian dimension `NH`, so the
exact DOS per state integrates to one. The [chain example](index.md)
uses the kernel polynomial method (KPM) to approximate it in three steps.

## 1. Rescale the Hamiltonian

Chebyshev polynomials oscillate on ``[-1,1]`` and grow rapidly outside it.
[`normalizeH`](@ref) estimates the spectral radius of a Hermitian matrix
`H` and leaves a margin at the edges. It returns a positive scale `a` and
`Hn = H/a`. No energy shift is applied. An energy `E` in the original
units corresponds to `x = E/a`.

## 2. Estimate moments

[`kpm_1d`](@ref) estimates `NC` moments, starting at order zero. For each
random unit vector ``r``, the Chebyshev recurrence generates vectors

```math
v_0=r, \qquad v_1=(H/a)r, \qquad v_{n+1}=2(H/a)v_n-v_{n-1}.
```

Averaging ``r^\dagger v_n`` over `NR` independent random phase vectors
estimates the normalized trace

```math
\mu_n = \frac{1}{N_H}\operatorname{Tr}\left[T_n(H/a)\right],
\qquad N_H=\texttt{NH}.
```

In Julia, `mu[n+1]` stores order `n`. Increasing `NR` reduces sampling
noise. To probe a single basis state instead, [`ldos_mu`](@ref) computes
moments for the local density of states (LDOS).

## 3. Reconstruct the spectrum

[`dos`](@ref) combines the moments with damping weights ``g_n``. For
``|x|<1`` and `NC` moments, the approximation is

```math
\rho(E) \approx
\frac{g_0\mu_0 + 2\sum_{n=1}^{\mathrm{NC}-1} g_n\mu_n T_n(x)}
     {\pi a\sqrt{1-x^2}}.
```

The factor `1/a` converts the density back to the original energy units.
[`JacksonKernel`](@ref) suppresses oscillations from truncating the series.
[`LorentzKernels`](@ref) produces a kernel with adjustable broadening for
Green functions.

Increasing `NC` can resolve narrower features. Increasing `N_tilde` only
samples the same approximation on a finer grid. The [DOS tutorial](tutorials.md)
compares three truncations of one set of moments.

## Response functions

The numbers in `kpm_1d`, [`kpm_2d`](@ref) and [`kpm_3d`](@ref) count
Chebyshev indices, independent of the lattice dimension. For instance,
inserting two current operators gives a matrix of moments for direct
current (DC) or optical conductivity. Three-index moments enter nonlinear
responses such as the circular photogalvanic effect (CPGE). Check the
energy integration, occupations and physical prefactors for each observable
before interpreting response magnitudes.

## Glossary

### Abbreviations

| Term | Meaning |
| --- | --- |
| KPM | Kernel polynomial method |
| DOS | Density of states |
| LDOS | Local density of states at a chosen site or orbital |
| DC | Direct current |
| CPGE | Circular photogalvanic effect |
| OBC | Open boundary conditions |
| API | Application programming interface |
| REPL | Read–eval–print loop, the interactive Julia prompt |
| CPU, GPU | Central processing unit, graphics processing unit |
| CUDA | Compute Unified Device Architecture, NVIDIA’s GPU computing platform used through CUDA.jl. |
| eV | Electronvolt, a unit of energy |

### Sizes and moments

| Symbol in the examples | Meaning |
| --- | --- |
| `N`, `L` | `N` counts chain sites. `L` counts graphene unit cells along each lattice direction. |
| `NH` | Hamiltonian dimension. The chain has `NH = N` and graphene has `NH = 2L^2`. |
| `NC` | Number of Chebyshev moments per index, covering orders `0` through `NC - 1`. |
| `NR` | Number of random vectors used to estimate a trace. |
| `N_tilde`, `nE` | The benchmark sets `N_tilde = nE` for `nE + 1` DOS grid points. For an explicit `E_grid`, use its length instead. |
| `1d`, `2d`, `3d` | Number of Chebyshev indices in a `kpm_*` function, independent of spatial dimension. |
| `mu`, `mu2d` | A vector or matrix of moments. `mu[n+1]` holds the moment ``\mu_n``. |
| `a`, `b` | Scale used to divide the Hamiltonian. The DOS benchmark calls this scale `b`. |

### Graphene optical spectrum

The graphene code uses `μ` for the chemical potential. The subscripted
symbol ``\mu_n`` in the theory denotes a Chebyshev moment.

| Symbol | Meaning |
| --- | --- |
| `Jy`, `Jyy` | First- and second-order operators along the y direction in the graphene model. |
| `t` | Hopping energy in eV. The model uses this as its energy unit before rescaling by `a`. |
| `μ`, `Ef` | Chemical potential in eV and its rescaled value `Ef = μ/(t*a)`. |
| `ω` | Rescaled photon energy. The plot shows `ω*t*a` in eV. |
| `λ` | Rescaled broadening. In `LorentzKernels(λ)`, `λ` instead controls kernel damping. |
| `δ`, `h` | Band-edge cutoff and integration step in rescaled energy units. |

## Further reading

- [Weiße et al., The kernel polynomial method](https://doi.org/10.1103/RevModPhys.78.275) covers stochastic traces, kernels and resolution.
- [García et al. on DC conductivity](https://arxiv.org/abs/1410.8140) develops the transport expansion.
- [João and Lopes on optical response](https://doi.org/10.1088/1361-648X/ab59ec) describes higher-order response calculations.
