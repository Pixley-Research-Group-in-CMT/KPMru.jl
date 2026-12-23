# KPMru

Kernel Polynomial Method (KPM) calculations for tight-binding Hamiltonians: density
of states, DC conductivity, and linear and nonlinear optical response, with
experimental CUDA support.

[![Build Status](https://github.com/Pixley-Research-Group-in-CMT/KPMru.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/Pixley-Research-Group-in-CMT/KPMru.jl/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/Pixley-Research-Group-in-CMT/KPMru.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/Pixley-Research-Group-in-CMT/KPMru.jl)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://pixley-research-group-in-cmt.github.io/KPMru.jl/)
[![Julia](https://img.shields.io/badge/julia-1.10%2B-blue.svg)](https://julialang.org)
[![DOI](https://zenodo.org/badge/314674868.svg)](https://doi.org/10.5281/zenodo.24270742)

[Contributing, reporting bugs, and getting help](CONTRIBUTING.md)

## Installation

KPMru supports Julia 1.10 and later. Install the registered release from
[General](https://github.com/JuliaRegistries/General/tree/master/K/KPMru).
In the Julia REPL, press `]` to enter package mode:

```text
pkg> add KPMru
```

Alternatively, install the development version directly from GitHub:

```text
pkg> add https://github.com/Pixley-Research-Group-in-CMT/KPMru.jl
```

To update an existing installation, use `pkg> update KPMru`. Press Backspace at an
empty package prompt to return to Julia mode. CPU usage does not require CUDA.jl.

## Getting started with DOS

The Julia examples below run in order in the same session. They use small matrices
and expansion orders for a quick demonstration; increase the system size, expansion
order `NC`, and number of random vectors `NR` for converged calculations.
KPMru does not export its functions, so calls below use the `KPMru.` prefix.

Build a periodic nearest-neighbor chain with hopping amplitude one. The simplest
DOS interface accepts the original Hamiltonian and rescales it internally:

```julia
using KPMru
using SparseArrays
using Random

Random.seed!(1234)
NH = 16
H_orig = spdiagm(-1 => fill(-1.0, NH - 1), 1 => fill(-1.0, NH - 1))
H_orig[1, NH] = H_orig[NH, 1] = -1.0
NC = 32
NR = 4
E, rho = KPMru.dos(H_orig; NC=NC, NR=NR, N_tilde=50,
                  E_range=[-1.5, 1.5])
```

For more control, compute moments first and reuse them. `normalizeH` returns the
energy scale `a` and `H_norm = H_orig / a`, whose eigenvalues lie inside `(-1, 1)`.
The default `kpm_1d` call generates matching left and right random input vectors
for the stochastic trace estimate. Functions ending in `!` are in-place variants.

```julia
a, H_norm = KPMru.normalizeH(H_orig)
mu = KPMru.kpm_1d(H_norm, NC, NR)
rho_0 = KPMru.dos0(mu, a)
d2rho_0 = KPMru.dos0(mu, a; dE_order=2)
E_grid, rho_E = KPMru.dos(mu, a; N_tilde=50, E_range=[-1.5, 1.5])
```

`rho_0` and `d2rho_0` are the DOS and its second energy derivative at zero energy.
`N_tilde=50` divides the requested interval into 50 steps, returning 51 points
including both endpoints. `E_grid` is in the original Hamiltonian's energy units.
See [the KPM review](https://doi.org/10.1103/RevModPhys.78.275) for background.

## Response calculations

The following examples reuse the chain and parameters above. They demonstrate the
API; a small one-dimensional chain is not a model for a general response tensor.
Current operators and physical prefactors must match the model and units in an
actual calculation.

For longitudinal DC response, construct the chain current operator (in units where
the charge, lattice spacing, and reduced Planck constant are one), calculate 2D
moments, and evaluate the differential conductivity at the specified energies:

```julia
Jx = spdiagm(-1 => fill(-1.0im, NH - 1), 1 => fill(1.0im, NH - 1))
Jx[NH, 1] = 1.0im
Jx[1, NH] = -1.0im
mu_2d_xx = KPMru.kpm_2d(H_norm, Jx, Jx, NC, NR, NH)
Evals = [-0.5, 0.0, 0.5]
dsigma_xx = KPMru.d_dc_cond(mu_2d_xx, a, Evals)
```

For nonlinear response, use a smaller expansion order because the moment tensor
requires cubic storage. Frequencies and the evaluation energy passed to `d_cpge`
are in units of the rescaled Hamiltonian:

```julia
NC3 = 8
mu_3d_xxx = KPMru.kpm_3d(H_norm, Jx, Jx, Jx, NC3, NR, NH)
w1, w2, energy = 0.2, -0.15, 0.1
dchi_xxx = KPMru.d_cpge(mu_3d_xxx, NC3, w1, w2, energy)
```

These functions return differential response kernels. Obtaining a physical
conductivity requires the appropriate energy integration, occupation factors,
rescaling, and physical prefactors. See the
[documentation](https://pixley-research-group-in-cmt.github.io/KPMru.jl/),
[DC response reference](https://arxiv.org/abs/1410.8140), and
[nonlinear response references](https://arxiv.org/abs/1810.03732)
and [arXiv:2312.14244](https://arxiv.org/abs/2312.14244).

See the [runnable examples](examples/README.md) for graphene optical conductivity,
magnetoelectric response and a MnBi₂Te₄ spectrum comparison. The examples
have their own Julia environment for plotting.

## Optional GPU support

CUDA is an optional dependency: CPU usage requires no extra installation.
The package currently declares compatibility with **CUDA.jl 5.x**. In the same
Julia environment where KPMru is installed, add it in package mode:

```text
pkg> add CUDA@5
```

Here `5` is the version of the Julia package CUDA.jl, not the NVIDIA CUDA toolkit.
You need a supported NVIDIA GPU and a working NVIDIA driver. CUDA.jl normally
downloads the appropriate toolkit itself, so a separate toolkit installation is
not required. See the [CUDA.jl installation guide](https://cuda.juliagpu.org/stable/installation/overview/)
for platform and driver requirements.

Start a fresh Julia session in that environment, check CUDA, then load KPMru:

```text
julia> using CUDA
julia> CUDA.versioninfo()
julia> @assert CUDA.functional(true) "CUDA is not functional on this machine"
julia> using KPMru
julia> KPMru.whichcore()
```

Loading both packages in either order activates the extension. KPMru uses
the CPU when CUDA is absent or no usable device is visible. Start a fresh
session without loading CUDA to run the CPU examples above.

GPU support is experimental. The [opt-in CUDA tests](test/cuda/runtests.jl)
compare sparse `kpm_1d` and `kpm_2d` moments, DOS and longitudinal DC response
against CPU results and small-system spectral sums. The GPU handles the
Chebyshev recurrence, DOS reconstruction and the `d_dc_cond` kernel at
`dE_order=0`. Moment outputs and the final `dc_cond_single` sum reside on
the CPU. Use a CPU-only session for derivatives, optical response, 3D
moments and CPGE. Performance depends on the workload.

To run the checks from the repository root on an NVIDIA GPU, use

```sh
julia --project=test/cuda -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=test/cuda test/cuda/runtests.jl
```

To query whether GPU support is active in the current session:

```julia
KPMru.whichcore()
```

Without CUDA loaded, this returns `false` and calculations run on the CPU.

### Example benchmark for 1D moments

On a 512 × 512 periodic square lattice (262,144 sites, 1,048,576 nonzeros),
`kpm_1d` computed 256 moments with 32 seeded random-phase vectors in
`ComplexF64`. The GPU was **6.04× faster** for this workload.

| Device | Median | Range over five runs |
|---|---:|---:|
| AMD Ryzen Threadripper PRO 3975WX (32 Julia threads, 1 BLAS thread) | 4.1955 s | 4.1572–4.2202 s |
| NVIDIA RTX A6000 (48 GB, one GPU) | 0.6943 s | 0.6942–0.6953 s |

The [benchmark](test/cuda/benchmark.jl) runs each backend in a fresh process
with two full warm-ups. The CPU parallelizes the recurrence over vectors
and computes dot products serially. Timings exclude input generation and include GPU
transfers, sparse conversion, synchronization and returning moments to the
host. Julia reported zero compilation time in all ten timed calls. The largest
absolute CPU–GPU moment difference was 5.55e-16.

We used Julia 1.13.5, CUDA.jl 5.11.3 and NVIDIA driver 580.196.07 on Linux.
After the CUDA test setup above, run the command below. CPU IDs 0–31 cover
one hardware thread per physical core on this machine. Adjust or omit
`taskset` elsewhere.

```sh
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 taskset -c 0-31 julia --startup-file=no --project=test/cuda test/cuda/benchmark.jl
```

## Previous package name

Earlier unregistered versions used the name `KPM`. Load this package with
`using KPMru` and update qualified calls from `KPM.function_name(...)` to
`KPMru.function_name(...)`. The moment function is named `kpm_1d` (lowercase).
