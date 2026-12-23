```@meta
CurrentModule = KPMru
```

# KPMru

KPMru uses the **kernel polynomial method (KPM)** to estimate spectra and
response functions of large, sparse tight-binding Hamiltonians. For example,
you can compute the **density of states (DOS)** of a chain by repeatedly
multiplying its Hamiltonian by vectors, without finding every eigenvalue.

Start with the chain below, read [How KPM works](theory.md), or explore
the [DOS and graphene tutorials](tutorials.md). The [glossary](@ref Glossary)
explains abbreviations and symbols used in the examples.

## Installation

KPMru supports Julia 1.10 and later. Install the registered release from
[General](https://github.com/JuliaRegistries/General/tree/master/K/KPMru).
At the Julia prompt (REPL, the read–eval–print loop), press `]` to enter
package mode.

```text
pkg> add KPMru
```

Alternatively, install the development version directly from GitHub.

```text
pkg> add https://github.com/Pixley-Research-Group-in-CMT/KPMru.jl
```

Press Backspace at an empty package prompt to return to Julia mode and
load KPMru.

```@example import_package
using KPMru
nothing # hide
```

Update an existing installation with `pkg> update KPMru`.

## Quick examples

The first example plots the DOS per state of a periodic chain. Install
the plotting packages for this example and the tutorials in package mode.

```text
pkg> add Plots LaTeXStrings
```

### 1) Density of States (DOS) — concise example

```@example dos_quick
using KPMru: normalizeH, kpm_1d, dos, JacksonKernel
using SparseArrays
using Random
using Plots

Random.seed!(1234)

# Periodic chain with nearest-neighbor hopping t in energy units.
function tb1dchain(N; t=1.0)
  H = spzeros(ComplexF64, N, N)
  for i in 1:N-1
    H[i,i+1] = -t; H[i+1,i] = -t
  end
  H[1,N] = -t; H[N,1] = -t
  return H
end

N = 1000  # Sites. One orbital per site gives Hamiltonian dimension NH = N.
NC = 256  # Chebyshev moments, from order 0 through 255
NR = 4    # Random vectors for the stochastic trace estimate
H = tb1dchain(N)

# Hn = H/a has spectrum inside (-1, 1). The scale a restores energy units.
a, Hn = normalizeH(H)
mu = kpm_1d(Hn, NC, NR)
# Jackson damping reduces ringing. N_tilde counts intervals (501 points here).
E, rho = dos(mu, a; kernel=JacksonKernel, N_tilde=500)

@assert length(E) == length(rho) == 501 # hide
@assert all(isfinite, rho) # hide
plot(E, rho, xlabel="E", ylabel="DOS", legend=false)
```

[Compare with the analytical DOS](tutorials.md) to see how the expansion
order changes the result.

### 2) Optical conductivity (graphene) — concise example

The [graphene tutorial](tutorials.md#graphene) starts with a single
frequency and then integrates a small optical spectrum.

## Optional GPU support

These examples run on the CPU (central processing unit). Experimental
GPU (graphics processing unit) support uses CUDA.jl 5 for selected moment,
DOS and longitudinal DC (direct current) calculations. Use a CPU-only
session for derivatives, optical response and three-index moments.
See [GPU setup and tested operations](https://github.com/Pixley-Research-Group-in-CMT/KPMru.jl#optional-gpu-support).

## API overview

The [application programming interface (API)](api.md) lists public functions
by task and links to their signatures. See also the
[guide to contributing, reporting bugs and getting help](https://github.com/Pixley-Research-Group-in-CMT/KPMru.jl/blob/main/CONTRIBUTING.md).
