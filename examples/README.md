# Graphene and MnBi₂Te₄ examples

From the repository root, set up the plotting environment with your local
checkout of KPMru. The first run may take a few minutes to compile.

```sh
julia --project=examples -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.instantiate()'
```

Run any of these commands in a separate Julia process. On a headless Linux
machine, run `export GKSwstype=100` first.

```sh
julia --project=examples examples/OpticalGraphene.jl
julia --project=examples examples/MEcoupling.jl
julia --project=examples examples/MnBiTeBench.jl
julia --project=examples examples/MnBiTeMEcoupling.jl
```

Each script writes a PNG with the same base name to `examples/figures/`.
Rerunning it replaces the previous figure.

| Script | What to look for |
| --- | --- |
| [OpticalGraphene.jl](OpticalGraphene.jl) | Real and imaginary parts of graphene’s yy optical conductivity versus photon energy. |
| [MEcoupling.jl](MEcoupling.jl) | Diagonal magnetoelectric response components for graphene. The `-total.png` plot shows their complex sum. |
| [MnBiTeBench.jl](MnBiTeBench.jl) | Compares real-space and momentum-space eigenvalues for periodic MnBi₂Te₄ using exact diagonalization. The points should overlap and the printed maximum difference should be below `1e-10`. |
| [MnBiTeMEcoupling.jl](MnBiTeMEcoupling.jl) | Magnetoelectric response components for a MnBi₂Te₄ slab. The `-total.png` plot shows the scaled sum. |

[GrapheneModel.jl](GrapheneModel.jl) and [MnBiTeModel.jl](MnBiTeModel.jl)
supply the Hamiltonians and operators. The scripts load them automatically.

## Numerical settings

The three response scripts use a fixed random seed, 32 moments (`NC`), two
probes (`NR`), six frequencies and integration step `h = 0.02`. These small
runs illustrate the workflow. Their curves are unconverged and absolute
physical normalization is unverified.

Treat the magnetoelectric plots as demonstrations of operator contractions.
The position–current pairings in both scripts need independent verification.
The slab currents use forward hoppings only, whereas the Hamiltonian includes
reverse hoppings too. The spectrum comparison tests only the Hamiltonian.

For larger runs, the original graphene examples used `L = 200`, `NC = 512`
and `NR = 10`. The slab used `50 × 50 × 2` cells, `NC = 256` and `NR = 20`.
Both used 100 frequencies and `h = 0.001`. Check convergence independently
before interpreting results.
