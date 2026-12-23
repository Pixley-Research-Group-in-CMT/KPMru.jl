# Contributing to KPMru

## Get support or report a bug

Search [GitHub Issues](https://github.com/Pixley-Research-Group-in-CMT/KPMru.jl/issues)
for similar questions or reports. If none match, open an issue.

For help, describe your goal, what you tried, and where you got stuck.

For bugs, include a minimal runnable example, expected and actual results,
any error and stack trace, and your Julia and KPMru versions. Include model
parameters, expansion order `NC`, random vector count `NR`, and seed when
relevant. For GPU problems, include the GPU model, driver version, and
the output of `CUDA.versioninfo()`.

## Submit a change

Fork the repository, clone your fork, and create a branch from `main`.
Run the tests from the repository root.
CI tests Julia 1.10 and the latest stable Julia 1.x.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

Build the documentation and run its examples with Julia 1.10 as in CI.

```sh
julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate(); include("docs/make.jl")'
```

Update relevant tests and documentation. For numerical changes, compare
results with an exact solution or trusted reference and explain your tolerances.
Open a pull request against `main` describing the change, its motivation,
and your validation results. Link any related issues.

## Julia naming conventions

Use `!` for functions that modify their inputs, such as `normalize_by_col!`.
Document which arguments change, including any mutation enabled by a keyword.
Use a leading underscore for new internal helpers, such as `_split_vector`.
The manual's API overview identifies the public interface.

Prefer descriptive ASCII names for new functions and keywords. Use mathematical
symbols such as `μ` and `ψ` when they clarify a formula, and follow the surrounding
code's formatting. Preserve existing public names when making style changes.
