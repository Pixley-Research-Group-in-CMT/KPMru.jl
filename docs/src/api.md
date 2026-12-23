```@meta
CurrentModule = KPMru
```

# API reference

The links below list the public application programming interface (API).
Use qualified names such as `KPMru.dos` or import selected functions with
`using KPMru: dos, normalizeH`. Other helpers in the full reference are
implementation details. See the [glossary](@ref Glossary) for parameter names.

- Kernel polynomial method (KPM) moments
  - [`kpm_1d`](@ref), [`kpm_1d!`](@ref)
  - [`kpm_1d_current`](@ref), [`kpm_1d_current!`](@ref)
  - [`kpm_2d`](@ref), [`kpm_2d!`](@ref)
  - [`kpm_3d`](@ref), [`kpm_3d!`](@ref)

- Density of states (DOS) and local density of states (LDOS)
  - [`dos`](@ref), [`dos0`](@ref)
  - [`ldos_mu`](@ref)

- Direct current (DC) and optical conductivity
  - [`d_dc_cond`](@ref), [`dc_cond0`](@ref), [`dc_cond_single`](@ref)
  - [`optical_cond1`](@ref), [`d_optical_cond1`](@ref)
  - [`optical_cond2`](@ref), [`d_optical_cond2`](@ref)

- Nonlinear response and the circular photogalvanic effect (CPGE)
  - [`cpge`](@ref), [`d_cpge`](@ref)
  - Integration helpers: [`Λnmp`](@ref), [`Λn`](@ref), [`Λnm`](@ref), [`gn_R`](@ref), [`gn_A`](@ref), [`Δn`](@ref)

- Kernels
  - [`JacksonKernel`](@ref), [`LorentzKernels`](@ref)

- Utilities and device helpers
  - [`wrapAdd`](@ref), [`normalizeH`](@ref), [`isNotBoundary`](@ref), [`timestamp`](@ref)
  - device helpers: [`whichcore`](@ref), [`maybe_to_device`](@ref), [`maybe_to_host`](@ref), [`maybe_on_device_rand`](@ref), [`maybe_on_device_zeros`](@ref)

## Usage notes

- Moment functions ending in `!` fill a supplied output array in place.
- `dos(H; NC=256, NR=4)` computes moments internally. Use `dos(mu, a)`
  to reuse moments on different energy grids.
- A custom damping kernel takes the form `kernel(n, N) -> Float64`. For
  `N` moments, weights typically start at one for `n = 0` and decrease
  toward zero near `n = N-1`.
- `OBC` denotes open boundary conditions in `isNotBoundary`.

## Full reference

```@autodocs
Modules = [KPMru]
```
