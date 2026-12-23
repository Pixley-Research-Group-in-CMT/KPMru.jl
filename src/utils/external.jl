#export wrapAdd, normalizeH, isNotBoundary, timestamp
using SparseArrays, Arpack, Random, LinearAlgebra
"""
wrapAdd find the sum of x and y, with L+1=1
"""
function wrapAdd(x::Int64,y::Int64,L::Int64)
        return mod(x+y-1,L)+1
end


"""
    isNotBoundary(ijk, ijk_, sizes, OBC)

For a nearest-neighbor bond, return `0` if it wraps across any open
direction and `1` otherwise. Supply two site-coordinate vectors, lattice
lengths greater than two, and a mask with `1` for open and `0` for
periodic directions. Wrapping is detected by a separation of `size - 1`,
so a length-two open direction flags every bond along it.
"""
function isNotBoundary(ijk,ijk_,sizes,OBC)
	f(x,L,OBC) = (abs(div(x,L-1))) & OBC # is on boundary and has OBC requirement
	return 1-reduce(|, map(f,ijk-ijk_,sizes,OBC))
end


"""
    normalizeH(H; eps=0.1, fixed_a=0.0)

Return `(a, H/a)` without modifying `H`. For `fixed_a=0`, estimate the
spectral radius of the Hermitian Hamiltonian with ARPACK and divide that
estimate by `1 - eps/2` to leave a margin at the band edges. A positive
`fixed_a` bypasses estimation. Choose it larger than the spectral radius.
Multiply scaled energies by `a` to recover the original units.
"""
function normalizeH(H; eps::Float64=0.1, fixed_a::Number=0.0)
    
    # println("hermitian check: ")
    # @assert abs(sum(H-H')) < 1e-16*sqrt(H.n)
    # println("pass.")

	if fixed_a==0
        es, _ = eigs(H;tol=0.001,maxiter=300)
#	println(es)
        Emax = maximum(abs.(es))
        Emin = -Emax
        a = (Emax - Emin)/(2 - eps)
    else
        a = fixed_a 
    end
    return a, H/a
end

"""
    timestamp(text; t=[time(), time()], r=0, init=false, rank=0)

Print elapsed and total seconds with the message, round `r` and `rank`.
Reuse a mutable two-element vector `t` of floating-point times across
calls. `init=true` resets both entries. Each call updates `t[2]` and
returns the new timestamp in seconds.
"""
function timestamp(text; t = [time(), time()], r = 0, init = false, rank=0)
    curr_time = time()
    if init
        t[1] = curr_time
        t[2] = curr_time
    end 
    println("TIME-",text, ",Δt=", curr_time - t[2], "; total elapsed=", curr_time - t[1],  "at round ", r,"@rank", rank) 
    t[2] = curr_time

end

