# A bounded parameter without branches in its transformation.

"""
    as_interval(a, b)

The transformation of a parameter between `a` and `b`, as Stan's `<lower=a, upper=b>`. It is
the same as TransformVariables' `as(Real, a, b)`, but that one has a branch for the sign of its
argument, so a compiled ReverseDiff tape gives a wrong gradient. Use this one with
`dhmc_sample(…; ad = :ReverseDiff)`.

### Example
```julia
t = as((mu = asℝ, rho = as_interval(-1, 1)))
```
"""
function as_interval(a::Real, b::Real)
    a < b || throw(ArgumentError("`a` must be smaller than `b`"))
    TVShift(float(a)) ∘ TVScale(float(b - a)) ∘ TVLogistic()
end
