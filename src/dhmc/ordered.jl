# Stan's `ordered[n]`: a vector with strictly increasing elements, as a
# TransformVariables transformation.

"""
    OrderedVector(n)

Transform `n` real numbers to an increasing vector of length `n`, as Stan's
`ordered[n]`: `y[1] = x[1]`, `y[i] = y[i-1] + exp(x[i])`. Use it in `as`, e.g.
`as((cutpoints = OrderedVector(6),))`.
"""
struct OrderedVector <: TransformVariables.VectorTransform
    n::Int
    function OrderedVector(n::Int)
        n ≥ 1 || throw(ArgumentError("Dimension should be positive."))
        new(n)
    end
end

TransformVariables.dimension(t::OrderedVector) = t.n

function TransformVariables.transform_with(flag::TransformVariables.LogJacFlag, t::OrderedVector,
        x::AbstractVector, index)
    T = float(eltype(x))
    ℓ = TransformVariables.logjac_zero(flag, T)
    y = similar(x, T, t.n)
    @inbounds for i in 1:t.n
        xi = x[index]
        index += 1
        if i == 1
            y[i] = xi
        else
            y[i] = y[i - 1] + exp(xi)
            flag isa TransformVariables.NoLogJac || (ℓ += xi)
        end
    end
    y, ℓ, index
end

TransformVariables.inverse_eltype(t::OrderedVector, ::Type{T}) where {T <: AbstractVector} =
    float(eltype(T))

function TransformVariables.inverse_at!(x::AbstractVector, index, t::OrderedVector, y::AbstractVector)
    length(y) == t.n || throw(ArgumentError("Expected a vector of length $(t.n)."))
    all(>(0), diff(y)) || throw(ArgumentError("The vector should be increasing."))
    @inbounds for i in 1:t.n
        x[index] = i == 1 ? y[1] : log(y[i] - y[i - 1])
        index += 1
    end
    index
end

TransformVariables._summary_rows(t::OrderedVector, mime) =
    TransformVariables._summary_row(t, "$(t.n) element ordered vector transformation")
