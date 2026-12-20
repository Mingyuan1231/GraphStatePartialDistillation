struct PairMoment
    q::Vector{Float64}
    M::Matrix{Float64}

    function PairMoment(q::AbstractVector, M::AbstractMatrix; atol::Real=1e-10)
        qf = Float64.(collect(q))
        Mf = Matrix{Float64}(M)
        validate_pair_arrays(qf, Mf; atol=atol)
        new(qf, Mf)
    end
end

function validate_pair_arrays(q::Vector{Float64}, M::Matrix{Float64}; atol::Real=1e-10)
    n = length(q)
    size(M) == (n, n) ||
        throw(ArgumentError("pair matrix must be $n x $n"))
    all(isfinite, q) || throw(ArgumentError("single moments must be finite"))
    all(isfinite, M) || throw(ArgumentError("pair moments must be finite"))
    all(x -> -atol <= x <= 1 + atol, q) ||
        throw(ArgumentError("single moments must lie in [0, 1]"))
    isapprox(M, transpose(M); atol=atol, rtol=0) ||
        throw(ArgumentError("pair matrix must be symmetric"))
    for i in 1:n
        isapprox(M[i, i], q[i]; atol=atol, rtol=0) ||
            throw(ArgumentError("M[$i,$i] must equal q[$i]"))
        for j in (i + 1):n
            lower = max(0.0, q[i] + q[j] - 1.0)
            upper = min(q[i], q[j])
            lower - atol <= M[i, j] <= upper + atol ||
                throw(ArgumentError(
                    "M[$i,$j]=$(M[i,j]) violates Frechet bounds [$lower, $upper]"
                ))
        end
    end
    return nothing
end
function isotropic_pair_state(n::Integer, fidelity::Real)
    n >= 1 || throw(ArgumentError("state must contain at least one label"))
    F = check_probability(fidelity, "fidelity")
    alpha=(1.0-F)/(1.0-exp2(-Float64(n)))
    qvalue=alpha/2
    pairvalue=n==1 ? qvalue : alpha/4
    q = fill(qvalue, n)
    M = fill(pairvalue, n, n)
    for i in 1:n
        M[i, i] = q[i]
    end
    return PairMoment(q, M)
end

Base.copy(state::PairMoment) = PairMoment(copy(state.q), copy(state.M))
