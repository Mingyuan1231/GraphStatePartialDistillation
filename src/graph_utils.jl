function normalize_adjacency(G::AbstractMatrix)
    size(G, 1) == size(G, 2) ||
        throw(ArgumentError("adjacency matrix must be square"))
    n = size(G, 1)
    A = zeros(Int, n, n)
    for u in 1:n, w in (u + 1):n
        if G[u, w] != 0 || G[w, u] != 0
            A[u, w] = 1
            A[w, u] = 1
        end
    end
    return A
end

neighbors(G::AbstractMatrix, v::Integer) =
    findall(!iszero, @view G[Int(v), :])

function detector_support(G::AbstractMatrix, v::Integer)
    ns = neighbors(G, v)
    return [Int(v); sort!(ns)]
end
function check_probability(x::Real, name::AbstractString)
    isfinite(x) && 0.0 <= x <= 1.0 ||
        throw(ArgumentError("$name must be a finite probability in [0, 1]"))
    return Float64(x)
end

function local_generator_pauli(G::AbstractMatrix, generator::Integer, qubit::Integer)
    generator == qubit && return :X
    G[Int(generator), Int(qubit)] != 0 && return :Z
    return :I
end

function anticommutes(pauli::Symbol, observable::Symbol)
    pauli == :I && return false
    observable == :I && return false
    pauli == observable && return false
    return true
end
