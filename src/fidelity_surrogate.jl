struct FidelityEstimate
    log_value::Float64
    value::Float64
    floor_count::Int
    method::Symbol
end

"""
    correlation_tree_log_fidelity(state; probability_floor=1e-15)

Build a maximum-mutual-information spanning tree on ALL error-label pairs,
then evaluate its normalized tree distribution at the all-zero label.
This is a fidelity surrogate, not exact fidelity or a bound. The statistical
tree need not coincide with the target graph. Dense Prim and pair weights use
O(n^2) work/storage; no exact state or trained parameters are used.
"""
function correlation_tree_log_fidelity(state::PairMoment; probability_floor::Real=1e-15)
    0 < probability_floor < 1 || throw(ArgumentError("invalid probability floor"))
    n=length(state.q)
    n>=1 || throw(ArgumentError("state cannot be empty"))
    weights=zeros(n,n)
    for i in 1:n, j in (i+1):n
        qi,qj,m=state.q[i],state.q[j],state.M[i,j]
        cells=(1-qi-qj+m,qj-m,qi-m,m)
        independent=((1-qi)*(1-qj),(1-qi)*qj,qi*(1-qj),qi*qj)
        information=0.0
        for (p,r) in zip(cells,independent)
            p>0 && r>0 && (information+=p*log(p/r))
        end
        weights[i,j]=weights[j,i]=information
    end
    chosen=falses(n);chosen[1]=true
    best=copy(weights[1,:]);parents=ones(Int,n)
    edges=Tuple{Int,Int}[]
    for _ in 2:n
        selected=0;value=-Inf
        for v in 1:n
            if !chosen[v] && best[v]>value
                selected=v;value=best[v]
            end
        end
        push!(edges,minmax(parents[selected],selected));chosen[selected]=true
        for v in 1:n
            if !chosen[v] && weights[selected,v]>best[v]
                best[v]=weights[selected,v];parents[v]=selected
            end
        end
    end
    estimate=_tree_factor_log_fidelity(state,edges;probability_floor=probability_floor)
    return FidelityEstimate(estimate.log_value,estimate.value,estimate.floor_count,:correlation_tree)
end

function safe_log_probability(
    p::Real,
    floor::Real,
    label::AbstractString,
)
    p >= -1e-10 || throw(ArgumentError("$label is negative: $p"))
    p <= 1.0 + 1e-10 || throw(ArgumentError("$label exceeds one: $p"))
    floored = p < floor
    return log(max(Float64(p), Float64(floor))), floored
end

function independent_log_fidelity(q::AbstractVector; probability_floor::Real=1e-15)
    0 < probability_floor < 1 ||
        throw(ArgumentError("probability_floor must lie in (0,1)"))
    log_value = 0.0
    floor_count = 0
    for (i, qi) in enumerate(q)
        term, floored = safe_log_probability(
            1.0 - qi, probability_floor, "p_$i(0)"
        )
        log_value += term
        floor_count += floored
    end
    return FidelityEstimate(
        log_value, exp(log_value), floor_count, :independent
    )
end

function _tree_factor_log_fidelity(
    q::AbstractVector,
    edges::AbstractVector{<:Tuple},
    pair_value;
    probability_floor::Real=1e-15,
)
    n = length(q)
    degrees = zeros(Int, n)
    log_value = 0.0
    floor_count = 0
    for edge in edges
        i, j = edge
        1 <= i < j <= n || throw(ArgumentError("invalid correlation edge $edge"))
        Mij = pair_value(i, j)
        p00 = 1.0 - q[i] - q[j] + Mij
        term, floored = safe_log_probability(
            p00, probability_floor, "p_{$i,$j}(00)"
        )
        log_value += term
        floor_count += floored
        degrees[i] += 1
        degrees[j] += 1
    end
    for i in 1:n
        coefficient = degrees[i] - 1
        coefficient == 0 && continue
        term, floored = safe_log_probability(
            1.0 - q[i], probability_floor, "p_$i(0)"
        )
        log_value -= coefficient * term
        floor_count += floored
    end
    return FidelityEstimate(log_value, exp(log_value), floor_count, :correlation_tree)
end

function _tree_factor_log_fidelity(
    state::PairMoment,
    edges::AbstractVector{<:Tuple};
    probability_floor::Real=1e-15,
)
    return _tree_factor_log_fidelity(
        state.q,
        edges,
        (i, j) -> state.M[i, j];
        probability_floor=probability_floor,
    )
end
