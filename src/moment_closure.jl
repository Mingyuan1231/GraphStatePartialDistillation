function triple_interval(
    qi::Real,
    qj::Real,
    qv::Real,
    Mij::Real,
    Miv::Real,
    Mjv::Real;
    atol::Real=1e-12,
)
    qi = Float64(qi)
    qj = Float64(qj)
    qv = Float64(qv)
    Mij = Float64(Mij)
    Miv = Float64(Miv)
    Mjv = Float64(Mjv)
    Tmin = max(
        0.0,
        Mij + Miv - qi,
        Mij + Mjv - qj,
        Miv + Mjv - qv,
    )
    Tmax = min(
        Mij,
        Miv,
        Mjv,
        1.0 - qi - qj - qv + Mij + Miv + Mjv,
    )
    Tmin <= Tmax + atol || throw(ArgumentError(
        "inconsistent singles/pairs: triple interval is empty [$Tmin, $Tmax]"
    ))
    if Tmin > Tmax
        midpoint = (Tmin + Tmax) / 2
        Tmin = midpoint
        Tmax = midpoint
    end
    return Tmin, Tmax
end

@inline function triple_cell_tuple(
    T::Real,
    qi::Real,
    qj::Real,
    qv::Real,
    Mij::Real,
    Miv::Real,
    Mjv::Real,
)
    return (
        1.0 - qi - qj - qv + Mij + Miv + Mjv - T,
        qv - Miv - Mjv + T,
        qj - Mij - Mjv + T,
        Mjv - T,
        qi - Mij - Miv + T,
        Miv - T,
        Mij - T,
        Float64(T),
    )
end
@inline function entropy_derivative_sign(
    T::Real,
    qi::Real,
    qj::Real,
    qv::Real,
    Mij::Real,
    Miv::Real,
    Mjv::Real,
)
    c000, c001, c010, c011, c100, c101, c110, c111 =
        triple_cell_tuple(T, qi, qj, qv, Mij, Miv, Mjv)
    (iszero(c001) || iszero(c010) || iszero(c100) || iszero(c111)) &&
        return 1
    (iszero(c000) || iszero(c011) || iszero(c101) || iszero(c110)) &&
        return -1
    positive_product = c000 * c011 * c101 * c110
    negative_product = c001 * c010 * c100 * c111
    if positive_product == negative_product
        if iszero(positive_product)
            derivative = entropy_derivative(
                T, qi, qj, qv, Mij, Miv, Mjv
            )
            return derivative > 0 ? 1 : derivative < 0 ? -1 : 0
        end
        return 0
    end
    return positive_product > negative_product ? 1 : -1
end

function estimate_triple(
    qi::Real,
    qj::Real,
    qv::Real,
    Mij::Real,
    Miv::Real,
    Mjv::Real;
    closure::Symbol=:maxent,
    atol::Real=1e-12,
    max_iterations::Integer=100,
)
    closure == :maxent || throw(ArgumentError("only maxent closure is supported"))
    Tmin, Tmax = triple_interval(qi, qj, qv, Mij, Miv, Mjv; atol=atol)
    width = Tmax - Tmin
    if width <= atol
        T = (Tmin + Tmax) / 2
        return T
    end

    epsilon = min(width / 4, max(atol, eps(Float64) * 16))
    lo = Tmin + epsilon
    hi = Tmax - epsilon
    dlo = entropy_derivative_sign(lo, qi, qj, qv, Mij, Miv, Mjv)
    dhi = entropy_derivative_sign(hi, qi, qj, qv, Mij, Miv, Mjv)
    iterations = 0
    if dlo <= 0
        T = Tmin
    elseif dhi >= 0
        T = Tmax
    else
        while iterations < max_iterations && hi - lo > atol
            iterations += 1
            mid = (lo + hi) / 2
            derivative = entropy_derivative_sign(
                mid, qi, qj, qv, Mij, Miv, Mjv
            )
            if derivative > 0
                lo = mid
            else
                hi = mid
            end
        end
        T = (lo + hi) / 2
    end
    return T
end

function triple_distribution_tuple(
    qi::Real,
    qj::Real,
    qv::Real,
    Mij::Real,
    Miv::Real,
    Mjv::Real;
    closure::Symbol=:maxent,
)
    T = estimate_triple(
        qi, qj, qv, Mij, Miv, Mjv; closure=closure
    )
    raw = triple_cell_tuple(
        T, qi, qj, qv, Mij, Miv, Mjv
    )
    minimum(raw) >= -1e-10 || throw(ArgumentError(
        "triple reconstruction produced a negative cell"
    ))
    clipped = ntuple(index -> max(raw[index], 0.0), 8)
    total = sum(clipped)
    return ntuple(index -> clipped[index] / total, 8)
end
