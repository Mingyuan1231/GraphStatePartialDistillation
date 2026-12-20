function acceptance_probability_with_channel(
    state::PairMoment,
    detector::AuxiliaryState,
    center::Integer,
    hardware::AbstractMatrix,
)
    center == detector.center ||
        throw(ArgumentError("detector center does not match candidate center"))
    eta_zero = hardware[1, 1] + hardware[2, 1]
    eta_one = hardware[1, 2] + hardware[2, 2]
    qv = state.q[center]
    qb = detector.moments.q[1]
    parity_zero = (1.0 - qv) * (1.0 - qb) + qv * qb
    return parity_zero * eta_zero + (1.0 - parity_zero) * eta_one
end

@inline function binary_pair_probability(
    first_bit::Integer,
    second_bit::Integer,
    q_first::Float64,
    q_second::Float64,
    moment::Float64,
)
    if first_bit == 1
        return second_bit == 1 ? moment : q_first - moment
    end
    return second_bit == 1 ?
        q_second - moment : 1.0 - q_first - q_second + moment
end

function detector_transfer_metadata(
    detector::AuxiliaryState,
    n::Integer,
)
    transfers = falses(n)
    local_indices = zeros(Int, n)
    for (local_index, main_vertex) in enumerate(detector.local_to_main)
        local_indices[main_vertex] = local_index
        local_index > 1 && (transfers[main_vertex] = true)
    end
    return transfers, local_indices
end

function main_triple_probability_tuple(
    state::PairMoment,
    i::Integer,
    j::Integer,
    center::Integer;
    closure::Symbol,
)::NTuple{8,Float64}
    if i == center || j == center
        center_is_i = i == center
        probabilities = ntuple(8) do index
            mask = index - 1
            si = (mask >> 2) & 1
            sj = (mask >> 1) & 1
            sv = mask & 1
            selected_bit = center_is_i ? si : sj
            sv == selected_bit || return 0.0
            binary_pair_probability(
                si,
                sj,
                state.q[i],
                state.q[j],
                state.M[i, j],
            )
        end
        return probabilities
    end
    return triple_distribution_tuple(
        state.q[i],
        state.q[j],
        state.q[center],
        state.M[i, j],
        state.M[i, center],
        state.M[j, center];
        closure=closure,
    )
end

function detector_pair_probability_tuple(
    detector::AuxiliaryState,
    i::Integer,
    j::Integer,
    transfers::AbstractVector{Bool},
    local_indices::AbstractVector{Int};
    closure::Symbol,
)::NTuple{8,Float64}
    i_transfers = transfers[i]
    j_transfers = transfers[j]
    qb = detector.moments.q[1]
    if i_transfers && j_transfers
        li = local_indices[i]
        lj = local_indices[j]
        return detector.center_triples[li, lj]
    elseif i_transfers
        li = local_indices[i]
        probabilities = ntuple(8) do index
            mask = index - 1
            bi = (mask >> 2) & 1
            bj = (mask >> 1) & 1
            bv = mask & 1
            bj == 0 || return 0.0
            binary_pair_probability(
                bi,
                bv,
                detector.moments.q[li],
                qb,
                detector.moments.M[li, 1],
            )
        end
        return probabilities
    elseif j_transfers
        lj = local_indices[j]
        probabilities = ntuple(8) do index
            mask = index - 1
            bi = (mask >> 2) & 1
            bj = (mask >> 1) & 1
            bv = mask & 1
            bi == 0 || return 0.0
            binary_pair_probability(
                bj,
                bv,
                detector.moments.q[lj],
                qb,
                detector.moments.M[lj, 1],
            )
        end
        return probabilities
    end
    return ntuple(8) do index
        mask = index - 1
        bi = (mask >> 2) & 1
        bj = (mask >> 1) & 1
        bv = mask & 1
        bi == 0 && bj == 0 ? (bv == 1 ? qb : 1.0 - qb) : 0.0
    end
end

function predict_pair_moment_kernel(
    state::PairMoment,
    detector::AuxiliaryState,
    center::Integer,
    i::Integer,
    j::Integer,
    hardware::AbstractArray{<:Real,3},
    alpha::Float64,
    predicted_q::AbstractVector,
    transfers::AbstractVector{Bool},
    local_indices::AbstractVector{Int};
    closure::Symbol,
)
    main_probabilities = main_triple_probability_tuple(
        state, i, j, center; closure=closure
    )
    detector_probabilities =
        detector_pair_probability_tuple(
            detector,
            i,
            j,
            transfers,
            local_indices;
            closure=closure,
        )
    numerator = 0.0
    @inbounds for main_mask in 0:7
        main_probability = main_probabilities[main_mask + 1]
        main_probability == 0 && continue
        si = (main_mask >> 2) & 1
        sj = (main_mask >> 1) & 1
        sv = main_mask & 1
        for detector_mask in 0:7
            detector_probability =
                detector_probabilities[detector_mask + 1]
            detector_probability == 0 && continue
            bi = (detector_mask >> 2) & 1
            bj = (detector_mask >> 1) & 1
            bv = detector_mask & 1
            xi = xor(xor(si, bi), 1)
            xj = xor(xor(sj, bj), 1)
            eta = xor(sv, bv)
            numerator += main_probability * detector_probability *
                hardware[xi + 1, xj + 1, eta + 1]
        end
    end
    moment = numerator / alpha
    lower = max(0.0, predicted_q[i] + predicted_q[j] - 1.0)
    upper = min(predicted_q[i], predicted_q[j])
    if !(lower - 1e-9 <= moment <= upper + 1e-9)
        throw(ArgumentError(
            "predicted M[$i,$j]=$moment violates output Frechet bounds [$lower,$upper]"
        ))
    end
    moment = clamp(moment, lower, upper)
    return moment
end
function predict_marginals_with_channels(
    state::PairMoment,
    detector::AuxiliaryState,
    center::Integer,
    transfers::AbstractVector{Bool},
    local_indices::AbstractVector{Int},
    single_channels::AbstractVector{<:AbstractMatrix},
)
    n = length(single_channels)
    length(state.q) == n || throw(ArgumentError("state and graph sizes differ"))
    center == detector.center ||
        throw(ArgumentError("detector center does not match candidate center"))
    alpha = acceptance_probability_with_channel(
        state, detector, center, single_channels[center]
    )
    alpha > 0 || throw(ArgumentError("candidate has zero acceptance probability"))

    qplus = zeros(Float64, n)
    for i in 1:n
        hardware = single_channels[i]
        numerator = 0.0
        for si in 0:1, sv in 0:1
            main_probability = binary_pair_probability(
                si,
                sv,
                state.q[i],
                state.q[center],
                state.M[i, center],
            )
            main_probability == 0 && continue
            for bi in 0:1, bv in 0:1
                if transfers[i]
                    local_index = local_indices[i]
                    detector_probability = binary_pair_probability(
                        bi,
                        bv,
                        detector.moments.q[local_index],
                        detector.moments.q[1],
                        detector.moments.M[local_index, 1],
                    )
                else
                    detector_probability = bi == 0 ?
                        (bv == 1 ? detector.moments.q[1] :
                         1.0 - detector.moments.q[1]) : 0.0
                end
                detector_probability == 0 && continue
                xi = xor(xor(si, bi), 1)
                eta = xor(sv, bv)
                numerator += main_probability * detector_probability *
                    hardware[xi + 1, eta + 1]
            end
        end
        qplus[i] = clamp(numerator / alpha, 0.0, 1.0)
    end
    return (
        acceptance=alpha,
        q=qplus,
    )
end
function update_selected_pair_state(
    state::PairMoment,
    detector::AuxiliaryState,
    G::AbstractMatrix,
    center::Integer,
    noise::NoiseSpec;
    closure::Symbol=:maxent,
)
    A = normalize_adjacency(G)
    hardware_plan = pair_step_channel_plan_normalized(A, center, noise)
    transfers, local_indices = detector_transfer_metadata(
        detector, size(A, 1)
    )
    marginal_prediction = predict_marginals_with_channels(
        state,
        detector,
        center,
        transfers,
        local_indices,
        hardware_plan.single_channels,
    )
    qplus = marginal_prediction.q
    n = length(qplus)
    Mplus = zeros(Float64, n, n)
    for i in 1:n
        Mplus[i, i] = qplus[i]
    end
    for i in 1:n, j in (i + 1):n
        moment = predict_pair_moment_kernel(
            state,
            detector,
            center,
            i,
            j,
            hardware_plan.pair_channels[i, j],
            marginal_prediction.acceptance,
            qplus,
            transfers,
            local_indices;
            closure=closure,
        )
        Mplus[i, j] = Mplus[j, i] = moment
    end
    updated = PairMoment(qplus, Mplus; atol=1e-8)
    return (
        state=updated,
        acceptance=marginal_prediction.acceptance,
    )
end
