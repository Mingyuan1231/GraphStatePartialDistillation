const PAULIS = (:I, :X, :Y, :Z)

struct NoiseSpec
    p2::Float64
    pm::Float64

    function NoiseSpec(p2::Real, pm::Real)
        new(
            check_probability(p2, "two-qubit depolarizing probability"),
            check_probability(pm, "measurement/readout probability"),
        )
    end
end

const SINGLE_CHANNEL_CACHE = Dict{Tuple,Matrix{Float64}}()
const PAIR_CHANNEL_CACHE = Dict{Tuple,Array{Float64,3}}()

struct PairStepChannelPlan
    single_channels::Vector{Matrix{Float64}}
    pair_channels::Matrix{Array{Float64,3}}
end

const PAIR_STEP_PLAN_CACHE = Dict{Tuple,PairStepChannelPlan}()

graph_cache_key_normalized(A::AbstractMatrix) =
    (size(A, 1), Tuple(vec(A)))

function gate_error_outcomes(p2::Real)
    outcomes = Tuple{Symbol,Symbol,Float64}[]
    push!(outcomes, (:I, :I, 1.0 - p2))
    for main_pauli in PAULIS, detector_pauli in PAULIS
        main_pauli == :I && detector_pauli == :I && continue
        push!(outcomes, (main_pauli, detector_pauli, p2 / 15.0))
    end
    return outcomes
end

function local_single_channel(
    G::AbstractMatrix,
    generator::Integer,
    location::Integer,
    detector_basis::Symbol,
    noise::NoiseSpec,
)
    table = zeros(Float64, 2, 2)
    observable = local_generator_pauli(G, generator, location)
    for (pmain, pdet, pgate) in gate_error_outcomes(noise.p2)
        xi = anticommutes(pmain, observable) ? 1 : 0
        eta_gate = anticommutes(pdet, detector_basis) ? 1 : 0
        table[xi + 1, eta_gate + 1] += pgate * (1.0 - noise.pm)
        table[xi + 1, xor(eta_gate, 1) + 1] += pgate * noise.pm
    end
    return table
end

function local_pair_channel(
    G::AbstractMatrix,
    i::Integer,
    j::Integer,
    location::Integer,
    detector_basis::Symbol,
    noise::NoiseSpec,
)
    table = zeros(Float64, 2, 2, 2)
    oi = local_generator_pauli(G, i, location)
    oj = local_generator_pauli(G, j, location)
    for (pmain, pdet, pgate) in gate_error_outcomes(noise.p2)
        xi = anticommutes(pmain, oi) ? 1 : 0
        xj = anticommutes(pmain, oj) ? 1 : 0
        eta_gate = anticommutes(pdet, detector_basis) ? 1 : 0
        table[xi + 1, xj + 1, eta_gate + 1] += pgate * (1.0 - noise.pm)
        table[xi + 1, xj + 1, xor(eta_gate, 1) + 1] += pgate * noise.pm
    end
    return table
end

function xor_convolve(a::AbstractArray, b::AbstractArray)
    size(a) == size(b) || throw(ArgumentError("XOR tables must have equal shape"))
    all(==(2), size(a)) || throw(ArgumentError("every XOR table dimension must be binary"))
    result = zeros(Float64, size(a))
    for ia in CartesianIndices(a), ib in CartesianIndices(b)
        out = CartesianIndex(ntuple(
            d -> xor(ia[d] - 1, ib[d] - 1) + 1,
            ndims(a),
        ))
        result[out] += a[ia] * b[ib]
    end
    return result
end
function step_single_channel_normalized(A::AbstractMatrix,center::Integer,
    generator::Integer,noise::NoiseSpec)
    support = detector_support(A, center)
    pattern = Tuple(
        (
            local_generator_pauli(A, generator, location),
            local_index == 1 ? :X : :Z,
        )
        for (local_index, location) in enumerate(support)
    )
    key = (:single, pattern, noise.p2, noise.pm)
    return get!(SINGLE_CHANNEL_CACHE, key) do
        channel = zeros(Float64, 2, 2)
        channel[1, 1] = 1.0
        for (local_index, location) in enumerate(support)
            basis = local_index == 1 ? :X : :Z
            channel = xor_convolve(
                channel,
                local_single_channel(A, generator, location, basis, noise),
            )
        end
        channel
    end
end
function step_pair_channel_normalized(A::AbstractMatrix,center::Integer,
    i::Integer,j::Integer,noise::NoiseSpec)
    a, b = minmax(Int(i), Int(j))
    support = detector_support(A, center)
    pattern = Tuple(
        (
            local_generator_pauli(A, a, location),
            local_generator_pauli(A, b, location),
            local_index == 1 ? :X : :Z,
        )
        for (local_index, location) in enumerate(support)
    )
    key = (:pair, pattern, noise.p2, noise.pm)
    base = get!(PAIR_CHANNEL_CACHE, key) do
        channel = zeros(Float64, 2, 2, 2)
        channel[1, 1, 1] = 1.0
        for (local_index, location) in enumerate(support)
            basis = local_index == 1 ? :X : :Z
            channel = xor_convolve(
                channel,
                local_pair_channel(A, a, b, location, basis, noise),
            )
        end
        channel
    end
    return i <= j ? base : permutedims(base, (2, 1, 3))
end

function pair_step_channel_plan_normalized(
    A::AbstractMatrix,
    center::Integer,
    noise::NoiseSpec,
)
    n = size(A, 1)
    key = (
        :pair_step_plan,
        graph_cache_key_normalized(A),
        Int(center),
        noise.p2,
        noise.pm,
    )
    return get!(PAIR_STEP_PLAN_CACHE, key) do
        single_channels = [
            step_single_channel_normalized(A, center, generator, noise)
            for generator in 1:n
        ]
        pair_channels = Matrix{Array{Float64,3}}(undef, n, n)
        unused = zeros(Float64, 0, 0, 0)
        for i in 1:n
            pair_channels[i, i] = unused
            for j in (i + 1):n
                channel = step_pair_channel_normalized(A, center, i, j, noise)
                pair_channels[i, j] = channel
                pair_channels[j, i] = permutedims(channel, (2, 1, 3))
            end
        end
        PairStepChannelPlan(single_channels, pair_channels)
    end
end
function clear_hardware_caches!()
    empty!(SINGLE_CHANNEL_CACHE)
    empty!(PAIR_CHANNEL_CACHE)
    empty!(PAIR_STEP_PLAN_CACHE)
    return nothing
end
