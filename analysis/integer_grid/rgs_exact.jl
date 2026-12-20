module RGSExact

using VertexCenteredSequence
const VCS = VertexCenteredSequence

function adjacency(k::Int=6)
    2 <= k <= 6 || throw(ArgumentError("supported pair counts: 2:6"))
    G = zeros(Int, 2k, 2k)
    for i in 1:k
        for j in (i + 1):k
            G[i, j] = G[j, i] = 1
        end
        G[i, k + i] = G[k + i, i] = 1
    end
    G
end

pair_id(v, k) = mod1(v, k)
representative_count(k) = factorial(2k) ÷ factorial(k)
decode(code::UInt64, n=12) = [Int((code >> (4d)) & 0xf) for d in 0:n-1]

function canonical(sequence, k::Int)
    sort(collect(sequence)) == collect(1:2k) || throw(ArgumentError("invalid order"))
    labels = zeros(Int, k)
    seen = 0
    map(sequence) do v
        p = pair_id(v, k)
        if labels[p] == 0
            seen += 1
            labels[p] = seen
        end
        labels[p] + (v > k ? k : 0)
    end
end

# Unseen pairs are interchangeable. Introduce them in first-appearance order;
# either the core or the leaf may appear first. Seen pairs keep their identity.
function choices(k, used, seen)
    [v for v in 1:2k if iszero(used & (1 << (v - 1))) && pair_id(v, k) <= seen + 1]
end

function prefixes(k::Int; depth::Int=min(4, 2k))
    adjacency(k) # Validate the supported size before factorials/bit operations.
    0 <= depth <= 2k || throw(ArgumentError("invalid split depth"))
    memo = Dict{Tuple{Int,Int},Int}()
    function completions(used, seen)
        count_ones(used) == 2k && return 1
        get!(memo, (used, seen)) do
            sum(completions(used | (1 << (v - 1)), max(seen, pair_id(v, k)))
                for v in choices(k, used, seen))
        end
    end
    parts = NamedTuple{(:code, :used, :seen, :count),Tuple{UInt64,Int,Int,Int}}[]
    function visit(d, code, used, seen)
        if d == depth
            push!(parts, (;code, used, seen, count=completions(used, seen)))
            return
        end
        for v in choices(k, used, seen)
            visit(d + 1, code | (UInt64(v) << (4d)), used | (1 << (v - 1)),
                max(seen, pair_id(v, k)))
        end
    end
    visit(0, UInt64(0), 0, 0)
    @assert sum(p.count for p in parts) == representative_count(k)
    parts
end

function enumerate_part!(codes, fidelity, acceptance, offset, part, initial, kernels, k, split)
    n = 2k
    states = [similar(initial) for _ in 1:n+1]
    copyto!(states[1], initial)
    for d in 0:split-1
        v = Int((part.code >> (4d)) & 0xf)
        VCS.walsh_step!(states[d + 2], states[d + 1], kernels[v])
    end
    cursor = offset
    function visit(d, code, used, seen)
        if d == n
            x = states[d + 1]
            isfinite(x[1]) && x[1] > 0 || error("invalid exact acceptance")
            codes[cursor] = code
            fidelity[cursor] = VCS.walsh_fidelity(x)
            acceptance[cursor] = x[1]
            cursor += 1
            return
        end
        for v in 1:n
            iszero(used & (1 << (v - 1))) || continue
            p = pair_id(v, k)
            p <= seen + 1 || continue
            VCS.walsh_step!(states[d + 2], states[d + 1], kernels[v])
            visit(d + 1, code | (UInt64(v) << (4d)), used | (1 << (v - 1)), max(seen, p))
        end
    end
    visit(split, part.code, part.used, part.seen)
    @assert cursor == offset + part.count
    nothing
end

"""Complete S_k order enumeration with all 2^(2k) Walsh coefficients (Float64).
Only label-equivalent orders are removed. Each returned row has weight k!.
Parameters are scalar and initial/auxiliary states isotropic, ensuring symmetry.
"""
function landscape(; k::Int=6, F0::Real=0.8, FA::Real, p::Real, parallel::Bool=true)
    G = adjacency(k)
    kernels = exact_walsh_kernels(exact_walsh_topology(G), FA, NoiseSpec(p, p))
    initial = isotropic_walsh_state(2k, F0)
    split = min(4, 2k)
    parts = prefixes(k; depth=split)
    offsets = cumsum([1; [part.count for part in parts]])
    count = representative_count(k)
    codes = Vector{UInt64}(undef, count)
    fidelity = Vector{Float64}(undef, count)
    acceptance = similar(fidelity)
    function runpart(i)
        enumerate_part!(codes, fidelity, acceptance, offsets[i], parts[i], initial, kernels, k, split)
    end
    # Each iteration owns its buffers and a disjoint output slice; kernels are read-only.
    if parallel
        Threads.@threads :dynamic for i in eachindex(parts)
            runpart(i)
        end
    else
        foreach(runpart, eachindex(parts))
    end
    @assert all(isfinite, fidelity) && all(x -> -1e-12 <= x <= 1 + 1e-12, fidelity)
    @assert all(x -> 0 < x <= 1 + 1e-12, acceptance)
    (;codes, fidelity, acceptance, orbit_size=factorial(k), labeled_count=factorial(2k))
end

end
