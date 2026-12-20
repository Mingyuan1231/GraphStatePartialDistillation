module VertexCenteredSequence

include("graph_utils.jl")
include("pair_state.jl")

# Isotropic star marginals from Appendix A.3. The center is first.
struct AuxiliaryState
    center::Int
    local_to_main::Vector{Int}
    moments::PairMoment
    center_triples::Matrix{NTuple{8,Float64}}
    function AuxiliaryState(center::Integer, support::AbstractVector{<:Integer},
        fidelity::Real, ::Val{:isotropic})
        labels=Int.(collect(support));m=length(labels)
        m>0 && labels[1]==center && length(unique(labels))==m ||
            throw(ArgumentError("invalid auxiliary support"))
        F=check_probability(fidelity,"auxiliary fidelity")
        alpha=(1-F)/(1-exp2(-Float64(m)))
        triples=Matrix{NTuple{8,Float64}}(undef,m,m)
        for i in 1:m,j in 1:m
            k=length(unique((i,j,1)));cells=zeros(8)
            for a in 0:1,b in 0:1,c in 0:1
                (i==j && a!=b || i==1 && a!=c || j==1 && b!=c) && continue
                cells[4a+2b+c+1]=a+b+c==0 ?
                    F+alpha*(exp2(-Float64(k))-exp2(-Float64(m))) : alpha*exp2(-Float64(k))
            end
            triples[i,j]=Tuple(cells)
        end
        new(Int(center), labels, isotropic_pair_state(m,F), triples)
    end
end
"""Analytic isotropic auxiliary marginals with polynomial storage, including unbounded degree."""
function prepare_compact_isotropic_auxiliaries(G::AbstractMatrix,FA::Real)
    A=normalize_adjacency(G);size(A,1)>0 || throw(ArgumentError("graph must be nonempty"))
    Dict(v=>AuxiliaryState(v,detector_support(A,v),FA,Val(:isotropic)) for v in axes(A,1))
end

include("hardware_channels.jl")
include("moment_closure.jl")
include("pair_update.jl")
include("fidelity_surrogate.jl")
include("sequence_search.jl")
include("independent_state.jl")
include("exact_walsh_reference.jl")

export search_sequence_simple, prepare_compact_isotropic_auxiliaries,
    NoiseSpec, PairMoment, correlation_tree_log_fidelity,
    independent_log_fidelity, isotropic_pair_state, normalize_adjacency,
    exact_walsh_topology, exact_walsh_kernels, isotropic_walsh_state,
    run_walsh_sequence, update_selected_pair_state
end
