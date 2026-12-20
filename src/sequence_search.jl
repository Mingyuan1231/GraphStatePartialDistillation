"""Fixed width-32 PairMoment beam with maxent closure and correlation-tree scoring."""
function search_sequence_pairmoment(
    initial_state::PairMoment,
    auxiliaries::AbstractDict{<:Integer,AuxiliaryState},
    G::AbstractMatrix,
    noise::NoiseSpec,
)
    beam_width = 32
    A = normalize_adjacency(G)
    remaining = collect(axes(A, 1))
    beam = [(
        sequence=Int[],
        remaining=remaining,
        state=copy(initial_state),
        score=correlation_tree_log_fidelity(initial_state).log_value,
        cumulative_acceptance=1.0,
    )]
    transitions = 0
    while !isempty(first(beam).remaining)
        children = NamedTuple[]
        for node in beam, (index, vertex) in enumerate(node.remaining)
            update = update_selected_pair_state(
                node.state,
                auxiliaries[vertex],
                A,
                vertex,
                noise;
                closure=:maxent,
            )
            transitions += 1
            child_remaining = deleteat!(copy(node.remaining), index)
            child_sequence = [node.sequence; vertex]
            child_acceptance = node.cumulative_acceptance * update.acceptance
            if length(node.remaining) == 2
                last_vertex = only(child_remaining)
                update = update_selected_pair_state(update.state, auxiliaries[last_vertex],
                    A, last_vertex, noise; closure=:maxent)
                transitions += 1
                push!(child_sequence, last_vertex)
                empty!(child_remaining)
                child_acceptance *= update.acceptance
            end
            fidelity = correlation_tree_log_fidelity(update.state)
            push!(children, (
                sequence=child_sequence,
                remaining=child_remaining,
                state=update.state,
                score=fidelity.log_value,
                cumulative_acceptance=child_acceptance,
            ))
            # Stream the top B children instead of storing B*n PairMoments.
            sort!(children, by=node -> (-node.score, node.sequence))
            length(children)>beam_width && pop!(children)
        end
        beam = children
    end
    best = first(beam)
    return (
        sequence=best.sequence,
        final_state=best.state,
        final_fidelity=correlation_tree_log_fidelity(best.state),
        cumulative_acceptance=best.cumulative_acceptance,
        finalists=beam,
        beam_width=beam_width,
        transitions=transitions,
        algorithm=:pairmoment_tree_beam32,
    )
end

"""
    search_sequence_simple(G, FA; main_fidelity=FA, p=0.0)

Run a width-32 search from the empty prefix with isotropic preparations
and equal gate and readout error rates. The final beam is already ranked
by the PairMoment log score, with lexicographic ties.
"""
function search_sequence_simple(G::AbstractMatrix, FA::Real;
    main_fidelity::Real=FA, p::Real=0.0)
    A = normalize_adjacency(G)
    initial = isotropic_pair_state(size(A, 1), main_fidelity)
    aux = prepare_compact_isotropic_auxiliaries(A, FA)
    beam = search_sequence_pairmoment(initial, aux, A, NoiseSpec(p, p))
    ranked_candidates = [(sequence=node.sequence, score=node.score,
                          estimated_acceptance=node.cumulative_acceptance)
                         for node in beam.finalists]
    return (sequence=beam.sequence, final_state=beam.final_state,
            fidelity=beam.final_fidelity.value,
            cumulative_acceptance=beam.cumulative_acceptance,
            transitions=beam.transitions, beam_width=beam.beam_width,
            beam_finalists=length(ranked_candidates),
            algorithm=beam.algorithm, ranked_candidates=ranked_candidates)
end
