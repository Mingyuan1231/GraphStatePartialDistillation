"""Single-site target approximation. Auxiliaries and hardware marginals remain exact.
Only q is propagated; all off-diagonal target moments are reset to q_i*q_j.
A prepared check stores O(n) weights and costs O(n) per transition.
"""
struct IndependentCheckPlan
    numerator::Array{Float64,3}
    acceptance::NTuple{2,Float64}
    center::Int
end
function independent_check_plans(G::AbstractMatrix,aux,noise::NoiseSpec)
    A=normalize_adjacency(G);n=size(A,1)
    map(1:n) do v
        detector=aux[v];transfers,indices=detector_transfer_metadata(detector,n)
        channels=[step_single_channel_normalized(A,v,i,noise) for i in 1:n]
        qb=detector.moments.q[1];h=channels[v]
        eta0=h[1,1]+h[2,1];eta1=h[1,2]+h[2,2]
        acceptance=((1-qb)*eta0+qb*eta1,qb*eta0+(1-qb)*eta1)
        numerator=zeros(2,2,n)
        for i in 1:n,si in 0:1,sv in 0:1,bi in 0:1,bv in 0:1
            pb=transfers[i] ? binary_pair_probability(bi,bv,detector.moments.q[indices[i]],qb,detector.moments.M[indices[i],1]) :
                (bi==0 ? (bv==1 ? qb : 1-qb) : 0.)
            numerator[si+1,sv+1,i]+=pb*channels[i][xor(xor(si,bi),1)+1,xor(sv,bv)+1]
        end
        IndependentCheckPlan(numerator,acceptance,v)
    end
end
function independent_step(q::Vector{Float64},plan::IndependentCheckPlan)
    v=plan.center;qv=q[v];alpha=(1-qv)*plan.acceptance[1]+qv*plan.acceptance[2]
    alpha>0 || throw(ArgumentError("zero acceptance"))
    out=similar(q);w=plan.numerator
    for i in eachindex(q)
        qi=q[i]
        z= i==v ? (1-qv)*w[1,1,i]+qv*w[2,2,i] :
            (1-qi)*(1-qv)*w[1,1,i]+qi*(1-qv)*w[2,1,i]+(1-qi)*qv*w[1,2,i]+qi*qv*w[2,2,i]
        out[i]=clamp(z/alpha,0.,1.)
    end
    (;q=out,acceptance=alpha)
end
