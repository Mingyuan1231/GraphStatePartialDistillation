# Compute the candidate orders before consulting any exhaustive reference.
include("reference.jl")
include("../third_order_model.jl")
const TOD=ThirdOrderDiagnostic
function shared_paths(G,FA,p,orders,fit,kernels)
    n=size(G,1)
    aux=prepare_compact_isotropic_auxiliaries(G,FA)
    noise=NoiseSpec(p,p)
    err=zeros(2,n)
    for seq in orders
        pair=isotropic_pair_state(n,.8)
        third=TOD.isotropic(fit.layout,.8)
        exact=isotropic_walsh_state(n,.8)
        other=similar(exact)
        for (depth,v) in enumerate(seq)
            pair=update_selected_pair_state(pair,aux[v],G,v,noise;closure=:maxent).state
            third=TOD.step(third,fit.plans[v],fit.layout).state
            VCS.walsh_step!(other,exact,kernels[v])
            other,exact=exact,other
            ref=TOD.from_exact(exact,fit.layout).pair
            for (r,state) in enumerate((pair,third.pair))
                err[r,depth]+=sum((state.M[i,j]-ref.M[i,j])^2 for i in 1:n for j in i+1:n)/binomial(n,2)
            end
        end
    end
    return vec(sum(sqrt.(err ./ length(orders)),dims=2))./n
end
function local_order(x,K,mode)
    m=collect(eachindex(K))
    a=Int[]
    y,z=similar(x),similar(x)
    x=copy(x)
    while !isempty(m)
        opts=Tuple{Int,Int,Float64}[]
        if mode!=:look2 || length(m)==1
            for i in m
                VCS.walsh_step!(y,x,K[i]);push!(opts,(i,0,VCS.walsh_fidelity(y)))
            end
        end
        if mode!=:single
            for i in m
                VCS.walsh_step!(y,x,K[i])
                for j in m
                    i==j && continue
                    VCS.walsh_step!(z,y,K[j]);push!(opts,(i,j,VCS.walsh_fidelity(z)))
                end
            end
        end
        best=maximum(last,opts)
        i,j,_=first(q for q in opts if q[3]>=best-1e-14)
        push!(a,i);filter!(!=(i),m)
        VCS.walsh_step!(y,x,K[i]);x,y=y,x
    end
    a
end
function costs(G,init,K,order,states)
    n=size(G,1);D=1<<n
    cost=vec(sum(G,dims=1)).+1
    x=copy(init); y=similar(x)
    charge=0.
    for v in order
        charge+=cost[v]*x[1]
        VCS.walsh_step!(y,x,K[v])
        x,y=y,x
    end
    F=VCS.walsh_fidelity(x); P=x[1]
    # The unnormalized average for S is the mean over all possible last checks.
    q=0.
    states[:,1] .= init
    @inbounds for set in 1:D-1
        k=count_ones(set)
        fill!(x,0.)
        unseen=0
        for v in 1:n
            mask=1<<(v-1)
            if (set&mask)==0
                unseen+=cost[v]
                continue
            end
            col=(set-mask)+1
            code=K[v].codes
            weights=K[v].weights
            beta=K[v].parity_weight
            @simd for j in 1:D
                x[j]+=weights[Int(code[j])+1]*states[j,col]+beta*states[xor(j-1,mask)+1,col]
            end
        end
        @simd for j in 1:D
            states[j,set+1]=x[j]/(2*k)
        end
        if k<n
            q+=states[1,set+1]*unseen/(n-k)/binomial(n,k)
        end
    end
    q+=sum(cost)/n
    # Draw a fresh uniform permutation per attempt. Average accepted
    # states before conditioning, so every accepted output has equal weight.
    final=states[:,end]; Q=final[1]

    (F,P,charge/P,VCS.walsh_fidelity(final),Q,q/Q)
end

function singles_search(G,FA,F0,p)
    A=normalize_adjacency(G)
    n=size(A,1)
    aux=prepare_compact_isotropic_auxiliaries(A,FA)
    plans=VCS.independent_check_plans(A,aux,NoiseSpec(p,p))
    initial=fill((1-F0)/(1-exp2(-Float64(n)))/2,n)
    step(s,v)=VCS.independent_step(s,plans[v])
    score(s)=independent_log_fidelity(s).log_value
 beam=[(sequence=Int[],remaining=collect(1:n),state=copy(initial),score=score(initial),cumulative_acceptance=1.)]
 while !isempty(first(beam).remaining)
  children=NamedTuple[]
  for node in beam,(index,v) in enumerate(node.remaining)
   z=step(node.state,v);s=z.q
   remaining=deleteat!(copy(node.remaining),index);sequence=[node.sequence;v]
   acceptance=node.cumulative_acceptance*z.acceptance
   if length(node.remaining)==2
    w=only(remaining);z=step(s,w);s=z.q
    push!(sequence,w);empty!(remaining);acceptance*=z.acceptance
   end
   push!(children,(sequence,remaining,state=s,score=score(s),cumulative_acceptance=acceptance))
   sort!(children,by=node->(-node.score,node.sequence));length(children)>32 && pop!(children)
  end
  beam=children
 end
 best=first(beam)
 return best.sequence
end

function strategies(G,fa,p,states,x,K)
    exact(a)=run_walsh_sequence(x,K,a)
    gr=local_order(x,K,:single)
    look=local_order(x,K,:look2)
    ons=singles_search(G,fa,F0,p)
    fit=search_sequence_simple(G,fa;main_fidelity=F0,p)
    pair=fit.sequence
    tri="";ft="";stage="search";scores=Any["",""]
    try
        triple=TOD.search(G,fa,F0,p)
        @assert triple.transitions==fit.transitions
        ts=first(triple.ranked_candidates).sequence
        tri=order(ts);ft=exact(ts).fidelity
        stage="paths"
        unionpaths=unique([r.sequence for collection in (fit.ranked_candidates,triple.ranked_candidates) for r in collection])
        scores=shared_paths(G,fa,p,unionpaths,triple,K)
        stage="complete"
    catch e
        e isa ArgumentError && occursin("infeasible",sprint(showerror,e)) || rethrow()
    end
    c=costs(G,x,K,pair,states)
    @assert abs(c[1]-exact(pair).fidelity)<1e-12 && abs(c[2]-exact(pair).acceptance)<1e-12
    paths=(gr,look,ons,pair)
    fid=map(a->exact(a).fidelity,paths)
    (fid...,ft,stage,scores...,c[2:end]...,map(order,paths)...,tri)
end

function run_grid(name,ids)
    G=graph(name)
    n=size(G,1)
    x=isotropic_walsh_state(n,F0)
    top=exact_walsh_topology(G)
    states=Matrix{Float64}(undef,1<<n,1<<n)
    cuts=name=="cluster_3x4" ? SplitExact.plan(ClusterExact.rectangle()) : nothing
    for i in ids
        @assert 1<=i<=231
        VCS.clear_hardware_caches!()
        fa,p=grid(i)
        K=exact_walsh_kernels(top,fa,NoiseSpec(p,p))
        candidates=strategies(G,fa,p,states,x,K)
        r=n==7 ? small(x,K) : name=="cluster_3x4" ? SplitExact.solve(cuts,x,K) : repeater(x,K,fa,p,i)
        @assert -1e-12<=r.lo<=r.hi<=1+1.e-12 && r.near>1e-12
        @assert abs(r.hi-run_walsh_sequence(x,K,r.best).fidelity)<2e-12
        @assert abs(r.lo-run_walsh_sequence(x,K,r.worst).fidelity)<2e-12
        row=(name,i,F0,fa,p,r.lo,r.hi,order(r.best),r.good,factorial(n),candidates...)
        atomic(joinpath(DEST,name,"$i.csv"),["graph,cell,F0,FA,p,Fmin,Fmax,best,improving,total,immediate,look2,singles,pairs,triples,status,rmse_pair,rmse_triple,rank1_acceptance,rank1_aux_qubits,uniform_fidelity,uniform_acceptance,uniform_aux_qubits,immediate_order,look2_order,singles_order,pairs_order,triples_order",join(row,',')])
        println(name," cell ",i," gap ",r.hi-candidates[4])
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    if ARGS==["example"]
        primary_example()
    else
        name,first_id,last_id=ARGS
        run_grid(name,parse(Int,first_id):parse(Int,last_id))
    end
end
