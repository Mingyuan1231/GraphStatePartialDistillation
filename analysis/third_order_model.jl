module ThirdOrderDiagnostic
using VertexCenteredSequence
const VCS=VertexCenteredSequence

"""Packed stabilizer moments of orders 0:3, equivalent to (q,M,T).
Geometry and transition plans are shared by all search nodes, not state storage.
"""
struct Layout
 n::Int
 masks::Vector{Int}
 index::Dict{Int,Int}
end
function Layout(n::Int)
 1<=n<=60 || throw(ArgumentError("requires 1:60 labels"))
 masks=[0;[1<<(i-1) for i in 1:n]]
 append!(masks,[(1<<(i-1))|(1<<(j-1)) for i in 1:n for j in i+1:n])
 append!(masks,[(1<<(i-1))|(1<<(j-1))|(1<<(k-1)) for i in 1:n for j in i+1:n for k in j+1:n])
 Layout(n,masks,Dict(m=>i for (i,m) in enumerate(masks)))
end
struct State
 x::Vector{Float64}
 pair::PairMoment
end
Base.copy(s::State)=State(copy(s.x),copy(s.pair))
function project_pair(x,layout)
 n=layout.n;idx=layout.index;q=zeros(n);M=zeros(n,n)
 for i in 1:n
  a=1<<(i-1);q[i]=(1-x[idx[a]])/2;M[i,i]=q[i]
  for j in 1:i-1
   b=1<<(j-1)
   M[i,j]=M[j,i]=(1-x[idx[a]]-x[idx[b]]+x[idx[a|b]])/4
  end
 end
 PairMoment(q,M;atol=1e-8)
end
function isotropic(layout::Layout,F0)
 inv=exp2(-Float64(layout.n));x=fill(F0-(1-F0)*inv/(1-inv),length(layout.masks));x[1]=1.
 State(x,project_pair(x,layout))
end
function from_exact(x,layout)
 low=[x[m+1]/x[1] for m in layout.masks]
 State(low,project_pair(low,layout))
end

struct Plan
 weights::Vector{Float64}
 parity_weight::Float64
 center_index::Int
 partners::Vector{Int}
 fourth_indices::Matrix{Int}
end
function plans(G,FA,p,layout)
 A=normalize_adjacency(G);n=layout.n;alpha=1-16p/15
 neighbors=[sum(A[v,u]<<(u-1) for u in 1:n) for v in 1:n]
 map(1:n) do v
  bit=1<<(v-1);support=neighbors[v]|bit;m=count_ones(support)
  kappa=FA-(1-FA)*exp2(-Float64(m))/(1-exp2(-Float64(m)))
  weights=Float64[];partners=Int[];fourths=Vector{Int}[]
  for t in layout.masks
   parity=0
   for u in 1:n
    (t&(1<<(u-1)))!=0 && (parity=xor(parity,neighbors[u]))
   end
   push!(weights,alpha^count_ones((t|parity)&support)*((t&neighbors[v])!=0 ? kappa : 1.))
   partner=xor(t,bit)
   if count_ones(partner)<=3
    push!(partners,layout.index[partner])
   else
    bits=[1<<(u-1) for u in 1:n if partner&(1<<(u-1))!=0]
    indices=[layout.index[sum(bits[u] for u in 1:4 if s&(1<<(u-1))!=0;init=0)] for s in 0:14]
    push!(fourths,indices);push!(partners,-length(fourths))
   end
  end
  Plan(weights,kappa*alpha^m*(1-2p)^m,layout.index[bit],partners,
       isempty(fourths) ? zeros(Int,15,0) : reduce(hcat,fourths))
 end
end

const PARITY=[iseven(count_ones(m)) ? 1. : -1. for m in 0:15]
"""Maximum-entropy four-bit marginal with all moments of order <=3 fixed.
Only the four-body Walsh coefficient is unknown. No global distribution is built.
"""
function fourth_closure(x,indices)
 cells=Vector{Float64}(undef,16)
 for j in 1:15;cells[j]=x[indices[j]];end
 cells[16]=0.;VCS.walsh_transform!(cells);cells ./= 16
 lo=-1.;hi=1.
 for j in 1:16
  if PARITY[j]>0;lo=max(lo,-16cells[j]);else;hi=min(hi,16cells[j]);end
 end
 lo<=hi+1e-9 || throw(ArgumentError("infeasible four-bit marginal: [$lo,$hi]"))
 lo>hi && return (lo+hi)/2
 for _ in 1:48
  hi-lo<=1e-12 && break
  mid=(lo+hi)/2;positive=1.;negative=1.
  for j in 1:16
   p=max(0.,cells[j]+PARITY[j]*mid/16)
   if PARITY[j]>0;positive*=p;else;negative*=p;end
  end
  # dH/dx4 = (log product_odd - log product_even)/16.
  if negative>positive;lo=mid;else;hi=mid;end
 end
 (lo+hi)/2
end
function step(s::State,plan::Plan,layout::Layout)
 x=s.x;den=1+plan.parity_weight*x[plan.center_index]
 den>0 || throw(ArgumentError("zero acceptance"))
 out=similar(x)
 for i in eachindex(x)
  j=plan.partners[i]
  partner=j>0 ? x[j] : fourth_closure(x,@view plan.fourth_indices[:,-j])
  out[i]=(plan.weights[i]*x[i]+plan.parity_weight*partner)/den
 end
 out[1]=1.
 (;state=State(out,project_pair(out,layout)),acceptance=den/2)
end
score(s::State)=correlation_tree_log_fidelity(s.pair).log_value

"""Use the same prefix search and tree score as PairMoment, propagating triples."""
function search(G,FA,F0,p)
 layout=Layout(size(G,1));pl=plans(G,FA,p,layout);initial=isotropic(layout,F0)
 n=layout.n;transitions=0
 beam=[(sequence=Int[],remaining=collect(1:n),state=copy(initial),score=score(initial),acceptance=1.)]
 while !isempty(first(beam).remaining)
  children=NamedTuple[]
  for node in beam,(index,v) in enumerate(node.remaining)
   z=step(node.state,pl[v],layout);transitions+=1
   remaining=deleteat!(copy(node.remaining),index);sequence=[node.sequence;v]
   acceptance=node.acceptance*z.acceptance
   if length(node.remaining)==2
    w=only(remaining);z=step(z.state,pl[w],layout);transitions+=1
    push!(sequence,w);empty!(remaining);acceptance*=z.acceptance
   end
   push!(children,(sequence,remaining,state=z.state,score=score(z.state),acceptance))
   sort!(children,by=node->(-node.score,node.sequence));length(children)>32 && pop!(children)
  end
  beam=children
 end
 ranked_candidates=[(sequence=z.sequence,score=z.score,estimated_acceptance=z.acceptance) for z in beam]
 (;ranked_candidates,transitions,layout,plans=pl)
end
end
