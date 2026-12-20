# Exact rectangular-cluster reference. The local Walsh matrix is symmetric.
# Group six-site orders by the relative order of vertices at distance <=2.
# Swapping two more distant checks preserves the operator at all noise rates.
module SplitExact
using VertexCenteredSequence, LinearAlgebra
const V=VertexCenteredSequence
struct Half
    seq::Vector{Vector{Int}}
    count::Vector{Int}
    support::Vector{Int}
end
struct Cut
    left::Half
    right::Half
    orbit::Int
end
sites(s,n)=[v for v in 1:n if !iszero(s & (1<<(v-1)))]
function half(s,n,pairs)
    labels=sites(s,n)
    paths=Vector{Int}[]
    weights=Int[]
    seen=Dict{UInt64,Int}()
    ranks=zeros(Int,n)
    order=zeros(Int,length(labels))
    function visit(k,rem)
        if rem==0
            id=zero(UInt64)
            for (a,b) in pairs
                id=(id<<1)|UInt64(ranks[a]<ranks[b])
            end
            idx=get(seen,id,0)
            if idx==0
                push!(paths,copy(order))
                push!(weights,1)
                seen[id]=length(paths)
            else
                weights[idx]+=1
            end
            return
        end
        pending=rem
        while pending!=0
            v=trailing_zeros(pending)+1
            bit=1<<(v-1)
            pending-=bit
            order[k]=v
            ranks[v]=k
            visit(k+1,rem-bit)
            ranks[v]=0
        end
    end
    visit(1,s)
    @assert sum(weights)==factorial(length(labels))
    Half(paths,weights,[t+1 for t in 0:(1<<n)-1 if (t & s)==t])
end
function plan(top)
    G,n=top.G,top.n
    @assert iseven(n)
    dep=G+G*G
    pairs=[(a,b) for a in 1:n for b in a+1:n if dep[a,b]>0]
    @assert length(pairs)<=64
    cuts=Cut[]
    allbits=(1<<n)-1
    for s in 1:allbits-1
        count_ones(s)==n÷2 || continue
        orbit=unique([sum(1<<(g[v]-1) for v in sites(s,n)) for g in top.group])
        s==minimum(orbit) || continue
        push!(cuts,Cut(half(s,n,pairs),half(allbits-s,n,pairs),length(orbit)))
    end
    @assert sum(c.orbit*sum(c.left.count)*sum(c.right.count) for c in cuts)==factorial(n)
    cuts
end
function propagate(h,initial,K)
    x=similar(initial)
    y=similar(x)
    out=Matrix{Float64}(undef,length(x),length(h.seq))
    @inbounds for (i,path) in enumerate(h.seq)
        copyto!(x,initial)
        for v in path
            V.walsh_step!(y,x,K[v])
            x,y=y,x
        end
        copyto!(out,(i-1)*length(x)+1,x,1,length(x))
    end
    out
end
# A reversed suffix acting on the acceptance functional e_0 has support
# only on masks contained in that suffix. Each vertex is visited just once.
function acceptance(h,K)
    z=zeros(Float64,length(K[1].codes))
    out=Matrix{Float64}(undef,length(h.support),length(h.seq))
    @inbounds for (i,path) in enumerate(h.seq)
        z[1]=1.
        mask=0
        for v in path
            k=K[v]
            t=mask
            while true
                z[t+k.center_bit+1]=.5*k.parity_weight*z[t+1]
                z[t+1]*=.5*k.weights[Int(k.codes[t+1])+1]
                t==0 && break
                t=(t-1)&mask
            end
            mask+=k.center_bit
        end
        for (j,t) in enumerate(h.support)
            out[j,i]=z[t]
        end
    end
    out
end
function evaluate(c,initial,K)
    a,b=c.left,c.right
    X=propagate(a,initial,K)
    Y=propagate(b,ones(length(initial)),K)
    # Each column of Y is M_suffix^T * ones, hence J=(Y^T X)/2^n.
    J=transpose(Y)*X
    P=transpose(acceptance(b,K))*X[b.support,:]
    lo=Inf;hi=-Inf;near=Inf;good=0
    ilo=jlo=ihi=jhi=0
    @inbounds for j in axes(J,2), i in axes(J,1)
        p=P[i,j]
        f=J[i,j]/(p*length(initial))
        0<p<=1+1.e-12 && 0<=f<=1+1.e-12 || error("bad exact probability")
        if f<lo
            lo=f;ilo=i;jlo=j
        end
        if f>hi
            hi=f;ihi=i;jhi=j
        end
        near=min(near,abs(f-.8))
        if f>.8
            good+=a.count[j]*b.count[i]
        end
    end
    path(i,j)=vcat(a.seq[j],reverse(b.seq[i]))
    (;lo,hi,near,good=good*c.orbit,worst=path(ilo,jlo),best=path(ihi,jhi))
end
function solve(cuts,initial,K)
    results=Vector{NamedTuple{(:lo,:hi,:near,:good,:worst,:best),Tuple{Float64,Float64,Float64,Int,Vector{Int},Vector{Int}}}}(undef,length(cuts))
    Threads.@threads :dynamic for i in eachindex(cuts)
        results[i]=evaluate(cuts[i],initial,K)
    end
    low=argmin(r->r.lo,results);high=argmax(r->r.hi,results)
    for (o,f) in ((low.worst,low.lo),(high.best,high.hi))
        @assert abs(run_walsh_sequence(initial,K,o).fidelity-f)<2.e-12
    end
    (;lo=low.lo,hi=high.hi,near=minimum(r.near for r in results),
      good=sum(r.good for r in results),worst=low.worst,best=high.best)
end
end
