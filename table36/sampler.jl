# Independent circuit-fault evaluation of fixed permutations. No planning code is used.
using Random
const BATCHES=64
const PER_BATCH=524288
const BIT=UInt64(1)
bit(u)=BIT<<(u-1)
function neighbors(g)
    adj=[Int[] for _ in 1:36]
    for row in readlines(joinpath(@__DIR__,"edges.csv"))[2:end]
        id,a,b=parse.(Int,split(row,','))
        if id==g; push!(adj[a],b); push!(adj[b],a); end
    end
    foreach(sort!,adj)
    adj
end

# M[i,v] contains labels checked strictly after v in order i.
function suffixes(orders)
    n=length(orders[1])
    M=zeros(UInt64,length(orders),n)
    for (i,path) in enumerate(orders)
        @assert sort(path)==1:n
        mask=zero(UInt64)
        for u in reverse(path)
            M[i,u]=mask
            mask |= bit(u)
        end
    end
    M
end

# A flip caused by check u enters the compatible input iff its site is later
# than u. Multiple faults at a check can be applied separately by linearity.
function batch!(counts,M,adj,fa,p2,pm,rng,reps)
    n=length(adj)
    nmasks=[sum(bit,adj[v];init=zero(UInt64)) for v in 1:n]
    supports=[[v;adj[v]] for v in 1:n]
    readout=[(1-(1-2pm)^length(row))/2 for row in supports]
    # Sample the same nonzero label uniformly without materializing a full
    # table for each of the high-degree auxiliary states.
    labels=[Base.OneTo((1<<length(s))-1) for s in supports]
    input=zeros(UInt64,size(M,1))
    fill!(counts,0)
    @inbounds for record in 1:reps
        fill!(input,0)
        c=zero(UInt64); total=zero(UInt64)
        for v in 1:n
            delta=zero(UInt64)
            if rand(rng)<1-fa
                s=rand(rng,labels[v])
                c ⊻= (s&1)*bit(v)
                for (j,u) in enumerate(adj[v])
                    if !iszero((s>>j)&1); delta ⊻= bit(u); end
                end
            end
            if rand(rng)<readout[v]; c ⊻= bit(v); end
            for u in supports[v]
                if rand(rng)<p2
                    # 15 equally likely nonidentity (target X,Z, auxiliary X,Z) words.
                    code=rand(rng,1:15)
                    if isodd(code); delta ⊻= nmasks[u]; end
                    if !iszero(code&2); delta ⊻= bit(u); end
                    if !iszero(code & (u==v ? 8 : 4)); c ⊻= bit(v); end
                end
            end
            if !iszero(delta)
                total ⊻= delta
                @simd for i in eachindex(input)
                    input[i] ⊻= delta & M[i,v]
                end
            end
        end
        @simd for i in eachindex(input)
            initial=input[i] ⊻ c
            counts[i,1]+=iszero(initial)
            counts[i,2]+=initial==total
            counts[i,3]+=iszero(initial) & iszero(total)
        end
    end
    counts
end

function sample(adj,orders,fa,p2,pm,seed;nb=BATCHES,per=PER_BATCH)
    rng=Xoshiro(seed)
    M=suffixes(orders)
    counts=Array{Int}(undef,length(orders),3,nb)
    for j in 1:nb
        batch!(view(counts,:,:,j),M,adj,fa,p2,pm,rng,per)
    end
    counts
end
