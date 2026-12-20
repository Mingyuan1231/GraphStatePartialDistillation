using LinearAlgebra, VertexCenteredSequence
BLAS.set_num_threads(1)
const VCS=VertexCenteredSequence
include("cluster_exact.jl")
include("rgs_exact.jl")
include("split_exact.jl")
const DEST=joinpath(@__DIR__,"work")
const F0=0.8
grid(i)=((80+mod(i-1,21))/100,div(i-1,21)*2/1000)
order(v)=join(v,'-')
function graph(name)
    name=="cluster_3x4" && return ClusterExact.rectangle().G
    name=="rgs_k6" && return RGSExact.adjacency()
    edges=name=="primary7" ? [(1,2),(2,3),(2,4),(3,5),(4,5),(5,6),(6,7)] :
        name=="depth2_tree" ? [(i÷2,i) for i in 2:7] : error(name)
    G=zeros(Int,7,7)
    for (i,j) in edges
        G[i,j]=G[j,i]=1
    end
    G
end
function atomic(path,lines)
    mkpath(dirname(path))
    tmp=path*".part."*string(getpid())
    open(tmp,"w") do f
        for l in lines
            println(f,l)
        end
    end
    mv(tmp,path;force=true)
end
function allseven(initial,K)
    X=[similar(initial) for i in 1:8];X[1].=initial
    a=zeros(Int,7)
    f=Float64[];s=Vector{Int}[]
    function visit(depth,left)
        if left==0
            push!(f,VCS.walsh_fidelity(X[8]));push!(s,copy(a))
            return
        end
        m=left
        while m!=0
            v=trailing_zeros(m)+1;bit=1<<(v-1);m-=bit
            a[depth]=v
            VCS.walsh_step!(X[depth+1],X[depth],K[v])
            visit(depth+1,left-bit)
        end
    end
    visit(1,127)
    @assert length(f)==5040
    (;f,s)
end

# Fig. 2(b) uses an additional hardware-noise setting between grid points.
function primary_example()
    fa,p = 0.85,0.001
    K = exact_walsh_kernels(exact_walsh_topology(graph("primary7")),fa,NoiseSpec(p,p))
    initial = isotropic_walsh_state(7,F0)
    e = allseven(initial,K)
    best = [7,6,3,5,4,1,2]
    swap = [1,6,3,5,4,7,2]
    score(a) = run_walsh_sequence(initial,K,a).fidelity
    @assert abs(score(best)-maximum(e.f)) < 1e-12
    @assert abs(score([7,6,4,5,3,1,2])-maximum(e.f)) < 1e-12
    data = [join((order(e.s[i]),e.f[i]),',') for i in sortperm(e.f)]
    atomic(joinpath(DEST,"primary_orders_example.csv"),["sequence,fidelity"; data])
    row = ("primary7",F0,fa,p,extrema(e.f)...,count(>(F0),e.f),length(e.f),order(best),order(swap),score(swap))
    atomic(joinpath(DEST,"primary_example.csv"),["graph,F0,FA,p,Fmin,Fmax,improving,total,best,leaf_swap,swapped_F",join(row,',')])
    for pre in ([7,6,5,3],[7,6,3,5])
        f,u = hidden_mass(pre,initial,K)
        println("Prefix ",pre," F=",f," U/F=",u/f," final F=",score([pre;4;1;2]))
    end
end

function hidden_mass(prefix,initial,K)
    n=length(K)
    x=copy(initial);y=similar(x)
    for v in prefix
        VCS.walsh_step!(y,x,K[v]);x,y=y,x
    end
    F=VCS.walsh_fidelity(x)
    VCS.walsh_transform!(x); x./=sum(x)
    remaining=sum((1<<(v-1) for v in setdiff(1:n,prefix));init=0)
    U=sum((x[j+1] for j in 1:(length(x)-1) if j & remaining == 0);init=0.)
    F,U
end

# RGS-K6 arm permutations preserve the fidelity. Count the unused arm labels
# after fixing the prefix to recover all labeled completions in Fig. 5.
function branch(prefix,land,initial,K)
    names=unique(mod1.(prefix,6))
    w=factorial(6-length(names))
    canonical=RGSExact.canonical(vcat(prefix,setdiff(1:12,prefix)),6)
    l=length(prefix)
    code=sum((UInt64(canonical[j])<<(4*(j-1)) for j in 1:l);init=UInt64(0))
    mask=(UInt64(1)<<(4*l))-1
    ids=findall(c->(c & mask)==code,land.codes)
    @assert length(ids)*w==factorial(12-l)
    vals=view(land.fidelity,ids)
    F,U=hidden_mass(prefix,initial,K)
    (order(prefix),F,U,length(ids)*w,extrema(vals)...)
end

function repeater(initial,K,fa,p,i)
    land=RGSExact.landscape(;F0,FA=fa,p)
    f=land.fidelity
    @assert length(f)==665280
    opt=collect(Iterators.flatten((j+6,j) for j in 1:6))
    lo,hi=extrema(f)
    best=abs(run_walsh_sequence(initial,K,opt).fidelity-hi)<1e-12 ? opt : RGSExact.decode(land.codes[argmax(f)])
    worst=RGSExact.decode(land.codes[argmin(f)])
    if i==32
        pre=[7,1,2,8,3,9]
        lines=["cell,FA,p,case,prefix,prefix_F,hidden_U,completions,Fmin,Fmax"]
        for (label,a) in (("all",Int[]),("common",pre),("next4",[pre;4]),("next10",[pre;10]))
            push!(lines,join((i,fa,p,label,branch(a,land,initial,K)...),','))
        end
        atomic(joinpath(DEST,"branches.csv"),lines)
    end
    (;lo,hi,best,worst,good=720*count(>(F0),f),near=minimum(abs.(f.-F0)))
end

function small(initial,K)
    e=allseven(initial,K)
    lo,hi=extrema(e.f)
    best=e.s[findfirst(x->abs(x-hi)<1e-12,e.f)]
    (;lo,hi,best,worst=e.s[argmin(e.f)],good=count(>(F0),e.f),near=minimum(abs.(e.f.-F0)))
end
