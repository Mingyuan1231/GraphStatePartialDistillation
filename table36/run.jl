using VertexCenteredSequence
include("sampler.jl")

function reproduce(g, simulate)
    adj = neighbors(g)
    A = zeros(Int,36,36)
    for (i,row) in enumerate(adj), j in row
        A[i,j] = 1
    end
    @assert sum(A) == (g == 1 ? 110 : 120)
    VertexCenteredSequence.clear_hardware_caches!()
    plan = search_sequence_simple(A,0.96; main_fidelity=0.6,p=0.01)
    @assert plan.transitions == 20228
    rng = Xoshiro(376500+g)
    paths = vcat([plan.sequence], [randperm(rng,36) for _ in 1:128])
    file = "g$(g)_60_96_10.csv"
    original = readlines(joinpath(@__DIR__,"independent",file))
    for (i,path) in enumerate(paths)
        @assert join(path,'-') == split(original[i == 1 ? 2 : i+64],',')[2] "graph $g path $i"
    end
    println("Verified 129 sequences for graph $g")
    flush(stdout)
    simulate || return
    n = PER_BATCH
    C = sample(adj,paths,.96,.01,.01,169000000+g)
    out = joinpath(mkpath(joinpath(@__DIR__,"recomputed")),file)
    open(out,"w") do f
        println(f,"method,sequence,batch,records,input_zero,output_zero,both_zero")
        for j=1:64
            println(f,join(("PM",join(paths[1],'-'),j,n,C[1,:,j]...),','))
        end
        for i=1:128
            println(f,join(("r$i",join(paths[i+1],'-'),0,64*n,vec(sum(C[i+1,:,:],dims=2))...),','))
        end
    end
    @assert readlines(out) == original
    println("Verified counts for graph $g")
end

ids = setdiff(ARGS,["--simulate"])
for g in (isempty(ids) ? (0:11) : parse.(Int,ids))
    reproduce(g, "--simulate" in ARGS)
end
