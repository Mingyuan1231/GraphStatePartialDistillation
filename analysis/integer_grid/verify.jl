# Check the published sequences with the exact conditional-state recurrence.
# The expensive search and exact enumeration are separate in grid.jl.
include("reference.jl")
const DATA = joinpath(@__DIR__, "data")

function verify_grid()
    header, rows... = readlines(joinpath(DATA, "four_graphs.csv"))
    columns = split(header, ',')
    seen = Set{Tuple{String,Int}}()
    complete = 0
    err2, err3 = 0.0, 0.0
    for row in rows
        fields = split(row, ',')
        @assert length(columns) == length(fields)
        r = Dict(zip(columns,fields))
        name = r["graph"]
        i = parse(Int,r["cell"])
        @assert 1 <= i <= 231 && !((name,i) in seen)
        push!(seen,(name,i))
        fa,p = grid(i)
        @assert (parse(Float64,r["FA"]),parse(Float64,r["p"])) == (fa,p)
        G = graph(name)
        n = size(G,1)
        @assert parse(Int,r["total"]) == factorial(n)
        K = exact_walsh_kernels(exact_walsh_topology(G),fa,NoiseSpec(p,p))
        x = isotropic_walsh_state(n,F0)
        for method in ("Fmax","immediate","look2","singles","pairs","triples")
            method == "triples" && r["status"] == "search" && continue
            seq = parse.(Int,split(r[method == "Fmax" ? "best" : method*"_order"],'-'))
            @assert sort(seq) == 1:n
            f = run_walsh_sequence(x,K,seq).fidelity
            @assert abs(f - parse(Float64,r[method])) < 2e-12
            @assert parse(Float64,r["Fmin"])-2e-12 <= f <= parse(Float64,r["Fmax"])+2e-12
        end
        if r["status"] == "complete"
            complete += 1
            err2 += parse(Float64,r["rmse_pair"])
            err3 += parse(Float64,r["rmse_triple"])
        else
            @assert r["status"] in ("search","paths") && isempty(r["rmse_triple"])
        end
    end
    @assert length(seen)==924 && complete==851
    println("Verified all 924 settings. Mean errors in the pair moments on the matched grid: ",
            (err2/complete,err3/complete))
end

# Compare newly generated cells with the published CSVs. Ties between
# different maximizing sequences are resolved by comparing fidelities.
function compare_csv(f)
    key = basename(f)
    expected = readlines(joinpath(DATA,key))
    computed = readlines(f)
    @assert first(computed) == first(expected)
    if key == "primary_orders_example.csv"
        sort!(computed)
        sort!(expected)
    end
    @assert length(computed) == length(expected)
    for (a,b) in zip(computed,expected)
        compare_fields(a,b)
    end
    println("Verified ",key)
end

function compare_fields(a,b; gridcell=false)
    x,y = split(a,','),split(b,',')
    @assert length(x)==length(y)
    for i in eachindex(x)
        x[i]==y[i] && continue
        gridcell && i==8 && continue  # A different representative may attain Fmax.
        @assert abs(parse(Float64,x[i])-parse(Float64,y[i])) < 1e-10 (i,x[i],y[i])
    end
end

function collect_grid()
    header, rows... = readlines(joinpath(DATA,"four_graphs.csv"))
    found = String[]
    for row in rows
        name,i = split(row,',')[1:2]
        f = joinpath(DEST,name,i*".csv")
        isfile(f) || continue
        col,values = readlines(f)
        @assert col==header
        compare_fields(values,row;gridcell=true)
        push!(found,values)
    end
    println("Compared ",length(found)," recomputed cells with the reference grid.")
    if length(found)==length(rows)
        atomic(joinpath(DEST,"four_graphs.csv"),[header; found])
    end
    for key in ("primary_orders_example.csv","primary_example.csv","branches.csv")
        f = joinpath(DEST,key)
        isfile(f) && compare_csv(f)
    end
end

verify_grid()
collect_grid()
