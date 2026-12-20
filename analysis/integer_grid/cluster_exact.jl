module ClusterExact
function rectangle(rows::Int=3, columns::Int=4)
    rows >= 2 && columns >= 2 && rows != columns && rows * columns <= 12 ||
        throw(ArgumentError("require rows and columns >= 2, unequal, and at most 12 vertices"))
    n = rows * columns
    G = zeros(Int, n, n)
    index(r, c) = (r - 1) * columns + c
    for r in 1:rows, c in 1:columns
        v = index(r, c)
        r < rows && (G[v, index(r + 1, c)] = G[index(r + 1, c), v] = 1)
        c < columns && (G[v, index(r, c + 1)] = G[index(r, c + 1), v] = 1)
    end
    group = [[index(fliprow ? rows + 1 - r : r, flipcol ? columns + 1 - c : c)
        for r in 1:rows for c in 1:columns] for (fliprow, flipcol) in
        ((false, false), (true, false), (false, true), (true, true))]
    @assert length(unique(group)) == 4 && all(p -> G[p, p] == G, group)
    (;n,G,group)
end
end
