"""
Full-state exact propagation in Walsh (all stabilizer-moment) coordinates.
This stores all 2^n real coefficients. For
isotropic supplied auxiliaries and independent depolarizing/readout noise,
  x'_t = (a_v(t)*x_t + b_v*x_(t xor e_v))/2.
No dense 2^n by 2^n transition matrix is formed. Topology codes compress each
coefficient a_v(t) to a small table index, independent of the noise rates.
"""
struct ExactWalshTopology
    n::Int
    codes::Vector{Vector{UInt8}}
    support_sizes::Vector{Int}
end
struct ExactWalshKernel
    codes::Vector{UInt8}
    weights::Vector{Float64}
    parity_weight::Float64
    center_bit::Int
end
function exact_walsh_topology(G::AbstractMatrix)
    A=normalize_adjacency(G);n=size(A,1)
    1<=n<=26 || throw(ArgumentError("full Walsh backend supports 1:26 labels; state remains exponential"))
    N=1<<n;neighbors=[sum(UInt64(A[v,u])<<(u-1) for u in 1:n) for v in 1:n]
    # y(t)=A*t over GF(2), computed by a single-bit recurrence.
    parity=zeros(UInt64,N)
    @inbounds for t in 1:(N-1)
        bit=trailing_zeros(t)+1
        parity[t+1]=xor(parity[(t&(t-1))+1],neighbors[bit])
    end
    codes=Vector{Vector{UInt8}}(undef,n);sizes=Int[]
    for v in 1:n
        support=neighbors[v] | (UInt64(1)<<(v-1));push!(sizes,count_ones(support))
        code=Vector{UInt8}(undef,N)
        @inbounds for t in 0:(N-1)
            nonidentity=UInt64(t)|parity[t+1]
            k=count_ones(nonidentity&support)
            flag=(UInt64(t)&neighbors[v])!=0
            code[t+1]=UInt8(2*k+Int(flag))
        end
        codes[v]=code
    end
    ExactWalshTopology(n,codes,sizes)
end
function exact_walsh_kernels(topology::ExactWalshTopology,FA::Real,noise::NoiseSpec)
    F=check_probability(FA,"auxiliary fidelity");alpha=1-16*noise.p2/15
    map(1:topology.n) do v
        m=topology.support_sizes[v]
        kappa=F-(1-F)*exp2(-Float64(m))/(1-exp2(-Float64(m)))
        weights=[alpha^k*(flag==1 ? kappa : 1.0) for k in 0:m for flag in 0:1]
        ExactWalshKernel(topology.codes[v],weights,kappa*alpha^m*(1-2*noise.pm)^m,1<<(v-1))
    end
end
function isotropic_walsh_state(n::Integer,F0::Real)
    F=check_probability(F0,"input fidelity")
    inv=exp2(-Float64(n));x=fill(F-(1-F)*inv/(1-inv),1<<n);x[1]=1.0;x
end
function walsh_step!(out::Vector{Float64},x::Vector{Float64},kernel::ExactWalshKernel)
    bit=kernel.center_bit;b=kernel.parity_weight;codes=kernel.codes;weights=kernel.weights
    @inbounds @simd for i in eachindex(x)
        out[i]=.5*(weights[Int(codes[i])+1]*x[i]+b*x[xor(i-1,bit)+1])
    end
    out
end
walsh_fidelity(x::AbstractVector)=sum(x)/(length(x)*x[1])
function run_walsh_sequence(initial::Vector{Float64},kernels,sequence)
    x=copy(initial);out=similar(x)
    for v in sequence
        walsh_step!(out,x,kernels[v]);x,out=out,x
    end
    (;fidelity=walsh_fidelity(x),acceptance=x[1])
end
function walsh_transform!(x::Vector{Float64})
    stride=1
    while stride<length(x)
        @inbounds for base in 1:(2*stride):length(x),j in 0:(stride-1)
            a=x[base+j];b=x[base+j+stride];x[base+j]=a+b;x[base+j+stride]=a-b
        end
        stride*=2
    end
    x
end
