# Sequence Dependence in the Partial Distillation of Graph States

Code and data for the paper by Mingyuan Wang, [arXiv:2612.35645](https://arxiv.org/abs/2612.35645) (2026). [Read the PDF](https://arxiv.org/pdf/2612.35645).

The Julia implementation searches for a sequence of stabilizer checks with PairMoment. It retains single and pair error probabilities and uses a maximum-entropy closure. The paper uses a width-32 beam with a tree estimate to rank candidates. Reported output fidelities come from a separate evaluation of the selected sequences.

The [error propagation example in Figure 3](https://mingyuanwang.org/publications/sequence-dependence/#example) shows why exchanging two commuting stabilizer checks can change which errors survive.

## Reproduce the figures and tables

Run the commands below from the repository root. The Python scripts use the included data. They do not require Julia. The versions used for verification were Python 3.12 and Julia 1.12.6.

```sh
python -m pip install -r requirements.txt
python analysis/integer_grid/plot_primary.py
python analysis/integer_grid/plot_four_graphs.py
python analysis/integer_grid/resource_table.py
python table36/summarize.py
```

| Paper result | Input | Output |
| --- | --- | --- |
| Fig. 2 | Primary7 grid, 5,040 sequences at the marked point | `plot/paper_figures/Primary_orders.pdf` |
| Figs. 1, 3–7 | Graphs, four-graph grid and conditional branches of RGS-K6 | Six PDFs in `plot/paper_figures/` |
| Table I | Settings at which all four strategies increase fidelity | `analysis/integer_grid/data/resource_table.csv` |
| Table II | Graphs and independent fault counts for each fixed sequence | `table36/tableII.csv` |

## Select a sequence

Start Julia with `julia --project=.`. Only Julia standard libraries are needed. Vertices are numbered from 1. The following example uses the parameters of Fig. 2(b).

```julia
using VertexCenteredSequence
G = zeros(Int, 7, 7)
for (u,v) in [(1,2),(2,3),(2,4),(3,5),(4,5),(5,6),(6,7)]
    G[u,v] = G[v,u] = 1
end
plan = search_sequence_simple(G, 0.85; main_fidelity=0.8, p=0.001)
K = exact_walsh_kernels(exact_walsh_topology(G), 0.85, NoiseSpec(0.001,0.001))
output = run_walsh_sequence(isotropic_walsh_state(7,0.8), K, plan.sequence)
(plan.sequence, output.fidelity, output.acceptance)
```

The search uses `src/sequence_search.jl`, the update in `src/pair_update.jl` and the score in `src/fidelity_surrogate.jl`. The exact evaluation in the last two lines needs an array of length 2ⁿ and is intended for the small graphs.

## Exact benchmarks

`analysis/integer_grid/data/four_graphs.csv` contains 231 settings on each graph. The input fidelity is 0.8. The auxiliary fidelity `FA` spans 0.80 to 1.00 in steps of 0.01. The common gate and readout error probability `p` spans 0 to 0.02 in steps of 0.002. Cell numbers run from 1 to 231 with `FA` varying fastest. Probabilities and fidelities are stored as fractions unless the column name specifies percent.

- `Fmin`, `Fmax`, `best`, `improving` and `total` describe the exhaustive reference. Symmetry-equivalent sequences count with their full multiplicity. Fig. 2(d) resolves ties at zero hardware noise in the plotting script.
- `immediate` and `look2` use the exact conditional state for one- and two-step greedy selection. Both commit the first check of the chosen continuation. `singles`, `pairs` and `triples` compare the three moment models. The corresponding `_order` fields give the sequences. `rank1_acceptance` and `rank1_aux_qubits` refer to the selected PairMoment sequence.
- Fig. 7(a) uses the 851 rows with `status=complete`. The other rows mark infeasible four-sign completions during the third-order search (`search`) or the subsequent comparison (`paths`). The two RMSE columns measure errors in the pair moments along the same paths. Fig. 7(b) uses all 924 rows.
- The `uniform_` fields average unnormalized outputs over a fresh uniform permutation per attempt before conditioning. Table I compares the four strategies on their common purifying settings. The cost counts auxiliary qubits used up to the first failed check, including retries.
- `primary_example.csv` and `primary_orders_example.csv` describe the additional point in Fig. 2(b). `branches.csv` gives the RGS-K6 prefix and completion statistics in Fig. 5 at cell 32.

To verify the included sequences against the exact recurrence, run the last command below. To regenerate the data first, run the preceding commands. The 12-qubit enumerations are computationally intensive. They can be partitioned into disjoint, inclusive cell ranges on separate workers.

```sh
julia --project=. analysis/integer_grid/grid.jl example
julia --project=. analysis/integer_grid/grid.jl primary7 1 231
julia --project=. analysis/integer_grid/grid.jl depth2_tree 1 231
julia --project=. --threads=4 analysis/integer_grid/grid.jl rgs_k6 1 231
julia --project=. --threads=4 analysis/integer_grid/grid.jl cluster_3x4 1 231
julia --project=. analysis/integer_grid/verify.jl
```

Each run writes to `analysis/integer_grid/work/`. The verification script compares any regenerated cells with the reference and assembles `work/four_graphs.csv` when all 924 cells are present. The example also prints the prefix fidelities and hidden error ratios of Appendix C.1.

## Independent evaluation on 36 qubits

The initial fidelity is 0.60, the auxiliary fidelity is 0.96 and both hardware error rates are 1%. Graph 0 is the open square, graph 1 is the bridged square and graphs 2–11 are degree-preserving rewirings. The second command below checks every selected sequence and all 128 random permutations on each graph. The optional third command repeats the Monte Carlo simulation and checks its counts. Append graph IDs after `--simulate` to restrict the run.

```sh
python table36/graphs.py
julia --project=. table36/run.jl
julia --project=. table36/run.jl --simulate
```

`table36/edges.csv` lists the graphs. In `table36/independent/`, each file contains 64 batches for the PairMoment sequence and one aggregate per random sequence. All sequences on the same graph use the same 2²⁵ fault records. The counts record when the unique accepted input has zero label, when its output has zero label, and when both events occur. The summary script uses the input probabilities to weight these events as in Appendix C.4. Each random sequence is evaluated separately. For the rewired graphs the table pools the 1,280 random fidelities and averages the ten PairMoment fidelities. Use Julia 1.12.6 to replay the seeded random streams.

## Checks of the three propositions

```sh
python analysis/local_preparation.py
python analysis/verify_leaf_rule.py
python analysis/verify_reversal_circuit.py
```

These scripts verify single-fault counts, the leaf condition for isotropic preparations and reversal at the circuit level, including the biased-fault counterexample.

## Citation

If you use this code or the accompanying data, please cite the paper.

Mingyuan Wang, *Sequence Dependence in the Partial Distillation of Graph States*, [arXiv:2612.35645](https://arxiv.org/abs/2612.35645) [quant-ph] (2026).

```bibtex
@misc{wang2026sequence,
  author        = {Wang, Mingyuan},
  title         = {Sequence Dependence in the Partial Distillation of Graph States},
  year          = {2026},
  eprint        = {2612.35645},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  doi           = {10.48550/arXiv.2612.35645},
  url           = {https://arxiv.org/abs/2612.35645}
}
```

Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff).
