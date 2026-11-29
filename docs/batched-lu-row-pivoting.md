# Batched LU with free row pivoting on a fixed pattern (idea, not tried)

Status: an idea to measure, nothing implemented. Tracked as #98 in `docs/tasks.md`.

## Why the device needs moves the CPU does not

Both sides run ONE symbolic analysis of the fixed Jacobian (OLF's `FixedStructure` pattern on the CPU, the superset
CSR pattern on the device). The difference is in the numerical factorization:

- **CPU (KLU).** The analysis fixes the fill-reducing ordering only. Each numerical factorization chooses its pivots
  from the values (partial pivoting within the ordering): `FixedJacobian.updateLu` tries the previous pivots, and
  factorizes again with fresh ones when one has become zero or grown too much (`lu.update(false)`); the security
  analysis forgets the pivots before each simulation (`AcLoadFlowContext.forgetPivots`). KLU is left-looking
  (Gilbert-Peierls): it computes the pattern of each column of L and U during the factorization, from the pivots it
  just chose, so a row swap that creates fill simply creates it. A slot with a zero or tiny diagonal costs nothing:
  another row of the column becomes its pivot.
- **Device (cuDSS uniform batch, and our batched LU).** Every lane shares ONE pattern of factors, one level schedule
  and one memory layout (`entry * capacity + lane`, so a warp reads 32 lanes of one entry contiguously). That is
  where the throughput comes from. A free row swap on one lane would give that lane its own fill, its own
  dependencies and its own layout: the batch would become a loop of single factorizations. So pivoting is restricted
  to what keeps the pattern common:
  - cuDSS: pivoting inside each supernode's diagonal block; no matching at the uniform-batch analysis, static
    pivoting (a perturbed pivot, which returns a wrong `dx` with a matching residual) otherwise;
  - ours (`native/cuda/lu/batched_lu.cuh`): the fast engine does not pivot; a lane it does not trust (a clamped pivot,
    a multiplier past `LU_MULTIPLIER_LIMIT`) is factorized again by the pivoting engine, which pivots inside each
    supernode's diagonal block per lane; pivots that cancel on every lane are delayed in the shared order
    (`pivot_delays.cuh`).

What none of these reach is a zero diagonal whose only usable pivot is a row of ANOTHER supernode. That has to be fixed
in the structure all lanes share, before the factorization: relocating equations (coupler-tree relocation, cross
identities, dead-bus rows), the zero-diagonal repair (`repairZeroDiagonalRowsBatch`), pivot delays, and iterative
refinement for diagonals that are nonzero but weak. OLF's placement already removes the structural zeros
(`FixedStructure.addCandidatesAgainstZeroDiagonals`) but relies on pivoting for the numerical ones.

Measured today: rte6515's 1000 branch outages, no lane flagged by the fast engine; network.xiidm in breaker mode, 34
learned delays take the untrusted lanes from all of them to 0.9 %.

## The idea: plan on a pattern that holds every row pivoting

For a matrix A with a zero-free diagonal, the patterns of L and U of A = P L U, whatever the row permutation P that
partial pivoting chooses, are contained in the pattern of the Cholesky factor of AᵀA (George and Ng, 1985-1987; the
basis of SuperLU's static column structure). So a plan built once on that pattern is valid for any pivots:

- the symbolic analysis: column ordering for AᵀA (COLAMD-like), elimination tree and levels of AᵀA's Cholesky factor,
  the stored entries of L and U as subsets of that factor's pattern (rows of U within the row structure, L within the
  column structure);
- the numerical factorization: per lane, partial pivoting across the WHOLE column, with a per-lane row permutation
  (`n * capacity` ints) carried through the factorization and the triangular solves; the entries a lane's pivots leave
  structurally zero are stored zeros, the layout stays common;
- the batch keeps one schedule and one interleaved layout; only the row permutation and the values differ by lane.

What it would replace: the zero-diagonal repair, the pivot delays, most relocations whose purpose is the diagonal,
the pivoting engine's second factorization of flagged lanes, and perhaps the ROBUST single-matrix fallback for
structures with 1e-18 pivots under every unpivoted ordering (rte6515's full busbar scope). The GPU could then take
OLF's slots as they are (see the fixed-structure migration), with no device-only placement.

## The costs to measure before choosing

- **Fill.** The pattern of AᵀA couples buses at distance two in the grid: the stored entries and the multiply-adds
  grow on EVERY lane, where today only the rare flagged lanes pay. Compare with the fast plan (case9241pegase LU_NNZ
  260,076 under AMD) and the pivoting plan.
- **Levels.** AᵀA's elimination tree is usually deeper: fewer lanes of parallelism per level for the same batch.
- **Pivot search.** A per-lane argmax over the column at each step, a divergent reduction inside the warp's lanes,
  and the row swaps through the permutation in both solves.
- **Ordering.** COLAMD on AᵀA instead of AMD on A + Aᵀ; check that the fill reduction holds on rte6515 and
  network.xiidm.

## A first measurement, on the host

Without the device: on case9241pegase, rte6515 and network.xiidm (the base Jacobian and a few hundred contingencies),
compute the symbolic Cholesky pattern of AᵀA under COLAMD and compare its size, its elimination tree height and its
multiply-adds with today's fast and pivoting plans (`lu_plan.cu`, `supernodal_lu_plan.cu`). Then factorize the
flagged lanes with partial pivoting on that pattern (host, double) and check `dx` against KLU. If the fill stays
within a small factor of today's fast plan, the device engine is worth writing.
