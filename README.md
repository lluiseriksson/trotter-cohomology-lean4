# Graph Cohomology of First-Order Trotter Error Interference (`trotter-cohomology-lean4`)

Machine-checked four-layer verification suite accompanying the manuscript:

> **Graph Cohomology of First-Order Trotter Error Interference: Exact Linear-Gauge Obstructions, Minimax Cycle-Packing Constants, and Non-Perturbative Boundary-Dressed Upgrades**
> Lluis Eriksson (Independent Researcher, Ostersund, Sweden)

## Overview of Main Results

1. **Non-Perturbative Duhamel Bulk-Boundary Splitting & Sharp Spectral-Arc Bound (Theorem 1.1):**
   Proves the sharp unitary-arc commutator bound $\|[e^{iA}, V]\| \le 2\sin(\min(\pi/2, \|A\|_{\mathrm{span}}/2))$ (saturated on $\mathbb{C}^2$) and an exact non-perturbative bulk-boundary error bound for $S_1(t/r)^r$ under any linear gauge $K(c) = \sum_{m=1}^L c_m H_m$, together with a boundary-free Hausdorff Floquet spectral distance bound.
2. **Graph-Cohomology Characterization & Topological Trichotomy (Theorem 1.2):**
   Establishes $D_1^{\mathrm{free}}(c) = 0 \iff [\omega_\pi] = 0 \in H^1(G;\mathbb{R}) \iff I_\pi(C) = n_+(C) - n_-(C) = 0$ for every simple cycle $C$, partitioning all finite graphs into forests ($b_1=0$, zero drift for every ordering), bipartite graphs with cycles (zero drift with oscillation $1/2$), and non-bipartite graphs ($\mathbb{Z}_2$ odd-cycle parity obstruction). Explicitly realized on $\mathbb{C}^2$ via $H = \lambda_1 X + \lambda_2 Y + \lambda_3 Z$ with closed-form globally $\mathbb{R}^3$-optimal gauge $c^*$ ($3\sqrt{3}\approx 5.196\times$ asymptotic gain over Childs et al. at $(1,1,1)$).
3. **Exact $\ell_1$, $\ell_\infty$, and $\ell_2$ Linear-Gauge Constants (Theorem 1.3):**
   - $\ell_1$ circulation duality: $\Phi_1^*(K_L, \mathbf{1}) = \frac{1}{2}\lfloor(L-1)^2/4\rfloor$ certified by an explicit integer Toeplitz circulation $f^* \in \{-1,0,+1\}^E$; exact weighted $K_3$ formula $\Phi_1^*(K_3, w) = \frac{1}{2}\min(w_{12}, w_{23}, w_{13})$; exact cycle formula $\Phi_1^*(C_n, \mathbf{1}; \pi) = |I_\pi|/2$.
   - $\ell_\infty$ exact cycle-imbalance minimax: $\Phi_\infty^*(G; \pi) = \max_C |n_+(C) - n_-(C)| / (2|C|)$, giving $\Phi_\infty^*(K_L) = (L-2)/(2L)$.
   - $\ell_2$ Hodge projection: $L_{G,w} c^{(2)} = \frac{1}{2}\delta_\pi$, yielding $\Phi_2^*(K_L, \mathbf{1})^2 = (L-1)(L-2)/24$ and $\Phi_2^*(C_n, \mathbf{1}; \pi)^2 = I_\pi^2/(4n)$.
4. **Open-Chain vs. Periodic-Ring Dichotomy & Single-Step Product Boundary Dressing (Theorems 1.4 & 1.5):**
   Upgrades arbitrary-ordering open-chain / forest circuits (including sequential staircases) to $O(1/r^2)$ scaling via a single-step fractional boundary layer $G_{\mathrm{prod}}(\tau; c)$ with exact non-perturbative error bound.

## Four Independent Verification Layers

| Layer | Artifact | Scope & Gate |
|---|---|---|
| **Layer 1** | `src/verify_zero_float.py` | Zero-float SymPy / exact rational verification (`AST=(0,0,0)`), `10/10` exact identities + `--check` |
| **Layer 2** | `src/hp_certify.py` | `75`-dps `mpmath.iv` rigorous interval certification + exact diagonalization (`N=8` honeycomb torus, `1D` XXZ / $J_1$--$J_2$, `2D` $2\times 3$ LP-certified $K_4$, $\mathfrak{su}(2)$ $K_3$) -> `data/certificates.json` |
| **Layer 3** | `lean/TrotterCohomology/CoreAlgebra.lean` | Pure-`Init` **Lean 4.36.0** (`lake build --wfail`), `36/36` universal theorems strictly in `['Quot.sound', 'propext']` (`0 sorry`, `0 native_decide`), audited by `src/audit_lean_axioms.py` |
| **Layer 4** | `tests/test_trotter_cohomology.py` | `12/12` `pytest -v -W error` regression, randomized stress tests (`200` spectral-arc, `60` non-perturbative Duhamel/dressing, `40` LP graph tests), and LaTeX-vs-JSON table audit |

## Quick Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -O src/verify_zero_float.py --check
python -O src/hp_certify.py --check
(cd lean && lake build --wfail)
python src/audit_lean_axioms.py
pytest -v -W error tests/test_trotter_cohomology.py
```

## License

MIT License (c) 2026 Lluis Eriksson. See [LICENSE](LICENSE).
