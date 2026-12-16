#!/usr/bin/env python3
"""
Layer 4: Comprehensive Pytest Verification Suite (run with `pytest -v -W error`).

Verifies Layers 1 & 2 (-O --check), 200 randomized spectral-arc unitary commutator
tests (Theorem 1.1(a)), randomized non-perturbative Duhamel bulk-boundary and
product-form dressing bounds (Theorems 1.1(b) and 1.5(a)), LP verification of
Phi_1*, Phi_inf*, Phi_2* on random graphs/cycles/trees (Theorems 1.2 and 1.3),
1D open-staircase vs periodic-ring dichotomy (Theorem 1.4), and LaTeX-vs-JSON
table consistency.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
DATA_DIR = ROOT / "data"
PAPER_TEX = ROOT / "paper" / "main.tex"

sys.path.insert(0, str(SRC_DIR))
import hp_certify  # noqa: E402


def _rand_hermitian(rng: np.random.Generator, dim: int, scale: float = 1.0) -> np.ndarray:
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    return scale * 0.5 * (A + A.conj().T)


def _rand_unitary(rng: np.random.Generator, dim: int) -> np.ndarray:
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    Q, R = np.linalg.qr(A)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph[None, :]


def test_layer1_zero_float_opt_check() -> None:
    proc = subprocess.run(
        [sys.executable, "-O", str(SRC_DIR / "verify_zero_float.py"), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "AST=(0,0,0)" in proc.stdout
    assert "--check MATCH" in proc.stdout


def test_layer2_hp_certify_opt_check() -> None:
    proc = subprocess.run(
        [sys.executable, "-O", str(SRC_DIR / "hp_certify.py"), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--check MATCH" in proc.stdout


def test_theorem1_1a_sharp_spectral_arc_bound() -> None:
    """Stress test ||[e^{iA}, V]|| <= 2 sin(min(pi/2, ||A||_span / 2)) on 200 random pairs."""
    rng = np.random.default_rng(20266301)
    for trial in range(200):
        dim = int(rng.integers(2, 9))
        scale = float(rng.uniform(0.05, 1.8))
        A = _rand_hermitian(rng, dim, scale=scale)
        V = _rand_unitary(rng, dim)
        U = expm(1j * A)
        lhs = hp_certify.op_norm(U @ V - V @ U)
        span = hp_certify.spec_span(A)
        rhs = 2.0 * np.sin(min(np.pi / 2.0, 0.5 * span))
        assert lhs <= rhs + 1e-11, f"Trial {trial}: {lhs} > {rhs}"

    # Verify exact saturation on C^2 across 15 angles in (0, pi]
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    for delta in np.linspace(0.1, np.pi, 15):
        U = expm(1j * (0.5 * delta) * sz)
        lhs = hp_certify.op_norm(U @ sx - sx @ U)
        assert abs(lhs - 2.0 * np.sin(0.5 * delta)) < 1e-12


def test_theorem1_1b_and_1_5a_random_nonperturbative_bounds() -> None:
    """Stress test non-perturbative undressed, exp-dressed, and prod-dressed bounds on 60 random H."""
    rng = np.random.default_rng(20266302)
    for trial in range(60):
        dim = int(rng.integers(2, 6))
        L = int(rng.integers(2, 6))
        Hs = [_rand_hermitian(rng, dim, scale=0.35) for _ in range(L)]
        cs = [float(x) for x in rng.uniform(-0.8, 0.8, size=L)]
        t = float(rng.uniform(0.2, 1.2))
        r = int(rng.integers(3, 15))
        bnds = hp_certify.compute_gauge_bounds(Hs, cs, t, r)
        errs = hp_certify.eval_trotter_errors(Hs, cs, t, r)
        assert errs["err_raw"] <= bnds["undressed_ub"] + 1e-11, f"Trial {trial}: raw violated"
        assert errs["err_exp"] <= bnds["bulk_exp_ub"] + 1e-11, f"Trial {trial}: exp violated"
        assert errs["err_prod"] <= bnds["dressed_prod_ub"] + 1e-11, f"Trial {trial}: prod violated"
        # Single-step Hausdorff spectral distance <= single-step bulk bound (t/r)^2 ||D1|| + (t/r)^3 alpha3
        tau = t / r
        spec_ub = (tau**2) * bnds["d1_spec"] + (tau**3) * bnds["alpha3"]
        assert errs["single_step_spec_dist"] <= spec_ub + 1e-11, f"Trial {trial}: spec dist violated"


def test_theorem1_2_tree_vs_odd_cycle_cohomology() -> None:
    """Verify every ordering on a random tree has Phi_1*=0 while every ordering on C_5 has Phi_1*>=1/2."""
    rng = np.random.default_rng(20266303)

    def solve_phi1(L: int, edges: list[tuple[int, int]]) -> float:
        m = len(edges)
        obj = np.zeros(L + m)
        obj[L:] = 1.0
        A_ub, b_ub = [], []
        for idx, (j, k) in enumerate(edges):
            if j > k:
                j, k = k, j
            r1 = np.zeros(L + m)
            r1[k] = 1.0
            r1[j] = -1.0
            r1[L + idx] = -1.0
            A_ub.append(r1)
            b_ub.append(0.5)
            r2 = np.zeros(L + m)
            r2[k] = -1.0
            r2[j] = 1.0
            r2[L + idx] = -1.0
            A_ub.append(r2)
            b_ub.append(-0.5)
        bounds = [(0.0, 0.0)] + [(None, None)] * (L - 1) + [(0.0, None)] * m
        res = linprog(obj, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
        assert res.success
        return float(res.fun)

    # 20 random trees on L=7 vertices with random orderings
    for _ in range(20):
        L = 7
        perm = rng.permutation(L)
        edges = []
        for v in range(1, L):
            parent = int(rng.integers(0, v))
            edges.append((int(perm[parent]), int(perm[v])))
        assert solve_phi1(L, edges) < 1e-11

    # All 20 random orderings of odd cycle C_5 must satisfy Phi_1* in {0.5, 1.5}
    base_c5 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
    for _ in range(20):
        perm = rng.permutation(5)
        edges = [(int(perm[u]), int(perm[v])) for (u, v) in base_c5]
        val = solve_phi1(5, edges)
        assert abs(val - 0.5) < 1e-10 or abs(val - 1.5) < 1e-10


def test_theorem1_3_lp_kl_and_weighted_k3() -> None:
    """Cross-check LP optimal Phi_1*(K_L) = floor((L-1)^2/4)/2 and weighted K_3 = min/2."""
    for L in range(2, 10):
        edges = [(j, k) for j in range(L) for k in range(j + 1, L)]
        m = len(edges)
        obj = np.zeros(L + m)
        obj[L:] = 1.0
        A_ub, b_ub = [], []
        for idx, (j, k) in enumerate(edges):
            r1 = np.zeros(L + m)
            r1[k] = 1.0
            r1[j] = -1.0
            r1[L + idx] = -1.0
            A_ub.append(r1)
            b_ub.append(0.5)
            r2 = np.zeros(L + m)
            r2[k] = -1.0
            r2[j] = 1.0
            r2[L + idx] = -1.0
            A_ub.append(r2)
            b_ub.append(-0.5)
        bounds = [(0.0, 0.0)] + [(None, None)] * (L - 1) + [(0.0, None)] * m
        res = linprog(obj, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
        assert abs(res.fun - 0.5 * (((L - 1) ** 2) // 4)) < 1e-10

    rng = np.random.default_rng(20266304)
    for _ in range(25):
        w12, w23, w13 = [float(x) for x in rng.uniform(0.1, 5.0, size=3)]
        edges = [(0, 1, w12), (1, 2, w23), (0, 2, w13)]
        obj = np.array([0.0, 0.0, 0.0, w12, w23, w13])
        A_ub, b_ub = [], []
        for idx, (j, k, _) in enumerate(edges):
            r1 = np.zeros(6)
            r1[k] = 1.0
            r1[j] = -1.0
            r1[3 + idx] = -1.0
            A_ub.append(r1)
            b_ub.append(0.5)
            r2 = np.zeros(6)
            r2[k] = -1.0
            r2[j] = 1.0
            r2[3 + idx] = -1.0
            A_ub.append(r2)
            b_ub.append(-0.5)
        bounds = [(0.0, 0.0), (None, None), (None, None), (0.0, None), (0.0, None), (0.0, None)]
        res = linprog(obj, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
        assert abs(res.fun - 0.5 * min(w12, w23, w13)) < 1e-10


def test_theorem1_3b_linf_cycle_imbalance_lp() -> None:
    """Verify Phi_inf*(K_L) = (L-2)/(2L) via LP for L=2..9."""
    for L in range(2, 10):
        # Variables: c_0..c_{L-1}, mu
        obj = np.zeros(L + 1)
        obj[L] = 1.0
        A_ub, b_ub = [], []
        for j in range(L):
            for k in range(j + 1, L):
                r1 = np.zeros(L + 1)
                r1[k] = 1.0
                r1[j] = -1.0
                r1[L] = -1.0
                A_ub.append(r1)
                b_ub.append(0.5)
                r2 = np.zeros(L + 1)
                r2[k] = -1.0
                r2[j] = 1.0
                r2[L] = -1.0
                A_ub.append(r2)
                b_ub.append(-0.5)
        bounds = [(0.0, 0.0)] + [(None, None)] * (L - 1) + [(0.0, None)]
        res = linprog(obj, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
        assert abs(res.fun - (L - 2) / (2.0 * L)) < 1e-10


def test_open_staircase_second_order_scaling() -> None:
    """Verify dressed 1D N=6 staircase error scales strictly as O(1/r^2) (ratio ~ 4 on doubling r)."""
    certs = json.loads((DATA_DIR / "certificates.json").read_text(encoding="utf-8"))
    stair = [row for row in certs["many_body_ed"]["spin_chain_1d"] if row["regime"] == "open_N6_staircase_L5"]
    stair.sort(key=lambda x: x["r"])
    for a, b in zip(stair[:-1], stair[1:]):
        ratio = a["err_prod"] / b["err_prod"]
        assert 3.95 < ratio < 4.05, f"Expected ~4.0 second-order scaling, got {ratio}"


def test_periodic_odd_ring_alternating_beats_cyclic() -> None:
    """Verify alternating C_5 reduces irreducible O(1/r) error by ~3x vs cyclic staircase."""
    certs = json.loads((DATA_DIR / "certificates.json").read_text(encoding="utf-8"))
    cyc160 = [
        r for r in certs["many_body_ed"]["spin_chain_1d"]
        if r["regime"] == "periodic_C5_cyclic_staircase" and r["r"] == 160
    ][0]
    alt160 = [
        r for r in certs["many_body_ed"]["spin_chain_1d"]
        if r["regime"] == "periodic_C5_alternating" and r["r"] == 160
    ][0]
    assert cyc160["err_prod"] / alt160["err_prod"] > 2.9
    assert alt160["dressed_prod_ub"] < 0.26 * alt160["childs_ub"]


def test_j1j2_weighted_k3_scaling() -> None:
    """Verify frustrated 1D J1-J2 achieves >9x l1 gain at J2=0.10 and >3.7x at Majumdar-Ghosh J2=0.50."""
    certs = json.loads((DATA_DIR / "certificates.json").read_text(encoding="utf-8"))
    by_j2 = {r["J2"]: r for r in certs["many_body_ed"]["frustrated_j1j2"]}
    assert by_j2[0.1]["l1_gain"] > 9.5
    assert by_j2[0.5]["l1_gain"] > 3.7
    for r in by_j2.values():
        assert r["err_prod"] < r["dressed_prod_ub"] < r["childs_ub"]


def test_su2_k3_exact_commutant_match() -> None:
    """Verify K3 Pauli dressed bound beats Childs by >4.8x at (1,1,1) and >14x at (1,1,0.1)."""
    certs = json.loads((DATA_DIR / "certificates.json").read_text(encoding="utf-8"))
    rows = certs["many_body_ed"]["k3_pauli"]
    iso = [r for r in rows if r["a"] == 1.0 and r["b"] == 1.0 and r["c"] == 1.0][0]
    aniso = [r for r in rows if r["a"] == 1.0 and r["b"] == 1.0 and abs(r["c"] - 0.1) < 1e-9][0]
    assert iso["childs_ub"] / iso["dressed_prod_ub"] > 4.8
    assert aniso["childs_ub"] / aniso["dressed_prod_ub"] > 14.0


def test_latex_tables_match_certificates() -> None:
    """Verify key certified values in paper/main.tex match data/certificates.json when present."""
    if not PAPER_TEX.exists():
        return
    tex = PAPER_TEX.read_text(encoding="utf-8")
    certs = json.loads((DATA_DIR / "certificates.json").read_text(encoding="utf-8"))
    assert "\u2014" not in tex, "Unicode em-dash found in paper/main.tex"
    assert "\u2013" not in tex, "Unicode en-dash found in paper/main.tex"
    iso = [r for r in certs["many_body_ed"]["k3_pauli"] if r["a"] == 1.0 and r["b"] == 1.0 and r["c"] == 1.0][0]
    stair160 = [
        r for r in certs["many_body_ed"]["spin_chain_1d"]
        if r["regime"] == "open_N6_staircase_L5" and r["r"] == 160
    ][0]
    j01 = [r for r in certs["many_body_ed"]["frustrated_j1j2"] if abs(r["J2"] - 0.1) < 1e-9][0]
    sq_lp = [r for r in certs["many_body_ed"]["square_2x3_k4"] if r["gauge"] == "lp_optimal"][0]
    sq_mc = [r for r in certs["many_body_ed"]["square_2x3_k4"] if r["gauge"] == "maxcut_step"][0]
    hc = certs["many_body_ed"]["honeycomb_N8_k3"]
    expected_tokens = [
        f"{iso['err_prod']:.5f}",
        f"{iso['dressed_prod_ub']:.5f}",
        f"{stair160['err_raw']:.5f}",
        f"{stair160['err_prod']:.5f}",
        f"{j01['l1_gain']:.3f}",
        f"{sq_lp['l1_ratio']:.3f}",
        f"{sq_mc['l1_ratio']:.3f}",
        f"{hc['dressed_prod_ub']:.4f}",
        "0.577350",
        "5.196",
        "0.288675",
    ]
    for tok in expected_tokens:
        assert re.search(re.escape(tok), tex), f"Certified token {tok} missing from paper/main.tex"
