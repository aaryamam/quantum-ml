#!/usr/bin/env python3
"""
XpookyNet — Quantum Data Generation Pipeline
=============================================
Generates a balanced dataset of 1,000,000 two-qubit density matrices
(500k Entangled + 500k Separable) labeled by Entanglement of Formation (EoF).

Implements Section 2.3 and Appendix A of the XpookyNet paper.

Usage:
    python xpooky.py              # Full 1M dataset generation
    python xpooky.py --test       # Quick test with 100+100 states
"""

import argparse
import os
import pickle
import sys
import time
from datetime import datetime

import numpy as np
import qutip

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

N_ENTANGLED = 500_000
N_SEPARABLE = 500_000
SPARSITY_FRAC = 0.25          # 25% zeros → 75% non-zero elements
BATCH_SIZE = 10_000
SEED = 42
EPS = 1e-10                   # Numerical tolerance


# ──────────────────────────────────────────────────────────────────────────────
# Helper: symmetric sparsity mask
# ──────────────────────────────────────────────────────────────────────────────

def _apply_symmetric_sparsity(H, sparsity_frac=SPARSITY_FRAC):
    """Zero out elements symmetrically to preserve Hermiticity.

    For a 4×4 matrix there are 10 unique positions (4 diagonal + 6 upper-tri).
    We zero out floor(10 * sparsity_frac) = 2 of those positions (and their
    conjugate counterparts), giving ~4 zeroed entries out of 16 ≈ 25% sparsity.
    """
    n = H.shape[0]
    # Collect unique (i, j) pairs with i <= j
    positions = [(i, j) for i in range(n) for j in range(i, n)]
    n_zero = int(len(positions) * sparsity_frac)
    if n_zero == 0:
        return H

    chosen = np.random.choice(len(positions), size=n_zero, replace=False)
    mask = np.ones((n, n), dtype=complex)
    for idx in chosen:
        i, j = positions[idx]
        mask[i, j] = 0.0
        mask[j, i] = 0.0
    return H * mask


# ──────────────────────────────────────────────────────────────────────────────
# Helper: enforce PSD + normalize
# ──────────────────────────────────────────────────────────────────────────────

def _enforce_psd_and_normalize(H):
    """Shift eigenvalues to ensure PSD, then normalize to unit trace."""
    eigvals = np.linalg.eigvalsh(H)
    min_eig = eigvals.min()
    if min_eig < -EPS:
        H = H + (abs(min_eig) + EPS) * np.eye(H.shape[0])
    tr = np.trace(H).real
    if tr < EPS:
        return None  # degenerate — discard
    return H / tr


# ──────────────────────────────────────────────────────────────────────────────
# Core: random density matrix generation (Ginibre ensemble)
# ──────────────────────────────────────────────────────────────────────────────

def generate_random_density_matrix(sparsity_frac=SPARSITY_FRAC):
    """Generate a random 4×4 density matrix via the Ginibre ensemble.

    Steps:
        1. Draw M with Gaussian entries M_ij = a_ij + i*b_ij
        2. H = M @ M†  (guarantees PSD)
        3. Apply symmetric sparsity mask (75% non-zero)
        4. Re-enforce PSD after masking
        5. Normalize: ρ = H / Tr(H)
    """
    # Step 1: random complex Gaussian matrix
    M = np.random.randn(4, 4) + 1j * np.random.randn(4, 4)
    # Step 2: Ginibre ensemble → guaranteed PSD
    H = M @ M.conj().T
    # Step 3: sparsity mask
    H = _apply_symmetric_sparsity(H, sparsity_frac)
    # Step 4-5: re-enforce PSD and normalize
    rho = _enforce_psd_and_normalize(H)
    return rho


# ──────────────────────────────────────────────────────────────────────────────
# Core: EoF calculation and labeling
# ──────────────────────────────────────────────────────────────────────────────

def _binary_entropy(x):
    """Binary entropy h(x) = -x log2(x) - (1-x) log2(1-x)."""
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return -x * np.log2(x) - (1.0 - x) * np.log2(1.0 - x)


def compute_eof_label(rho_array):
    """Compute Entanglement of Formation via Wootters' concurrence.

    Parameters
    ----------
    rho_array : ndarray, shape (4, 4)
        Density matrix as a numpy array.

    Returns
    -------
    eof : float
        Entanglement of Formation value.
    label : int
        1 if entangled (EoF > 0), 0 if separable.
    """
    qobj = qutip.Qobj(rho_array, dims=[[2, 2], [2, 2]])
    C = qutip.concurrence(qobj)
    C = max(0.0, C)
    x = (1.0 + np.sqrt(max(0.0, 1.0 - C * C))) / 2.0
    eof = _binary_entropy(x)
    label = 1 if eof > EPS else 0
    return eof, label


# ──────────────────────────────────────────────────────────────────────────────
# Core: separable state generation (Appendix A, Eq. A1)
# ──────────────────────────────────────────────────────────────────────────────

def _random_single_qubit_dm():
    """Generate a random 2×2 density matrix via Ginibre ensemble."""
    m = np.random.randn(2, 2) + 1j * np.random.randn(2, 2)
    h = m @ m.conj().T
    return h / np.trace(h).real


def generate_separable_state(n_terms=4, sparsity_frac=SPARSITY_FRAC):
    """Generate a guaranteed-separable 4×4 density matrix.

    Uses the convex mixture formula from Appendix A (Eq. A1):
        ρ_sep = Σ_i λ_i (ρ_A^i ⊗ ρ_B^i)

    Parameters
    ----------
    n_terms : int
        Number of product states in the mixture.
    sparsity_frac : float
        Fraction of unique positions to zero out.

    Returns
    -------
    rho : ndarray or None
        4×4 density matrix, or None if degenerate.
    """
    # Dirichlet weights summing to 1
    lambdas = np.random.dirichlet(np.ones(n_terms))
    rho = np.zeros((4, 4), dtype=complex)
    for lam in lambdas:
        rho_A = _random_single_qubit_dm()
        rho_B = _random_single_qubit_dm()
        rho += lam * np.kron(rho_A, rho_B)
    # Apply sparsity mask
    rho = _apply_symmetric_sparsity(rho, sparsity_frac)
    # Re-enforce PSD and normalize
    rho = _enforce_psd_and_normalize(rho)
    return rho


# ──────────────────────────────────────────────────────────────────────────────
# Dataset generation with balancing
# ──────────────────────────────────────────────────────────────────────────────

def generate_dataset(n_entangled, n_separable, batch_size=BATCH_SIZE):
    """Generate a balanced dataset of entangled and separable states.

    Returns
    -------
    matrices : ndarray, shape (N, 4, 4), complex128
    labels   : ndarray, shape (N,), int
    eof_vals : ndarray, shape (N,), float64
    """
    total = n_entangled + n_separable
    matrices = np.zeros((total, 4, 4), dtype=complex)
    labels = np.zeros(total, dtype=int)
    eof_vals = np.zeros(total, dtype=float)

    # ── Phase 1: Entangled states via random Ginibre + EoF filter ──
    print(f"\n{'='*60}")
    print(f"Phase 1: Generating {n_entangled:,} ENTANGLED states")
    print(f"{'='*60}")
    ent_count = 0
    ent_attempted = 0
    t0 = time.time()
    while ent_count < n_entangled:
        rho = generate_random_density_matrix()
        ent_attempted += 1
        if rho is None:
            continue
        eof, label = compute_eof_label(rho)
        if label == 1:
            matrices[ent_count] = rho
            labels[ent_count] = 1
            eof_vals[ent_count] = eof
            ent_count += 1
            if ent_count % batch_size == 0:
                elapsed = time.time() - t0
                rate = ent_count / elapsed
                accept = ent_count / ent_attempted * 100
                print(f"  [{ent_count:>10,}/{n_entangled:,}]  "
                      f"{rate:,.0f} states/s  "
                      f"accept={accept:.1f}%  "
                      f"elapsed={elapsed:.1f}s")
    elapsed = time.time() - t0
    accept = ent_count / max(ent_attempted, 1) * 100
    print(f"  ✓ Done: {ent_count:,} entangled in {elapsed:.1f}s "
          f"(accept={accept:.1f}%, attempted={ent_attempted:,})")

    # ── Phase 2: Separable states via convex mixtures (Appendix A) ──
    print(f"\n{'='*60}")
    print(f"Phase 2: Generating {n_separable:,} SEPARABLE states")
    print(f"{'='*60}")
    sep_count = 0
    sep_attempted = 0
    offset = n_entangled
    t0 = time.time()
    while sep_count < n_separable:
        rho = generate_separable_state()
        sep_attempted += 1
        if rho is None:
            continue
        eof, label = compute_eof_label(rho)
        # Sparsity masking can introduce entanglement — only keep if label==0
        if label == 0:
            idx = offset + sep_count
            matrices[idx] = rho
            labels[idx] = 0
            eof_vals[idx] = eof
            sep_count += 1
            if sep_count % batch_size == 0:
                elapsed = time.time() - t0
                rate = sep_count / elapsed
                accept = sep_count / sep_attempted * 100
                print(f"  [{sep_count:>10,}/{n_separable:,}]  "
                      f"{rate:,.0f} states/s  "
                      f"accept={accept:.1f}%  "
                      f"elapsed={elapsed:.1f}s")
    elapsed = time.time() - t0
    accept = sep_count / max(sep_attempted, 1) * 100
    print(f"  ✓ Done: {sep_count:,} separable in {elapsed:.1f}s "
          f"(accept={accept:.1f}%, attempted={sep_attempted:,})")

    # ── Shuffle ──
    perm = np.random.permutation(total)
    matrices = matrices[perm]
    labels = labels[perm]
    eof_vals = eof_vals[perm]

    return matrices, labels, eof_vals


# ──────────────────────────────────────────────────────────────────────────────
# Verification
# ──────────────────────────────────────────────────────────────────────────────

def verify_batch(matrices, labels, eof_vals, n_samples=1000):
    """Verify PSD, trace, Hermiticity, 75% non-zero, and label consistency.

    Parameters
    ----------
    matrices : ndarray, shape (N, 4, 4)
    labels   : ndarray, shape (N,)
    eof_vals : ndarray, shape (N,)
    n_samples : int
        Number of matrices to sample for verification.

    Returns
    -------
    all_pass : bool
    """
    N = len(matrices)
    n_samples = min(n_samples, N)
    indices = np.random.choice(N, size=n_samples, replace=False)

    psd_pass = 0
    trace_pass = 0
    herm_pass = 0
    nz_pass = 0
    label_pass = 0

    for idx in indices:
        rho = matrices[idx]

        # PSD: all eigenvalues >= -eps
        eigvals = np.linalg.eigvalsh(rho)
        if eigvals.min() >= -1e-8:
            psd_pass += 1

        # Unit trace
        tr = np.trace(rho).real
        if abs(tr - 1.0) < 1e-8:
            trace_pass += 1

        # Hermiticity
        if np.linalg.norm(rho - rho.conj().T) < 1e-8:
            herm_pass += 1

        # 75% non-zero (at least 12 out of 16 elements)
        nz = np.count_nonzero(np.abs(rho) > 1e-12)
        if nz >= 12:
            nz_pass += 1

        # Label consistency: recompute EoF and compare label
        eof, lbl = compute_eof_label(rho)
        if lbl == labels[idx]:
            label_pass += 1

    print(f"\n{'='*60}")
    print(f"VERIFICATION REPORT  (sampled {n_samples} / {N})")
    print(f"{'='*60}")
    checks = [
        ("PSD (all λ ≥ 0)", psd_pass),
        ("Unit Trace (|Tr-1|<ε)", trace_pass),
        ("Hermiticity (‖ρ-ρ†‖<ε)", herm_pass),
        ("75% Non-Zero (≥12/16)", nz_pass),
        ("Label Consistency", label_pass),
    ]
    all_pass = True
    for name, count in checks:
        status = "✓ PASS" if count == n_samples else "✗ FAIL"
        if count != n_samples:
            all_pass = False
        print(f"  {name:<35s} {count}/{n_samples}  [{status}]")

    if all_pass:
        print("  ✅ ALL CHECKS PASSED")
    else:
        print("  ❌ SOME CHECKS FAILED")
    print()
    return all_pass


# ──────────────────────────────────────────────────────────────────────────────
# Save / Load
# ──────────────────────────────────────────────────────────────────────────────

def save_dataset(matrices, labels, eof_vals, output_dir, metadata=None):
    """Save dataset as .npy files + metadata pickle."""
    os.makedirs(output_dir, exist_ok=True)

    mat_path = os.path.join(output_dir, "xpooky_matrices.npy")
    lbl_path = os.path.join(output_dir, "xpooky_labels.npy")
    eof_path = os.path.join(output_dir, "xpooky_eof_values.npy")
    meta_path = os.path.join(output_dir, "xpooky_metadata.pkl")

    np.save(mat_path, matrices)
    np.save(lbl_path, labels)
    np.save(eof_path, eof_vals)

    if metadata is None:
        metadata = {}
    metadata.update({
        "timestamp": datetime.now().isoformat(),
        "n_total": len(labels),
        "n_entangled": int((labels == 1).sum()),
        "n_separable": int((labels == 0).sum()),
        "sparsity_frac": SPARSITY_FRAC,
        "matrix_shape": matrices.shape,
    })
    with open(meta_path, "wb") as f:
        pickle.dump(metadata, f)

    print(f"Saved to {output_dir}/:")
    print(f"  xpooky_matrices.npy   — {matrices.shape}, {matrices.dtype}")
    print(f"  xpooky_labels.npy     — {labels.shape}, {labels.dtype}")
    print(f"  xpooky_eof_values.npy — {eof_vals.shape}, {eof_vals.dtype}")
    print(f"  xpooky_metadata.pkl   — {metadata}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="XpookyNet Quantum Data Generation Pipeline"
    )
    parser.add_argument(
        "--test", action="store_true",
        help="Run a small test with 100 entangled + 100 separable states"
    )
    parser.add_argument(
        "--n-entangled", type=int, default=N_ENTANGLED,
        help=f"Number of entangled states (default: {N_ENTANGLED:,})"
    )
    parser.add_argument(
        "--n-separable", type=int, default=N_SEPARABLE,
        help=f"Number of separable states (default: {N_SEPARABLE:,})"
    )
    parser.add_argument(
        "--output-dir", type=str, default=".",
        help="Output directory for saved files (default: current directory)"
    )
    parser.add_argument(
        "--seed", type=int, default=SEED,
        help=f"Random seed (default: {SEED})"
    )
    args = parser.parse_args()

    if args.test:
        n_ent = 100
        n_sep = 100
        batch = 50
    else:
        n_ent = args.n_entangled
        n_sep = args.n_separable
        batch = BATCH_SIZE

    np.random.seed(args.seed)

    print("╔══════════════════════════════════════════════════════════╗")
    print("║     XpookyNet — Quantum Data Generation Pipeline       ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"  Entangled target : {n_ent:,}")
    print(f"  Separable target : {n_sep:,}")
    print(f"  Sparsity         : {SPARSITY_FRAC*100:.0f}% zeros (75% non-zero)")
    print(f"  Random seed      : {args.seed}")
    print(f"  Output dir       : {os.path.abspath(args.output_dir)}")

    t_start = time.time()

    # Generate
    matrices, labels, eof_vals = generate_dataset(n_ent, n_sep, batch_size=batch)

    t_gen = time.time() - t_start
    print(f"\nTotal generation time: {t_gen:.1f}s")

    # Summary
    print(f"\n{'='*60}")
    print("DATASET SUMMARY")
    print(f"{'='*60}")
    print(f"  Shape     : {matrices.shape}")
    print(f"  Entangled : {(labels==1).sum():,}")
    print(f"  Separable : {(labels==0).sum():,}")
    print(f"  EoF range : [{eof_vals.min():.6f}, {eof_vals.max():.6f}]")
    ent_mask = labels == 1
    if ent_mask.any():
        print(f"  EoF (ent) : mean={eof_vals[ent_mask].mean():.6f}, "
              f"median={np.median(eof_vals[ent_mask]):.6f}")

    # Verify
    n_verify = min(1000, len(matrices))
    verify_batch(matrices, labels, eof_vals, n_samples=n_verify)

    # Save
    save_dataset(matrices, labels, eof_vals, args.output_dir)

    print(f"✅ Pipeline complete in {time.time() - t_start:.1f}s total.")


if __name__ == "__main__":
    main()
