# -*- coding: utf-8 -*-
"""
Hardware-accurate NumPy reference implementation of Commutator-Gated Orthogonal Edge-SSM.

Used for:
  1. Deterministic mathematical verification (pytest) on any CPU without GPU dependencies:
     - Exact associativity between sequential O(L) scan and chunked C=64 parallel Blelloch/tree scan.
     - Exact [X, X] = 0 1D background-chatter rejection vs. 2-token ordered phrase triggering.
     - Bit-exact IEEE BFloat16 (7-bit mantissa) precision simulation over 16,384+ steps.
     - Analytical Lie-algebra backward adjoint verification against central finite differences.
"""
from __future__ import annotations
import numpy as np

# 28 upper-triangular index pairs (i < j) parameterizing skew-symmetric 8x8 matrices so(8)
_TRIU_I, _TRIU_J = np.triu_indices(8, k=1)


def truncate_to_bf16(x: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE-754 BFloat16 quantization (round-to-nearest-even on FP32 top 16 bits)."""
    x32 = np.asarray(x, dtype=np.float32)
    bits = x32.view(np.uint32)
    lsb = (bits >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    bf16_bits = (bits + rounding_bias) & np.uint32(0xFFFF0000)
    # Preserve NaNs cleanly
    nan_mask = np.isnan(x32)
    out = bf16_bits.view(np.float32).astype(x.dtype if x.dtype == np.float64 else np.float32)
    if np.any(nan_mask):
        out[nan_mask] = np.nan
    return out


def vec28_to_so8(v: np.ndarray) -> np.ndarray:
    """Map [..., 28] vector to skew-symmetric [..., 8, 8] matrix in so(8), clamped to ||A||_F <= pi/2."""
    v = np.asarray(v)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    # Frobenius norm of A = sqrt(2) * ||v||_2; clamp so ||A||_F <= pi/2 (~1.5708)
    max_v = (np.pi / 2.0) / np.sqrt(2.0)
    scale = np.minimum(1.0, max_v / np.maximum(norm, 1e-12))
    vc = v * scale
    A = np.zeros(vc.shape[:-1] + (8, 8), dtype=vc.dtype)
    A[..., _TRIU_I, _TRIU_J] = vc
    A[..., _TRIU_J, _TRIU_I] = -vc
    return A


def so8_to_vec28(G: np.ndarray) -> np.ndarray:
    """Adjoint projection from [..., 8, 8] cotangent matrix to [..., 28] skew-symmetric coordinates."""
    skew = G - np.swapaxes(G, -1, -2)
    return skew[..., _TRIU_I, _TRIU_J]


def vmf_cosine_router(q: np.ndarray, prototypes: np.ndarray, kappa: float = 4.0, bf16: bool = False) -> np.ndarray:
    """
    Bounded von Mises-Fisher cosine router:
      s_m = sigmoid(kappa * <q / ||q||, mu_m / ||mu_m||>) in (0, 1).
    Immune to the v1 Cauchy 1/(1 - eta)^2 BF16 division-by-zero NaN crash.
    """
    if bf16:
        q = truncate_to_bf16(q)
        prototypes = truncate_to_bf16(prototypes)
    q_norm = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-6)
    p_norm = prototypes / np.maximum(np.linalg.norm(prototypes, axis=-1, keepdims=True), 1e-6)
    scores = kappa * np.einsum("...d,md->...m", q_norm, p_norm)
    if bf16:
        scores = truncate_to_bf16(scores)
    gates = 1.0 / (1.0 + np.exp(-np.clip(scores, -15.0, 15.0)))
    return truncate_to_bf16(gates) if bf16 else gates


def matmul_exp_so8(Omega: np.ndarray, bf16: bool = False) -> np.ndarray:
    """
    9-matmul (8 internal + 1 state) scaling-and-squaring exponential exp(Omega) in SO(8):
      P_4(X) = I + X + X^2/2 + X^3/6 + X^4/24  with X = Omega / 32, followed by 5 squarings: P_4(Omega/32)^32.
    Matches GPU/Triton semantics: BF16 HBM input/output quantization with FP32 intra-warp register accumulation.
    """
    Om = truncate_to_bf16(Omega).astype(np.float32) if bf16 else Omega
    eye = np.eye(8, dtype=Om.dtype)
    X = Om * (1.0 / 32.0)
    X2 = X @ X
    X3 = X2 @ X
    X4 = X2 @ X2
    P = eye + X + 0.5 * X2 + (1.0 / 6.0) * X3 + (1.0 / 24.0) * X4
    for _ in range(5):
        P = P @ P
    return P


def matmul_exp_so8_backward(Omega: np.ndarray, grad_g: np.ndarray) -> np.ndarray:
    """
    Exact analytical backward pass through P_4(Omega / 32)^32 in so(8).
    """
    eye = np.eye(8, dtype=Omega.dtype)
    X = Omega * (1.0 / 32.0)
    X2 = X @ X
    X3 = X2 @ X
    X4 = X2 @ X2
    Ps = [eye + X + 0.5 * X2 + (1.0 / 6.0) * X3 + (1.0 / 24.0) * X4]
    for _ in range(4):
        Ps.append(Ps[-1] @ Ps[-1])

    dP = grad_g
    for k in range(4, -1, -1):
        PkT = np.swapaxes(Ps[k], -1, -2)
        dP = dP @ PkT + PkT @ dP

    dX = dP.copy()
    dX2 = 0.5 * dP
    dX3 = (1.0 / 6.0) * dP
    dX4 = (1.0 / 24.0) * dP

    dX2 = dX2 + dX4 @ np.swapaxes(X2, -1, -2) + np.swapaxes(X2, -1, -2) @ dX4
    dX2 = dX2 + dX3 @ np.swapaxes(X, -1, -2)
    dX = dX + np.swapaxes(X2, -1, -2) @ dX3
    dX = dX + dX2 @ np.swapaxes(X, -1, -2) + np.swapaxes(X, -1, -2) @ dX2

    return (1.0 / 32.0) * dX


def newton_schulz_project_so8(U: np.ndarray, bf16: bool = False) -> np.ndarray:
    """Two-step cubic Newton-Schulz manifold polish in FP32/FP64 registers before optional BF16 HBM writeout."""
    W = U.astype(np.float32) if bf16 else U
    eye = np.eye(8, dtype=W.dtype)
    for _ in range(2):
        W = 0.5 * (W @ (3.0 * eye - np.swapaxes(W, -1, -2) @ W))
    return truncate_to_bf16(W) if bf16 else W


def compute_commutator_generators(
    A_seq: np.ndarray,
    beta: np.ndarray,
    gamma: np.ndarray,
    lambda_s: float = 0.70,
    bf16: bool = False,
) -> np.ndarray:
    """
    Pre-scan local phrase EMA + 2-token Lie commutator filter:
      S_{t} = lambda_s * S_{t-1} + A_t
      Omega_t = beta_t * A_t - gamma_t * [A_t, S_{t-1}]
    Because S_t is computed BEFORE the SO(8) group recurrence, the group scan U_t = g_t U_{t-1}
    is 100% associative while 1D collinear noise satisfies [X, X] == 0 identically!
    Shapes:
      A_seq: [L, ..., 8, 8] skew-symmetric
      beta, gamma: [L, ..., 1, 1] scalar gates
    """
    L = A_seq.shape[0]
    S_prev = np.zeros_like(A_seq[0])
    Omegas = np.empty_like(A_seq)
    for t in range(L):
        At = truncate_to_bf16(A_seq[t]) if bf16 else A_seq[t]
        comm = At @ S_prev - S_prev @ At
        if bf16:
            comm = truncate_to_bf16(comm)
        # Ensure exact skew-symmetry after BF16 rounding
        comm = 0.5 * (comm - np.swapaxes(comm, -1, -2))
        Om = beta[t] * At - gamma[t] * comm
        Omegas[t] = truncate_to_bf16(Om) if bf16 else Om
        S_prev = lambda_s * S_prev + At
        if bf16:
            S_prev = truncate_to_bf16(S_prev)
    return Omegas


def sequential_so8_scan(
    Omegas: np.ndarray,
    U0: np.ndarray | None = None,
    chunk_size: int = 64,
    polish_boundaries: bool = True,
    bf16: bool = False,
) -> np.ndarray:
    """Reference step-by-step O(L) recurrence U_t = g_t U_{t-1}."""
    L = Omegas.shape[0]
    batch_shape = Omegas.shape[1:-2]
    work_dtype = np.float32 if bf16 else Omegas.dtype
    U_prev = np.broadcast_to(np.eye(8, dtype=work_dtype), batch_shape + (8, 8)).copy() if U0 is None else U0.astype(work_dtype).copy()
    U_all = np.empty(Omegas.shape, dtype=work_dtype)
    for t in range(L):
        gt = matmul_exp_so8(Omegas[t], bf16=bf16)
        U_prev = gt @ U_prev.astype(gt.dtype)
        if polish_boundaries and ((t + 1) % chunk_size == 0):
            U_prev = newton_schulz_project_so8(U_prev, bf16=bf16)
        U_all[t] = truncate_to_bf16(U_prev) if bf16 else U_prev
    return U_all


def parallel_chunked_so8_scan(
    Omegas: np.ndarray,
    U0: np.ndarray | None = None,
    chunk_size: int = 64,
    polish_boundaries: bool = True,
    bf16: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Mirrors the exact Triton C=64 GPU SRAM kernel:
      1. Within each chunk of C tokens, compute g_{c,0..C-1} = MatmulExpSO(Omega_{c,j}) in parallel.
      2. Run a log2(C)-depth associative prefix tree scan with left-multiplication (b, a) -> a @ b
         so prefix[j] = g_j @ g_{j-1} @ ... @ g_0.
      3. Multiply chunk prefixes on the right by chunk boundary state U_{c-1, end}, saving ONLY
         chunk boundary states (302 B/tok HBM) for backward recomputation.
    Returns:
      U_all:        [L, ..., 8, 8]
      U_boundaries: [num_chunks, ..., 8, 8]
    """
    L = Omegas.shape[0]
    batch_shape = Omegas.shape[1:-2]
    U_prev = np.broadcast_to(np.eye(8, dtype=Omegas.dtype), batch_shape + (8, 8)).copy() if U0 is None else U0.copy()
    U_all = np.empty_like(Omegas)
    num_chunks = (L + chunk_size - 1) // chunk_size
    U_boundaries = np.empty((num_chunks,) + batch_shape + (8, 8), dtype=Omegas.dtype)

    for c in range(num_chunks):
        s = c * chunk_size
        e = min(L, s + chunk_size)
        clen = e - s
        prefix = matmul_exp_so8(Omegas[s:e], bf16=bf16)  # [clen, ..., 8, 8]

        # Associative parallel Hillis-Steele / Blelloch prefix tree in log2(clen) levels (FP32/FP64 SRAM registers)
        step = 1
        while step < clen:
            left_shifted = prefix[:-step].copy()
            prefix[step:] = prefix[step:] @ left_shifted
            step *= 2

        U_chunk = prefix @ U_prev.astype(prefix.dtype)[None, ...]
        if polish_boundaries and (clen == chunk_size):
            U_chunk[-1] = newton_schulz_project_so8(U_chunk[-1], bf16=bf16)
        if bf16:
            U_chunk = truncate_to_bf16(U_chunk)
        U_all[s:e] = U_chunk
        U_prev = U_chunk[-1]
        U_boundaries[c] = U_prev

    return U_all, U_boundaries


def so8_scan_backward_from_checkpoints(
    Omegas: np.ndarray,
    U_boundaries: np.ndarray,
    grad_U_all: np.ndarray,
    U0: np.ndarray | None = None,
    chunk_size: int = 64,
) -> np.ndarray:
    """
    Exact O(L) backward pass recomputing intra-chunk states ONLY from chunk-boundary checkpoints
    (matching the Triton custom autograd backward kernel with polish_boundaries=False).
    """
    L = Omegas.shape[0]
    batch_shape = Omegas.shape[1:-2]
    U_init = np.broadcast_to(np.eye(8, dtype=Omegas.dtype), batch_shape + (8, 8)) if U0 is None else U0
    num_chunks = (L + chunk_size - 1) // chunk_size

    grad_Omegas = np.empty_like(Omegas)
    G_next = np.zeros(batch_shape + (8, 8), dtype=Omegas.dtype)

    for c in range(num_chunks - 1, -1, -1):
        s = c * chunk_size
        e = min(L, s + chunk_size)
        U_start = U_init if c == 0 else U_boundaries[c - 1]

        # Recompute intra-chunk g_j and U_j in SRAM
        g_chunk = matmul_exp_so8(Omegas[s:e], bf16=False)
        U_states = np.empty_like(g_chunk)
        prev = U_start
        for j in range(e - s):
            prev = g_chunk[j] @ prev
            U_states[j] = prev

        # Reverse recurrence inside chunk: U_j = g_j @ U_{j-1}
        for j in range(e - s - 1, -1, -1):
            G_curr = grad_U_all[s + j] + G_next
            U_jm1 = U_start if j == 0 else U_states[j - 1]
            grad_gj = G_curr @ np.swapaxes(U_jm1, -1, -2)
            grad_Omegas[s + j] = matmul_exp_so8_backward(Omegas[s + j], grad_gj)
            G_next = np.swapaxes(g_chunk[j], -1, -2) @ G_curr

    return grad_Omegas
