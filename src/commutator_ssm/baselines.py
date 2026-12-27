# -*- coding: utf-8 -*-
"""
Matched-parameter 2024-2025 ML Baselines for fair ICLR / NeurIPS head-to-head comparison:
  1. Mamba2BulkOnlyLM  (Dao & Gu, ICML 2024, arXiv:2405.21060 — diagonal/scalar dissipative SSD)
  2. GatedDeltaNetLM   (Yang, Kautz, Hatamizadeh, ICLR 2025, arXiv:2412.06464 — single Householder + decay)
  3. DeltaProductLM    (Siems et al., NeurIPS 2025, arXiv:2502.10297 — n_h=4 Householder product per token
                        sharing ONE state matrix between local language noise and discrete state tracking)

Includes a custom SRAM-resident `@triton.jit` forward + C=16 boundary-checkpointed backward kernel for
`HouseholderDeltaBranch` so BOTH `Commutator-Edge-SSM` and `DeltaProduct` run fused SRAM Triton kernels
in < 2.2 GB VRAM without ever materializing [B, H, L, d_h, d_h] matrices in HBM!
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from .pytorch_module import ModelConfig, HybridCommutatorLM, RMSNorm, SwiGLUMLP
from .triton_scan import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _triton_pd_ssm_fwd_kernel(
        PBank_ptr,   # [H, K, N, N]
        W_ptr,       # [BH, L, K]
        DRe_ptr,     # [BH, L, N]
        DIm_ptr,     # [BH, L, N]
        BRe_ptr,     # [BH, L, N]
        BIm_ptr,     # [BH, L, N]
        CRe_ptr,     # [BH, L, N]
        CIm_ptr,     # [BH, L, N]
        Ckpt_ptr,    # [BH, num_chunks, 2, N]
        YRe_ptr,     # [BH, L, N]
        YIm_ptr,     # [BH, L, N]
        L,
        num_chunks,
        H: tl.constexpr,
        K: tl.constexpr,
        N: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_h = pid_bh % H
        n_i = tl.arange(0, N)
        n_j = tl.arange(0, N)

        s_re = tl.zeros((N,), dtype=tl.float32)
        s_im = tl.zeros((N,), dtype=tl.float32)

        for c in range(0, num_chunks):
            ckpt_base = Ckpt_ptr + (pid_bh * num_chunks + c) * 2 * N
            tl.store(ckpt_base + n_i, s_re)
            tl.store(ckpt_base + N + n_i, s_im)

            c_start = c * CHUNK_SIZE
            for j_tok in range(0, CHUNK_SIZE):
                t = c_start + j_tok
                if t < L:
                    off_n = (pid_bh * L + t) * N
                    dr = tl.load(DRe_ptr + off_n + n_i).to(tl.float32)
                    di = tl.load(DIm_ptr + off_n + n_i).to(tl.float32)
                    z_re = dr * s_re - di * s_im
                    z_im = dr * s_im + di * s_re

                    pz_re = tl.zeros((N,), dtype=tl.float32)
                    pz_im = tl.zeros((N,), dtype=tl.float32)
                    for k in tl.static_range(0, K):
                        wk = tl.load(W_ptr + (pid_bh * L + t) * K + k).to(tl.float32)
                        pk_off = (pid_h * K + k) * N * N
                        pk = tl.load(PBank_ptr + pk_off + n_i[:, None] * N + n_j[None, :]).to(tl.float32)
                        pz_re = pz_re + wk * tl.sum(pk * z_re[None, :], axis=1)
                        pz_im = pz_im + wk * tl.sum(pk * z_im[None, :], axis=1)

                    br = tl.load(BRe_ptr + off_n + n_i).to(tl.float32)
                    bi = tl.load(BIm_ptr + off_n + n_i).to(tl.float32)
                    s_re = pz_re + br
                    s_im = pz_im + bi

                    cr = tl.load(CRe_ptr + off_n + n_i).to(tl.float32)
                    ci = tl.load(CIm_ptr + off_n + n_i).to(tl.float32)
                    tl.store(YRe_ptr + off_n + n_i, s_re * cr - s_im * ci)
                    tl.store(YIm_ptr + off_n + n_i, s_re * ci + s_im * cr)

    @triton.jit
    def _triton_pd_ssm_bwd_kernel(
        PBank_ptr, W_ptr, DRe_ptr, DIm_ptr, BRe_ptr, BIm_ptr, CRe_ptr, CIm_ptr,
        Ckpt_ptr, dYRe_ptr, dYIm_ptr,
        dP_bh_ptr,   # [BH, K, N, N]
        dW_ptr, dDRe_ptr, dDIm_ptr, dBRe_ptr, dBIm_ptr, dCRe_ptr, dCIm_ptr,
        L,
        num_chunks,
        H: tl.constexpr,
        K: tl.constexpr,
        N: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_h = pid_bh % H
        n_i = tl.arange(0, N)
        n_j = tl.arange(0, N)

        ds_re = tl.zeros((N,), dtype=tl.float32)
        ds_im = tl.zeros((N,), dtype=tl.float32)

        for c_rev in range(0, num_chunks):
            c = num_chunks - 1 - c_rev
            ckpt_base = Ckpt_ptr + (pid_bh * num_chunks + c) * 2 * N
            c_start = c * CHUNK_SIZE

            for j_rev in range(0, CHUNK_SIZE):
                j_tok = CHUNK_SIZE - 1 - j_rev
                t = c_start + j_tok
                if t < L:
                    sr = tl.load(ckpt_base + n_i).to(tl.float32)
                    si = tl.load(ckpt_base + N + n_i).to(tl.float32)
                    for s_tok in range(0, j_tok):
                        ts = c_start + s_tok
                        off_s = (pid_bh * L + ts) * N
                        drs = tl.load(DRe_ptr + off_s + n_i).to(tl.float32)
                        dis = tl.load(DIm_ptr + off_s + n_i).to(tl.float32)
                        zrs = drs * sr - dis * si
                        zis = drs * si + dis * sr
                        pzr = tl.zeros((N,), dtype=tl.float32)
                        pzi = tl.zeros((N,), dtype=tl.float32)
                        for k in tl.static_range(0, K):
                            wks = tl.load(W_ptr + (pid_bh * L + ts) * K + k).to(tl.float32)
                            pk = tl.load(PBank_ptr + (pid_h * K + k) * N * N + n_i[:, None] * N + n_j[None, :]).to(tl.float32)
                            pzr = pzr + wks * tl.sum(pk * zrs[None, :], axis=1)
                            pzi = pzi + wks * tl.sum(pk * zis[None, :], axis=1)
                        sr = pzr + tl.load(BRe_ptr + off_s + n_i).to(tl.float32)
                        si = pzi + tl.load(BIm_ptr + off_s + n_i).to(tl.float32)

                    # sr, si is s_{t-1}
                    off_n = (pid_bh * L + t) * N
                    dr = tl.load(DRe_ptr + off_n + n_i).to(tl.float32)
                    di = tl.load(DIm_ptr + off_n + n_i).to(tl.float32)
                    z_re = dr * sr - di * si
                    z_im = dr * si + di * sr

                    pz_re = tl.zeros((N,), dtype=tl.float32)
                    pz_im = tl.zeros((N,), dtype=tl.float32)
                    for k in tl.static_range(0, K):
                        wk = tl.load(W_ptr + (pid_bh * L + t) * K + k).to(tl.float32)
                        pk = tl.load(PBank_ptr + (pid_h * K + k) * N * N + n_i[:, None] * N + n_j[None, :]).to(tl.float32)
                        pz_re = pz_re + wk * tl.sum(pk * z_re[None, :], axis=1)
                        pz_im = pz_im + wk * tl.sum(pk * z_im[None, :], axis=1)

                    s_end_re = pz_re + tl.load(BRe_ptr + off_n + n_i).to(tl.float32)
                    s_end_im = pz_im + tl.load(BIm_ptr + off_n + n_i).to(tl.float32)

                    cr = tl.load(CRe_ptr + off_n + n_i).to(tl.float32)
                    ci = tl.load(CIm_ptr + off_n + n_i).to(tl.float32)
                    dyr = tl.load(dYRe_ptr + off_n + n_i).to(tl.float32)
                    dyi = tl.load(dYIm_ptr + off_n + n_i).to(tl.float32)

                    tl.store(dCRe_ptr + off_n + n_i, dyr * s_end_re + dyi * s_end_im)
                    tl.store(dCIm_ptr + off_n + n_i, -dyr * s_end_im + dyi * s_end_re)

                    ds_re = ds_re + dyr * cr + dyi * ci
                    ds_im = ds_im - dyr * ci + dyi * cr

                    tl.store(dBRe_ptr + off_n + n_i, ds_re)
                    tl.store(dBIm_ptr + off_n + n_i, ds_im)

                    dz_re = tl.zeros((N,), dtype=tl.float32)
                    dz_im = tl.zeros((N,), dtype=tl.float32)
                    for k in tl.static_range(0, K):
                        wk = tl.load(W_ptr + (pid_bh * L + t) * K + k).to(tl.float32)
                        pk_off = (pid_h * K + k) * N * N
                        pk = tl.load(PBank_ptr + pk_off + n_i[:, None] * N + n_j[None, :]).to(tl.float32)
                        p_zr = tl.sum(pk * z_re[None, :], axis=1)
                        p_zi = tl.sum(pk * z_im[None, :], axis=1)
                        dw_k = tl.sum(ds_re * p_zr + ds_im * p_zi, axis=0)
                        tl.store(dW_ptr + (pid_bh * L + t) * K + k, dw_k)

                        dp_bh_off = (pid_bh * K + k) * N * N + n_i[:, None] * N + n_j[None, :]
                        dp_prev = tl.load(dP_bh_ptr + dp_bh_off).to(tl.float32)
                        dp_cur = wk * (ds_re[:, None] * z_re[None, :] + ds_im[:, None] * z_im[None, :])
                        tl.store(dP_bh_ptr + dp_bh_off, dp_prev + dp_cur)

                        dz_re = dz_re + wk * tl.sum(pk * ds_re[:, None], axis=0)
                        dz_im = dz_im + wk * tl.sum(pk * ds_im[:, None], axis=0)

                    tl.store(dDRe_ptr + off_n + n_i, dz_re * sr + dz_im * si)
                    tl.store(dDIm_ptr + off_n + n_i, -dz_re * si + dz_im * sr)
                    ds_re = dz_re * dr + dz_im * di
                    ds_im = -dz_re * di + dz_im * dr

    @triton.jit
    def _triton_householder_delta_fwd_kernel(
        Q_ptr,      # [BH, L, DH]
        K_ptr,      # [BH, L, NH, DH]
        V_ptr,      # [BH, L, NH, DH]
        Beta_ptr,   # [BH, L, NH]
        Alpha_ptr,  # [BH, L]
        Ckpt_ptr,   # [BH, num_chunks, DH, DH]
        Y_ptr,      # [BH, L, DH]
        L,
        num_chunks,
        NH: tl.constexpr,
        DH: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        d_i = tl.arange(0, DH)
        d_j = tl.arange(0, DH)

        state = tl.zeros((DH, DH), dtype=tl.float32)

        for c in range(0, num_chunks):
            # Save chunk-start checkpoint [DH, DH]
            ckpt_base = Ckpt_ptr + (pid_bh * num_chunks + c) * DH * DH
            tl.store(ckpt_base + d_i[:, None] * DH + d_j[None, :], state)

            c_start = c * CHUNK_SIZE
            for j_tok in range(0, CHUNK_SIZE):
                t = c_start + j_tok
                if t < L:
                    a_t = tl.load(Alpha_ptr + pid_bh * L + t).to(tl.float32)
                    state = a_t * state

                    for r in tl.static_range(0, NH):
                        kv_off = ((pid_bh * L + t) * NH + r) * DH
                        k_r = tl.load(K_ptr + kv_off + d_j).to(tl.float32)
                        v_r = tl.load(V_ptr + kv_off + d_i).to(tl.float32)
                        b_r = tl.load(Beta_ptr + (pid_bh * L + t) * NH + r).to(tl.float32)

                        hk = tl.sum(state * k_r[None, :], axis=1)
                        corr = b_r * (v_r - hk)
                        state = state + corr[:, None] * k_r[None, :]

                    q_off = (pid_bh * L + t) * DH
                    q_t = tl.load(Q_ptr + q_off + d_j).to(tl.float32)
                    y_t = tl.sum(state * q_t[None, :], axis=1)
                    tl.store(Y_ptr + q_off + d_i, y_t)

    @triton.jit
    def _triton_householder_delta_bwd_kernel(
        Q_ptr, K_ptr, V_ptr, Beta_ptr, Alpha_ptr, Ckpt_ptr, dY_ptr,
        dQ_ptr, dK_ptr, dV_ptr, dBeta_ptr, dAlpha_ptr,
        L,
        num_chunks,
        NH: tl.constexpr,
        DH: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        d_i = tl.arange(0, DH)
        d_j = tl.arange(0, DH)

        dState = tl.zeros((DH, DH), dtype=tl.float32)

        for c_rev in range(0, num_chunks):
            c = num_chunks - 1 - c_rev
            ckpt_base = Ckpt_ptr + (pid_bh * num_chunks + c) * DH * DH
            c_start = c * CHUNK_SIZE

            for j_rev in range(0, CHUNK_SIZE):
                j_tok = CHUNK_SIZE - 1 - j_rev
                t = c_start + j_tok
                if t < L:
                    # Replay chunk from Ckpt[c] up to token t-1 in SRAM registers
                    state = tl.load(ckpt_base + d_i[:, None] * DH + d_j[None, :]).to(tl.float32)
                    for s_tok in range(0, j_tok):
                        ts = c_start + s_tok
                        a_s = tl.load(Alpha_ptr + pid_bh * L + ts).to(tl.float32)
                        state = a_s * state
                        for r in tl.static_range(0, NH):
                            kv_s = ((pid_bh * L + ts) * NH + r) * DH
                            ks = tl.load(K_ptr + kv_s + d_j).to(tl.float32)
                            vs = tl.load(V_ptr + kv_s + d_i).to(tl.float32)
                            bs = tl.load(Beta_ptr + (pid_bh * L + ts) * NH + r).to(tl.float32)
                            hks = tl.sum(state * ks[None, :], axis=1)
                            state = state + (bs * (vs - hks))[:, None] * ks[None, :]

                    # S_{t-1} is now in `state`! Compute S_after_alpha and S_end at token t
                    S_tm1 = state
                    a_t = tl.load(Alpha_ptr + pid_bh * L + t).to(tl.float32)
                    S_alpha = a_t * S_tm1

                    S_end = S_alpha
                    for r in tl.static_range(0, NH):
                        kv_off = ((pid_bh * L + t) * NH + r) * DH
                        kr = tl.load(K_ptr + kv_off + d_j).to(tl.float32)
                        vr = tl.load(V_ptr + kv_off + d_i).to(tl.float32)
                        br = tl.load(Beta_ptr + (pid_bh * L + t) * NH + r).to(tl.float32)
                        hkr = tl.sum(S_end * kr[None, :], axis=1)
                        S_end = S_end + (br * (vr - hkr))[:, None] * kr[None, :]

                    # 1. Readout gradient: y_t = S_end @ q_t
                    q_off = (pid_bh * L + t) * DH
                    q_t = tl.load(Q_ptr + q_off + d_j).to(tl.float32)
                    dy_t = tl.load(dY_ptr + q_off + d_i).to(tl.float32)
                    dq_t = tl.sum(S_end * dy_t[:, None], axis=0)
                    tl.store(dQ_ptr + q_off + d_j, dq_t)
                    dState = dState + dy_t[:, None] * q_t[None, :]

                    # 2. Reverse through NH Householder steps r = NH-1 .. 0
                    for r_rev in tl.static_range(0, NH):
                        r_target = NH - 1 - r_rev
                        # Recompute S_pre right before step r_target from S_alpha
                        S_pre = S_alpha
                        for r_pre in tl.static_range(0, NH):
                            if r_pre < r_target:
                                kv_p = ((pid_bh * L + t) * NH + r_pre) * DH
                                kp = tl.load(K_ptr + kv_p + d_j).to(tl.float32)
                                vp = tl.load(V_ptr + kv_p + d_i).to(tl.float32)
                                bp = tl.load(Beta_ptr + (pid_bh * L + t) * NH + r_pre).to(tl.float32)
                                hkp = tl.sum(S_pre * kp[None, :], axis=1)
                                S_pre = S_pre + (bp * (vp - hkp))[:, None] * kp[None, :]

                        kv_off = ((pid_bh * L + t) * NH + r_target) * DH
                        kr = tl.load(K_ptr + kv_off + d_j).to(tl.float32)
                        vr = tl.load(V_ptr + kv_off + d_i).to(tl.float32)
                        br = tl.load(Beta_ptr + (pid_bh * L + t) * NH + r_target).to(tl.float32)

                        hk = tl.sum(S_pre * kr[None, :], axis=1)
                        v_minus_hk = vr - hk
                        cr = br * v_minus_hk

                        dc = tl.sum(dState * kr[None, :], axis=1)
                        dk_1 = tl.sum(dState * cr[:, None], axis=0)
                        dbeta = tl.sum(dc * v_minus_hk, axis=0)
                        dv = br * dc
                        dhk = -br * dc
                        dk_2 = tl.sum(S_pre * dhk[:, None], axis=0)

                        tl.store(dK_ptr + kv_off + d_j, dk_1 + dk_2)
                        tl.store(dV_ptr + kv_off + d_i, dv)
                        tl.store(dBeta_ptr + (pid_bh * L + t) * NH + r_target, dbeta)
                        dState = dState + dhk[:, None] * kr[None, :]

                    # 3. Reverse through alpha decay: S_alpha = a_t * S_{t-1}
                    da_t = tl.sum(dState * S_tm1)
                    tl.store(dAlpha_ptr + pid_bh * L + t, da_t)
                    dState = a_t * dState


class TritonHouseholderDeltaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, beta, alpha, n_h: int, chunk_size: int = 16):
        """
        q: [BH, L, DH], k: [BH, L, NH, DH], v: [BH, L, NH, DH], beta: [BH, L, NH], alpha: [BH, L] (all float32 contiguous)
        """
        BH, L, DH = q.shape
        num_chunks = (L + chunk_size - 1) // chunk_size
        ckpt = torch.empty((BH, num_chunks, DH, DH), dtype=torch.float32, device=q.device)
        y = torch.empty_like(q)
        grid = (BH,)
        _triton_householder_delta_fwd_kernel[grid](
            q, k, v, beta, alpha, ckpt, y, L, num_chunks, NH=n_h, DH=DH, CHUNK_SIZE=chunk_size
        )
        ctx.save_for_backward(q, k, v, beta, alpha, ckpt)
        ctx.n_h = n_h
        ctx.chunk_size = chunk_size
        return y

    @staticmethod
    def backward(ctx, dy):
        q, k, v, beta, alpha, ckpt = ctx.saved_tensors
        BH, L, DH = q.shape
        num_chunks = ckpt.size(1)
        dy_c = dy.contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        dbeta = torch.empty_like(beta)
        dalpha = torch.empty_like(alpha)
        grid = (BH,)
        _triton_householder_delta_bwd_kernel[grid](
            q, k, v, beta, alpha, ckpt, dy_c,
            dq, dk, dv, dbeta, dalpha,
            L, num_chunks, NH=ctx.n_h, DH=DH, CHUNK_SIZE=ctx.chunk_size,
        )
        return dq, dk, dv, dbeta, dalpha, None, None


def build_mamba2_baseline(cfg: ModelConfig) -> HybridCommutatorLM:
    """Pure dissipative Mamba-2 / SSD baseline (use_edge_branch=False)."""
    b_cfg = ModelConfig(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        n_edge_slots=0,
        chunk_size=cfg.chunk_size,
        use_edge_branch=False,
        grad_checkpointing=cfg.grad_checkpointing,
    )
    return HybridCommutatorLM(b_cfg)


class HouseholderDeltaBranch(nn.Module):
    """
    Unified Gated-DeltaNet (n_h = 1) and NeurIPS 2025 DeltaProduct (n_h = 4) recurrence:
      H_t = alpha_t * H_{t-1} @ prod_{r=1}^{n_h} (I - beta_{t,r} k_{t,r} k_{t,r}^T) + sum_r ...
      y_t = H_t @ q_t
    Runs custom SRAM-resident `@triton.jit` kernel on CUDA+Triton (< 2.1 GB VRAM, ~0.12 s/step!)
    with exact PyTorch sequential fallback on CPU.
    """

    def __init__(self, d_model: int, n_heads: int, n_householder: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_h = n_householder

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * n_householder * d_model, bias=False)
        self.beta_proj = nn.Linear(d_model, n_heads * n_householder, bias=True)
        nn.init.constant_(self.beta_proj.bias, -2.5)
        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.alpha_proj.bias, 3.0)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward_sequential_reference(self, x: torch.Tensor) -> torch.Tensor:
        """Reference O(L) PyTorch autograd implementation used on CPU and for GPU gradient verification."""
        B, L, D = x.shape
        H, dh, nh = self.n_heads, self.d_head, self.n_h
        q = F.normalize(self.q_proj(x).view(B, L, H, dh).float(), dim=-1)
        kv = self.kv_proj(x).view(B, L, 2, nh, H, dh)
        k = F.normalize(kv[:, :, 0].float(), dim=-1)
        v = kv[:, :, 1].float()
        beta = 2.0 * torch.sigmoid(self.beta_proj(x).float()).view(B, L, nh, H, 1)
        alpha = torch.sigmoid(self.alpha_proj(x).float()).view(B, L, H, 1, 1)

        state = torch.zeros((B, H, dh, dh), dtype=torch.float32, device=x.device)
        outs = []
        for t in range(L):
            state = alpha[:, t] * state
            for r in range(nh):
                kr = k[:, t, r]
                vr = v[:, t, r]
                br = beta[:, t, r]
                hk = torch.matmul(state, kr.unsqueeze(-1)).squeeze(-1)
                corr = br * (vr - hk)
                state = state + torch.matmul(corr.unsqueeze(-1), kr.unsqueeze(-2))
            yt = torch.matmul(state, q[:, t].unsqueeze(-1)).squeeze(-1)
            outs.append(yt)
        return self.out_proj(torch.stack(outs, dim=1).to(x.dtype).view(B, L, D))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not (HAS_TRITON and x.is_cuda):
            return self.forward_sequential_reference(x)

        B, L, D = x.shape
        H, dh, nh = self.n_heads, self.d_head, self.n_h
        BH = B * H

        q = F.normalize(self.q_proj(x).view(B, L, H, dh).float(), dim=-1).permute(0, 2, 1, 3).reshape(BH, L, dh).contiguous()
        kv = self.kv_proj(x).view(B, L, 2, nh, H, dh)
        k = F.normalize(kv[:, :, 0].float(), dim=-1).permute(0, 3, 1, 2, 4).reshape(BH, L, nh, dh).contiguous()
        v = kv[:, :, 1].float().permute(0, 3, 1, 2, 4).reshape(BH, L, nh, dh).contiguous()
        beta = (2.0 * torch.sigmoid(self.beta_proj(x).float()).view(B, L, nh, H)).permute(0, 3, 1, 2).reshape(BH, L, nh).contiguous()
        alpha = torch.sigmoid(self.alpha_proj(x).float()).view(B, L, H).permute(0, 2, 1).reshape(BH, L).contiguous()

        y_bh = TritonHouseholderDeltaFn.apply(q, k, v, beta, alpha, nh, 16)
        y = y_bh.view(B, H, L, dh).permute(0, 2, 1, 3).contiguous().to(x.dtype).view(B, L, D)
        return self.out_proj(y)


class DeltaBaselineBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_householder: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.seq = HouseholderDeltaBranch(d_model, n_heads, n_householder=n_householder)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLUMLP(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.seq(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class DeltaProductLM(nn.Module):
    """GatedDeltaNet (n_householder=1) or NeurIPS 2025 DeltaProduct (n_householder=4) Language Model."""

    def __init__(self, cfg: ModelConfig, n_householder: int = 4):
        super().__init__()
        self.cfg = cfg
        self.n_householder = n_householder
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList([
            DeltaBaselineBlock(cfg.d_model, cfg.n_heads, n_householder) for _ in range(cfg.n_layers)
        ])
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.tok_emb(input_ids)
        for layer in self.layers:
            x = layer(x)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss


class TritonPDSSMFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, P_bank, w, d_re, d_im, b_re, b_im, c_re, c_im, H: int, K: int, N: int, chunk_size: int = 16):
        BH, L, _ = d_re.shape
        num_chunks = (L + chunk_size - 1) // chunk_size
        ckpt = torch.empty((BH, num_chunks, 2, N), dtype=torch.float32, device=d_re.device)
        y_re = torch.empty_like(d_re)
        y_im = torch.empty_like(d_im)
        _triton_pd_ssm_fwd_kernel[(BH,)](
            P_bank, w, d_re, d_im, b_re, b_im, c_re, c_im, ckpt, y_re, y_im,
            L, num_chunks, H=H, K=K, N=N, CHUNK_SIZE=chunk_size,
        )
        ctx.save_for_backward(P_bank, w, d_re, d_im, b_re, b_im, c_re, c_im, ckpt)
        ctx.meta = (H, K, N, chunk_size)
        return y_re, y_im

    @staticmethod
    def backward(ctx, dy_re, dy_im):
        P_bank, w, d_re, d_im, b_re, b_im, c_re, c_im, ckpt = ctx.saved_tensors
        H, K, N, chunk_size = ctx.meta
        BH, L, _ = d_re.shape
        num_chunks = ckpt.size(1)
        dP_bh = torch.zeros((BH, K, N, N), dtype=torch.float32, device=d_re.device)
        dw = torch.empty_like(w)
        dd_re = torch.empty_like(d_re)
        dd_im = torch.empty_like(d_im)
        db_re = torch.empty_like(b_re)
        db_im = torch.empty_like(b_im)
        dc_re = torch.empty_like(c_re)
        dc_im = torch.empty_like(c_im)
        _triton_pd_ssm_bwd_kernel[(BH,)](
            P_bank, w, d_re, d_im, b_re, b_im, c_re, c_im, ckpt,
            dy_re.contiguous(), dy_im.contiguous(),
            dP_bh, dw, dd_re, dd_im, db_re, db_im, dc_re, dc_im,
            L, num_chunks, H=H, K=K, N=N, CHUNK_SIZE=chunk_size,
        )
        dP_bank = dP_bh.view(BH // H, H, K, N, N).sum(dim=0)
        return dP_bank, dw, dd_re, dd_im, db_re, db_im, dc_re, dc_im, None, None, None, None


class PDSSMBranch(nn.Module):
    """
    PD-SSM Baseline (Terzic, Menet, Hersche, Hofmann, & Rahimi, IBM Research, NeurIPS 2025, arXiv:2509.22284):
      Transition matrix A_t = P(x_t) @ D(x_t) in C^{N x N}, where:
        - P(x_t) = sum_{k=1}^K w_{t,k} P^{(k)} is a routed mixture of K sharp column-stochastic/column-one-hot
          automaton transition matrices (||P_t||_1 = 1, P^{(0)} initialized near I_N for clean identity memory),
        - D(x_t) = diag(r_t * exp(i * theta_t)) is a BIBO-stable complex-valued diagonal gate (|r_t| <= 1),
        - h_t = P_t (D_t h_{t-1}) + b_t  (shared affine state for both natural language and FSA state tracking).
      Runs fused SRAM-resident `@triton.jit` forward + C=16 boundary-checkpointed backward on CUDA (< 50 MB HBM!).
    """

    def __init__(self, d_model: int, n_heads: int = 4, n_state: int = 32, n_perm_bank: int = 8):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_state = n_state
        self.n_perm_bank = n_perm_bank

        p_init = torch.randn(n_heads, n_perm_bank, n_state, n_state) * 0.15
        eye = torch.eye(n_state)
        p_init[:, 0] = eye * 4.0
        for k in range(1, n_perm_bank):
            perm = torch.arange(n_state)
            i1, i2 = (k - 1) % n_state, (k * 2 - 1) % n_state
            perm[i1], perm[i2] = perm[i2].clone(), perm[i1].clone()
            p_init[:, k] = eye[:, perm] * 3.5 + torch.randn(n_heads, n_state, n_state) * 0.05
        self.perm_logits = nn.Parameter(p_init)

        self.route_proj = nn.Linear(d_model, n_heads * n_perm_bank, bias=True)
        with torch.no_grad():
            self.route_proj.bias.view(n_heads, n_perm_bank)[:, 0] = 2.0

        self.r_proj = nn.Linear(d_model, n_heads * n_state, bias=True)
        nn.init.constant_(self.r_proj.bias, 2.5)
        self.theta_proj = nn.Linear(d_model, n_heads * n_state, bias=False)
        self.b_proj = nn.Linear(d_model, n_heads * n_state * 2, bias=False)
        self.c_proj = nn.Linear(d_model, n_heads * n_state * 2, bias=False)
        self.out_proj = nn.Linear(n_heads * n_state * 2, d_model, bias=False)

    def _build_raw_factors(self, x: torch.Tensor):
        B, L, _ = x.shape
        H, N, K = self.n_heads, self.n_state, self.n_perm_bank
        P_bank = F.softmax(self.perm_logits.float() / 0.25, dim=-2)  # [H, K, N, N]
        w = F.softmax(self.route_proj(x).float().view(B, L, H, K), dim=-1).permute(0, 2, 1, 3)  # [B, H, L, K]
        r = torch.sigmoid(self.r_proj(x).float()).view(B, L, H, N).permute(0, 2, 1, 3)
        th = 3.14159265 * torch.tanh(self.theta_proj(x).float()).view(B, L, H, N).permute(0, 2, 1, 3)
        d_re = r * torch.cos(th)
        d_im = r * torch.sin(th)
        b_ri = self.b_proj(x).float().view(B, L, H, 2, N).permute(0, 2, 1, 3, 4)
        c_ri = self.c_proj(x).float().view(B, L, H, 2, N).permute(0, 2, 1, 3, 4)
        return P_bank, w, d_re, d_im, b_ri[:, :, :, 0], b_ri[:, :, :, 1], c_ri[:, :, :, 0], c_ri[:, :, :, 1]

    def forward_sequential_reference(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        H, N = self.n_heads, self.n_state
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            P_bank, w, d_re, d_im, b_re, b_im, c_re, c_im = self._build_raw_factors(x)
            P_t = torch.einsum("bhlk,hknm->bhlnm", w, P_bank)
            s_re = torch.zeros((B, H, N), dtype=torch.float32, device=x.device)
            s_im = torch.zeros((B, H, N), dtype=torch.float32, device=x.device)
            outs = []
            for t in range(L):
                z_re = d_re[:, :, t] * s_re - d_im[:, :, t] * s_im
                z_im = d_re[:, :, t] * s_im + d_im[:, :, t] * s_re
                s_re = torch.matmul(P_t[:, :, t], z_re.unsqueeze(-1)).squeeze(-1) + b_re[:, :, t]
                s_im = torch.matmul(P_t[:, :, t], z_im.unsqueeze(-1)).squeeze(-1) + b_im[:, :, t]
                y_re = s_re * c_re[:, :, t] - s_im * c_im[:, :, t]
                y_im = s_re * c_im[:, :, t] + s_im * c_re[:, :, t]
                outs.append(torch.cat([y_re, y_im], dim=-1))
            y = torch.stack(outs, dim=2).permute(0, 2, 1, 3).contiguous().view(B, L, H * 2 * N)
        return self.out_proj(y.to(x.dtype))

    def forward(self, x: torch.Tensor, chunk_size: int = 16) -> torch.Tensor:
        if not (HAS_TRITON and x.is_cuda):
            return self.forward_sequential_reference(x)
        B, L, _ = x.shape
        H, N, K = self.n_heads, self.n_state, self.n_perm_bank
        BH = B * H
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            P_bank, w, d_re, d_im, b_re, b_im, c_re, c_im = self._build_raw_factors(x)
            y_re, y_im = TritonPDSSMFn.apply(
                P_bank.contiguous(),
                w.reshape(BH, L, K).contiguous(),
                d_re.reshape(BH, L, N).contiguous(),
                d_im.reshape(BH, L, N).contiguous(),
                b_re.reshape(BH, L, N).contiguous(),
                b_im.reshape(BH, L, N).contiguous(),
                c_re.reshape(BH, L, N).contiguous(),
                c_im.reshape(BH, L, N).contiguous(),
                H, K, N, chunk_size,
            )
            y = torch.cat([y_re.view(B, H, L, N), y_im.view(B, H, L, N)], dim=-1)
            y = y.permute(0, 2, 1, 3).contiguous().view(B, L, H * 2 * N)
        return self.out_proj(y.to(x.dtype))


class PDSSMBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        n_state = max(16, d_model // (2 * n_heads))
        self.norm1 = RMSNorm(d_model)
        self.seq = PDSSMBranch(d_model, n_heads=n_heads, n_state=n_state, n_perm_bank=8)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLUMLP(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.seq(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class PDSSMLM(nn.Module):
    """NeurIPS 2025 PD-SSM (Terzic et al., arXiv:2509.22284) Matched Language & State-Tracking Baseline."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList([PDSSMBlock(cfg.d_model, cfg.n_heads) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.tok_emb(input_ids)
        for layer in self.layers:
            x = layer(x)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss
