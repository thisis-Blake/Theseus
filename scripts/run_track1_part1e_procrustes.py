"""Track 1 Part 1E: Strictly Zero-Training Procrustes Alignment, Head-Permutation
Transplants, Linear Interpolation Barriers, Emergence Curve & O(512)-Invariant Noether Charges.

Tests whether cross-optimizer (AdamW -> Muon) and cross-early-window (mixed vs code_first)
swap failures on 45M TinyGPT checkpoints are caused by orthogonal residual-stream basis
rotation/rescaling + head-index permutation, or by genuinely incompatible circuit computation.

Hard constraints:
  - Zero new model training (loads existing Track 1 checkpoints only).
  - GPU pinned exclusively to RTX 4090 by UUID (GPU-PRIMARY-4090-UUID).
  - Strict Batch A -> Batch B hygiene: ALL alignment matrices, norm scalars, and Hungarian
    head permutations are fitted strictly on unlabeled Batch A calibration tokens (never
    task labels, never Batch B). ALL transplants and barriers are evaluated strictly on
    held-out Batch B.
  - Plain terminology exclusively (Theseus, essential, backup group, low-impact tail / unused).

Outputs:
  /mnt/backup/models/census-runs/track1-lockin/part1e_procrustes/part1e_procrustes_summary.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.stats import mannwhitneyu, pearsonr, spearmanr  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_track1_common import is_weight_tied, spearman_rank_corr  # noqa: E402
from run_track1_part1c_critical_period import build_code_eval_splits  # noqa: E402

from head_census.core.interfaces import CalibrationStats, MaskEvaluator, MaskScore  # noqa: E402
from head_census.hygiene import enforce_hf_home, resolve_4090_device  # noqa: E402
from head_census.models.swap import restore_head_subset_  # noqa: E402
from head_census.models.tiny_gpt import (  # noqa: E402
    TinyGPT,
    TinyGPTConfig,
    TinyGPTHeadMasker,
    TinyGPTInductionEvaluator,
    TinyGPTProseEvaluator,
)
from head_census.tasks.induction import InductionBatch, build_induction_splits  # noqa: E402
from head_census.tasks.prose import ProseBatch, build_wikitext2_splits  # noqa: E402
from head_census.tasks.splits import assert_zero_sequence_overlap  # noqa: E402

ALIGNMENT_REGIMES: tuple[str, ...] = (
    "raw_unaligned",
    "ortho_residual",
    "ortho_interface",
    "similarity_interface",
    "ridge_upper_bound",
    "attn_out_ortho",
    "attn_out_norm_matched",
)


# ---------------------------------------------------------------------------
# Induction Evaluator with Exact KLD vs. Intact Host
# ---------------------------------------------------------------------------


class TinyGPTInductionWithKLDEvaluator(TinyGPTInductionEvaluator):
    """Subclass of TinyGPTInductionEvaluator that also computes exact KL(p_intact || p_eval)."""

    def __init__(
        self,
        masker: TinyGPTHeadMasker,
        batch: InductionBatch,
        *,
        mask_chunk_size: int = 8,
    ) -> None:
        super().__init__(masker, batch, mask_chunk_size=mask_chunk_size)
        with torch.no_grad():
            self.masker.clear_mask()
            intact_h = self.masker.model.forward_hidden(self._input_ids)[:, self._logit_slice, :]
            intact_logits = self.masker.model.lm_head(intact_h).float()
            intact_lp = F.log_softmax(intact_logits, dim=-1)
            self._intact_probs = intact_lp.exp()
            self._intact_neg_entropy = (self._intact_probs * intact_lp).sum(dim=-1)
            del intact_h, intact_logits, intact_lp

    def _score_from_pred_logits(self, pred_logits: torch.Tensor) -> MaskScore:
        base = super()._score_from_pred_logits(pred_logits)
        bsz = pred_logits.shape[0]
        total_ce_intact = 0.0
        total_tokens = float(pred_logits.shape[0] * pred_logits.shape[1])
        for b0 in range(0, bsz, 8):
            b1 = min(bsz, b0 + 8)
            chunk = pred_logits[b0:b1].float()
            lp = F.log_softmax(chunk, dim=-1)
            ce_intact = -(self._intact_probs[b0:b1] * lp).sum(dim=-1)
            total_ce_intact += float(ce_intact.sum().item())
        intact_neg_ent_sum = float(self._intact_neg_entropy.sum().item())
        kld = max(0.0, (intact_neg_ent_sum + total_ce_intact) / total_tokens)
        metrics = dict(base.metrics)
        metrics["kld"] = kld
        return MaskScore(score=base.score, metrics=metrics)


# ---------------------------------------------------------------------------
# Deliverable 1: Exact Procrustes, Ridge & Hungarian Alignment Engine
# ---------------------------------------------------------------------------


def solve_orthogonal_procrustes(
    A: torch.Tensor,
    B: torch.Tensor,
) -> tuple[torch.Tensor, float, float]:
    """Solve min_{R in O(d)} ||A R - B||_F and similarity scale alpha in float64.

    SVD(A^T B) = U Sigma V^T  =>  R = U V^T in O(d) (allows reflections det(R) = +/-1),
    and optimal positive scale alpha = Tr(Sigma) / ||A||_F^2.
    """
    A64 = A.detach().to(dtype=torch.float64)
    B64 = B.detach().to(dtype=torch.float64)
    if A64.ndim != 2 or B64.ndim != 2 or A64.shape != B64.shape:
        raise ValueError(f"Expected matching 2D matrices, got {tuple(A64.shape)} vs {tuple(B64.shape)}")
    cross = A64.T @ B64
    U, S, Vh = torch.linalg.svd(cross, full_matrices=True)
    R = U @ Vh
    norm_a_sq = float((A64 * A64).sum().item())
    alpha = float(S.sum().item() / max(norm_a_sq, 1e-30))
    det = float(torch.linalg.det(R).item())
    return R, alpha, det


def solve_ridge_stitch(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    ridge_lambda: float = 1e-3,
) -> torch.Tensor:
    """Solve min_M (1/N)||A M - B||_F^2 + lambda ||M||_F^2 in float64."""
    A64 = A.detach().to(dtype=torch.float64)
    B64 = B.detach().to(dtype=torch.float64)
    if A64.ndim != 2 or B64.ndim != 2 or A64.shape != B64.shape:
        raise ValueError(f"Expected matching 2D matrices, got {tuple(A64.shape)} vs {tuple(B64.shape)}")
    n = float(A64.shape[0])
    d = A64.shape[1]
    eye = torch.eye(d, dtype=torch.float64, device=A64.device)
    lhs = (A64.T @ A64) / n + float(ridge_lambda) * eye
    rhs = (A64.T @ B64) / n
    return torch.linalg.solve(lhs, rhs)


def relative_alignment_residual(
    A: torch.Tensor,
    B: torch.Tensor,
    M: torch.Tensor | None = None,
) -> float:
    """Compute exact relative residual ||A M - B||_F / ||B||_F in float64."""
    A64 = A.detach().to(dtype=torch.float64)
    B64 = B.detach().to(dtype=torch.float64)
    pred = A64 if M is None else A64 @ M.detach().to(device=A64.device, dtype=torch.float64)
    err = torch.linalg.matrix_norm(pred - B64, ord="fro").item()
    denom = torch.linalg.matrix_norm(B64, ord="fro").item()
    return float(err / max(denom, 1e-30))


@dataclass
class LayerActivations:
    """Captured per-layer intact activations for a TinyGPT model over unlabeled calibration tokens."""

    pre_block_X: list[torch.Tensor]  # length n_layer, each (N, d_model) on CPU
    post_ln1_U: list[torch.Tensor]  # length n_layer, each (N, d_model) on CPU
    pre_o_proj_Y: list[torch.Tensor]  # length n_layer, each (N, n_head, d_head) on CPU
    attn_out_DX: list[torch.Tensor]  # length n_layer, each (N, d_model) on CPU (o_proj output)
    total_tokens: int


@torch.no_grad()
def collect_model_layer_activations(
    model: TinyGPT,
    seq_batches: Sequence[torch.Tensor],
    *,
    store_dtype: torch.dtype = torch.float32,
) -> LayerActivations:
    """Capture pre-block X_l, post-ln1 U_l, pre-o_proj Y_{l,h}, and attn output DX_l across all layers."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    cfg = model.config
    n_layer = int(cfg.n_layer)
    n_head = int(cfg.n_head)
    d_head = int(cfg.d_head)

    x_buf: list[list[torch.Tensor]] = [[] for _ in range(n_layer)]
    u_buf: list[list[torch.Tensor]] = [[] for _ in range(n_layer)]
    y_buf: list[list[torch.Tensor]] = [[] for _ in range(n_layer)]
    dx_buf: list[list[torch.Tensor]] = [[] for _ in range(n_layer)]
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_block_pre(li: int):
        def _hook(_mod, args):
            x = args[0]  # (B, T, d_model)
            x_buf[li].append(x.detach().reshape(-1, cfg.d_model).to(device="cpu", dtype=store_dtype))

        return _hook

    def _make_ln1_post(li: int):
        def _hook(_mod, _args, out):
            u_buf[li].append(out.detach().reshape(-1, cfg.d_model).to(device="cpu", dtype=store_dtype))

        return _hook

    def _make_o_proj_pre(li: int):
        def _hook(_mod, args):
            y = args[0]  # (B, T, d_model)
            y_buf[li].append(
                y.detach().reshape(-1, n_head, d_head).to(device="cpu", dtype=store_dtype)
            )

        return _hook

    def _make_o_proj_post(li: int):
        def _hook(_mod, _args, out):
            dx_buf[li].append(out.detach().reshape(-1, cfg.d_model).to(device="cpu", dtype=store_dtype))

        return _hook

    for li in range(n_layer):
        blk = model.blocks[li]
        handles.append(blk.register_forward_pre_hook(_make_block_pre(li)))
        handles.append(blk.ln1.register_forward_hook(_make_ln1_post(li)))
        handles.append(blk.attn.o_proj.register_forward_pre_hook(_make_o_proj_pre(li)))
        handles.append(blk.attn.o_proj.register_forward_hook(_make_o_proj_post(li)))

    total_tokens = 0
    try:
        for batch in seq_batches:
            xb = batch.to(device=device, dtype=torch.long)
            if xb.ndim != 2:
                raise ValueError(f"Expected 2D token batch, got {tuple(xb.shape)}")
            _ = model.forward_hidden(xb)
            total_tokens += int(xb.shape[0] * xb.shape[1])
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return LayerActivations(
        pre_block_X=[torch.cat(x_buf[li], dim=0) for li in range(n_layer)],
        post_ln1_U=[torch.cat(u_buf[li], dim=0) for li in range(n_layer)],
        pre_o_proj_Y=[torch.cat(y_buf[li], dim=0) for li in range(n_layer)],
        attn_out_DX=[torch.cat(dx_buf[li], dim=0) for li in range(n_layer)],
        total_tokens=total_tokens,
    )


@dataclass
class InterfaceTransform:
    """Input and output 512x512 linear alignment transforms for one regime at one (dst_l, src_l)."""

    regime: str
    M_in: torch.Tensor  # (d_model, d_model) float64: U_H @ M_in ~= U_D
    M_out: torch.Tensor  # (d_model, d_model) float64: X_D @ M_out ~= X_H
    alpha_in: float
    alpha_out: float
    rel_res_in_a: float
    rel_res_out_a: float


@dataclass
class LayerPairAlignment:
    """All 7 alignment regimes (5 canonical + 2 attn-output-subspace) plus diagnostics."""

    dst_layer: int
    src_layer: int
    transforms: dict[str, InterfaceTransform]
    det_R_res: float
    det_R_in: float
    det_R_out: float
    det_R_dx_out: float
    alpha_in: float
    alpha_out: float
    alpha_dx_out: float
    norm_ratio_U_donor_over_host: float
    norm_ratio_X_host_over_donor: float
    norm_ratio_DX_host_over_donor: float


def fit_layer_pair_alignment(
    X_host: torch.Tensor,
    U_host: torch.Tensor,
    X_donor: torch.Tensor,
    U_donor: torch.Tensor,
    *,
    dst_layer: int,
    src_layer: int,
    DX_host: torch.Tensor | None = None,
    DX_donor: torch.Tensor | None = None,
    ridge_lambda: float = 1e-3,
    compute_device: torch.device | str = "cpu",
) -> LayerPairAlignment:
    """Fit all alignment regimes in float64 strictly on Batch A calibration activations."""
    dev = torch.device(compute_device)
    Xh = X_host.to(device=dev, dtype=torch.float64)
    Uh = U_host.to(device=dev, dtype=torch.float64)
    Xd = X_donor.to(device=dev, dtype=torch.float64)
    Ud = U_donor.to(device=dev, dtype=torch.float64)
    DXh = Xh if DX_host is None else DX_host.to(device=dev, dtype=torch.float64)
    DXd = Xd if DX_donor is None else DX_donor.to(device=dev, dtype=torch.float64)
    d = Xh.shape[1]
    eye = torch.eye(d, dtype=torch.float64, device=dev)

    # 1. raw_unaligned
    t_raw = InterfaceTransform(
        regime="raw_unaligned",
        M_in=eye.cpu(),
        M_out=eye.cpu(),
        alpha_in=1.0,
        alpha_out=1.0,
        rel_res_in_a=relative_alignment_residual(Uh, Ud, None),
        rel_res_out_a=relative_alignment_residual(Xd, Xh, None),
    )

    # 2. ortho_residual: single R_l in O(d) minimizing ||X_H R_l - X_D||_F
    R_res, _alpha_res, det_res = solve_orthogonal_procrustes(Xh, Xd)
    t_ortho_res = InterfaceTransform(
        regime="ortho_residual",
        M_in=R_res.cpu(),
        M_out=R_res.T.cpu(),
        alpha_in=1.0,
        alpha_out=1.0,
        rel_res_in_a=relative_alignment_residual(Uh, Ud, R_res),
        rel_res_out_a=relative_alignment_residual(Xd, Xh, R_res.T),
    )

    # 3. ortho_interface: separate R_in on post-ln1 (U_H R_in ~= U_D) & R_out on X (X_D R_out ~= X_H)
    R_in, alpha_in, det_in = solve_orthogonal_procrustes(Uh, Ud)
    R_out, alpha_out, det_out = solve_orthogonal_procrustes(Xd, Xh)
    t_ortho_if = InterfaceTransform(
        regime="ortho_interface",
        M_in=R_in.cpu(),
        M_out=R_out.cpu(),
        alpha_in=1.0,
        alpha_out=1.0,
        rel_res_in_a=relative_alignment_residual(Uh, Ud, R_in),
        rel_res_out_a=relative_alignment_residual(Xd, Xh, R_out),
    )

    # 4. similarity_interface: alpha_in * R_in on U, alpha_out * R_out on X (MSE-optimal alpha)
    M_sim_in = alpha_in * R_in
    M_sim_out = alpha_out * R_out
    t_sim_if = InterfaceTransform(
        regime="similarity_interface",
        M_in=M_sim_in.cpu(),
        M_out=M_sim_out.cpu(),
        alpha_in=alpha_in,
        alpha_out=alpha_out,
        rel_res_in_a=relative_alignment_residual(Uh, Ud, M_sim_in),
        rel_res_out_a=relative_alignment_residual(Xd, Xh, M_sim_out),
    )

    # 5. ridge_upper_bound: unconstrained ridge linear stitch (lambda = 1e-3)
    M_ridge_in = solve_ridge_stitch(Uh, Ud, ridge_lambda=ridge_lambda)
    M_ridge_out = solve_ridge_stitch(Xd, Xh, ridge_lambda=ridge_lambda)
    t_ridge = InterfaceTransform(
        regime="ridge_upper_bound",
        M_in=M_ridge_in.cpu(),
        M_out=M_ridge_out.cpu(),
        alpha_in=1.0,
        alpha_out=1.0,
        rel_res_in_a=relative_alignment_residual(Uh, Ud, M_ridge_in),
        rel_res_out_a=relative_alignment_residual(Xd, Xh, M_ridge_out),
    )

    norm_Uh = float(torch.linalg.matrix_norm(Uh, ord="fro").item())
    norm_Ud = float(torch.linalg.matrix_norm(Ud, ord="fro").item())
    norm_Xh = float(torch.linalg.matrix_norm(Xh, ord="fro").item())
    norm_Xd = float(torch.linalg.matrix_norm(Xd, ord="fro").item())
    norm_DXh = float(torch.linalg.matrix_norm(DXh, ord="fro").item())
    norm_DXd = float(torch.linalg.matrix_norm(DXd, ord="fro").item())

    nr_u = norm_Ud / max(norm_Uh, 1e-30)
    nr_x = norm_Xh / max(norm_Xd, 1e-30)
    nr_dx = norm_DXh / max(norm_DXd, 1e-30)

    # 6. attn_out_ortho: R_in on post-ln1 U, R_out on attention output DX (DX_D R_dx ~= DX_H), alpha=1
    R_dx_out, alpha_dx_out, det_dx_out = solve_orthogonal_procrustes(DXd, DXh)
    t_attn_ortho = InterfaceTransform(
        regime="attn_out_ortho",
        M_in=R_in.cpu(),
        M_out=R_dx_out.cpu(),
        alpha_in=1.0,
        alpha_out=1.0,
        rel_res_in_a=relative_alignment_residual(Uh, Ud, R_in),
        rel_res_out_a=relative_alignment_residual(DXd, DXh, R_dx_out),
    )

    # 7. attn_out_norm_matched: R_in on U, R_out on DX, scaled by exact norm ratios (zero MSE shrinkage!)
    M_nm_in = nr_u * R_in
    M_nm_out = nr_dx * R_dx_out
    t_attn_nm = InterfaceTransform(
        regime="attn_out_norm_matched",
        M_in=M_nm_in.cpu(),
        M_out=M_nm_out.cpu(),
        alpha_in=nr_u,
        alpha_out=nr_dx,
        rel_res_in_a=relative_alignment_residual(Uh, Ud, M_nm_in),
        rel_res_out_a=relative_alignment_residual(DXd, DXh, M_nm_out),
    )

    return LayerPairAlignment(
        dst_layer=int(dst_layer),
        src_layer=int(src_layer),
        transforms={
            "raw_unaligned": t_raw,
            "ortho_residual": t_ortho_res,
            "ortho_interface": t_ortho_if,
            "similarity_interface": t_sim_if,
            "ridge_upper_bound": t_ridge,
            "attn_out_ortho": t_attn_ortho,
            "attn_out_norm_matched": t_attn_nm,
        },
        det_R_res=det_res,
        det_R_in=det_in,
        det_R_out=det_out,
        det_R_dx_out=det_dx_out,
        alpha_in=alpha_in,
        alpha_out=alpha_out,
        alpha_dx_out=alpha_dx_out,
        norm_ratio_U_donor_over_host=nr_u,
        norm_ratio_X_host_over_donor=nr_x,
        norm_ratio_DX_host_over_donor=nr_dx,
    )


def evaluate_alignment_residuals_on_acts(
    alignments: Sequence[LayerPairAlignment],
    acts_host: LayerActivations,
    acts_donor: LayerActivations,
    *,
    compute_device: torch.device | str = "cpu",
) -> dict[str, dict[str, Any]]:
    """Evaluate relative residuals ||A M - B||_F / ||B||_F per layer on a given activation set."""
    dev = torch.device(compute_device)
    out: dict[str, dict[str, Any]] = {reg: {"per_layer": []} for reg in ALIGNMENT_REGIMES}
    for al in alignments:
        dl, sl = al.dst_layer, al.src_layer
        Xh = acts_host.pre_block_X[dl].to(device=dev, dtype=torch.float64)
        Uh = acts_host.post_ln1_U[dl].to(device=dev, dtype=torch.float64)
        DXh = acts_host.attn_out_DX[dl].to(device=dev, dtype=torch.float64)
        Xd = acts_donor.pre_block_X[sl].to(device=dev, dtype=torch.float64)
        Ud = acts_donor.post_ln1_U[sl].to(device=dev, dtype=torch.float64)
        DXd = acts_donor.attn_out_DX[sl].to(device=dev, dtype=torch.float64)
        for reg in ALIGNMENT_REGIMES:
            tr = al.transforms[reg]
            r_in = relative_alignment_residual(Uh, Ud, tr.M_in)
            r_out_x = relative_alignment_residual(Xd, Xh, tr.M_out)
            r_out_dx = relative_alignment_residual(DXd, DXh, tr.M_out)
            out[reg]["per_layer"].append(
                {
                    "layer": dl,
                    "src_layer": sl,
                    "rel_res_in": round(r_in, 6),
                    "rel_res_out": round(
                        r_out_dx if reg.startswith("attn_out_") else r_out_x, 6
                    ),
                    "rel_res_out_X": round(r_out_x, 6),
                    "rel_res_out_DX": round(r_out_dx, 6),
                }
            )
    for reg in ALIGNMENT_REGIMES:
        rows = out[reg]["per_layer"]
        out[reg]["mean_rel_res_in"] = round(float(np.mean([r["rel_res_in"] for r in rows])), 6)
        out[reg]["mean_rel_res_out"] = round(float(np.mean([r["rel_res_out"] for r in rows])), 6)
        out[reg]["mean_rel_res_out_X"] = round(float(np.mean([r["rel_res_out_X"] for r in rows])), 6)
        out[reg]["mean_rel_res_out_DX"] = round(
            float(np.mean([r["rel_res_out_DX"] for r in rows])), 6
        )
    return out


@dataclass
class HungarianLayerMatch:
    """Within-layer 8x8 head similarity & Hungarian linear-sum assignment on Batch A."""

    layer: int
    regime: str
    perm_cos: list[int]  # host head h_t -> donor head perm_cos[h_t]
    perm_l2: list[int]  # host head h_t -> donor head perm_l2[h_t]
    cos_matrix: list[list[float]]
    neg_l2_matrix: list[list[float]]
    mean_matched_cos: float
    mean_same_index_cos: float
    identity_match_count: int
    cos_l2_agreement_count: int


@torch.no_grad()
def compute_hungarian_head_matching(
    host_model: TinyGPT,
    donor_model: TinyGPT,
    acts_host_a: LayerActivations,
    acts_donor_a: LayerActivations,
    layer_idx: int,
    M_out: torch.Tensor,
    *,
    regime: str,
    compute_device: torch.device | str = "cpu",
) -> HungarianLayerMatch:
    """Compute exact 8x8 cosine & negative-L2 matrices between host Delta X_{l,h_t}^H
    and aligned donor Delta X_{l,h_d}^D M_out on Batch A, and solve Hungarian assignment.
    """
    dev = torch.device(compute_device)
    cfg = host_model.config
    n_head = int(cfg.n_head)
    d_head = int(cfg.d_head)

    # Extract per-head W_O: PyTorch o_proj.weight is (d_model, n_head * d_head)
    w_o_h = host_model.blocks[layer_idx].attn.o_proj.weight.detach().to(device=dev, dtype=torch.float64)
    w_o_d = donor_model.blocks[layer_idx].attn.o_proj.weight.detach().to(device=dev, dtype=torch.float64)
    M_out_64 = M_out.detach().to(device=dev, dtype=torch.float64)

    # Aligned donor W_O_eff^T = W_{O,d}^T @ M_out, shape (n_head, d_head, d_model)
    wo_h_heads = w_o_h.view(cfg.d_model, n_head, d_head).permute(1, 2, 0).contiguous()  # (H, dh, D)
    wo_d_heads = w_o_d.view(cfg.d_model, n_head, d_head).permute(1, 2, 0).contiguous()  # (H, dh, D)
    wo_d_aligned = torch.matmul(wo_d_heads, M_out_64)  # (H, dh, D)

    # Compute exact per-head residual increments Delta X_{l,h} = Y_{l,h} @ W_{O,h}^T in chunks
    # to avoid peak memory spikes while staying strictly in float64.
    Yh = acts_host_a.pre_o_proj_Y[layer_idx]  # (N, H, dh) on CPU
    Yd = acts_donor_a.pre_o_proj_Y[layer_idx]  # (N, H, dh) on CPU
    N = Yh.shape[0]
    chunk_size = 2048

    dots = torch.zeros((n_head, n_head), dtype=torch.float64, device=dev)
    norm_sq_h = torch.zeros(n_head, dtype=torch.float64, device=dev)
    norm_sq_d = torch.zeros(n_head, dtype=torch.float64, device=dev)

    for s0 in range(0, N, chunk_size):
        s1 = min(N, s0 + chunk_size)
        yh_c = Yh[s0:s1].to(device=dev, dtype=torch.float64)  # (C, H, dh)
        yd_c = Yd[s0:s1].to(device=dev, dtype=torch.float64)  # (C, H, dh)
        # dx_h: (H, C, D)
        dx_h = torch.einsum("nhd,hdk->hnk", yh_c, wo_h_heads)
        dx_d = torch.einsum("nhd,hdk->hnk", yd_c, wo_d_aligned)
        norm_sq_h += (dx_h * dx_h).sum(dim=(1, 2))
        norm_sq_d += (dx_d * dx_d).sum(dim=(1, 2))
        dots += torch.einsum("hnk,mnk->hm", dx_h, dx_d)

    norm_h = torch.sqrt(norm_sq_h.clamp_min(1e-30))
    norm_d = torch.sqrt(norm_sq_d.clamp_min(1e-30))
    cos_mat = dots / (norm_h.unsqueeze(1) * norm_d.unsqueeze(0))
    l2_sq = (norm_sq_h.unsqueeze(1) + norm_sq_d.unsqueeze(0) - 2.0 * dots).clamp_min(0.0)
    neg_l2_mat = -torch.sqrt(l2_sq)

    cos_np = cos_mat.cpu().numpy()
    neg_l2_np = neg_l2_mat.cpu().numpy()

    row_c, col_c = linear_sum_assignment(-cos_np)
    perm_cos = [0] * n_head
    for r, c in zip(row_c, col_c, strict=True):
        perm_cos[int(r)] = int(c)

    row_l, col_l = linear_sum_assignment(-neg_l2_np)
    perm_l2 = [0] * n_head
    for r, c in zip(row_l, col_l, strict=True):
        perm_l2[int(r)] = int(c)

    matched_cos = [float(cos_np[h, perm_cos[h]]) for h in range(n_head)]
    same_cos = [float(cos_np[h, h]) for h in range(n_head)]

    return HungarianLayerMatch(
        layer=int(layer_idx),
        regime=regime,
        perm_cos=perm_cos,
        perm_l2=perm_l2,
        cos_matrix=[[round(float(v), 5) for v in row] for row in cos_np],
        neg_l2_matrix=[[round(float(v), 4) for v in row] for row in neg_l2_np],
        mean_matched_cos=round(float(np.mean(matched_cos)), 5),
        mean_same_index_cos=round(float(np.mean(same_cos)), 5),
        identity_match_count=int(sum(1 for h in range(n_head) if perm_cos[h] == h)),
        cos_l2_agreement_count=int(sum(1 for h in range(n_head) if perm_cos[h] == perm_l2[h])),
    )


def build_wrong_derangement(perm: Sequence[int]) -> list[int]:
    """Build a deterministic derangement avoiding BOTH identity (h) and optimal perm[h]."""
    n = len(perm)
    for shift in range(1, n):
        cand = [(int(perm[h]) + shift) % n for h in range(n)]
        if all(cand[h] != h and cand[h] != int(perm[h]) for h in range(n)):
            return cand

    # Guaranteed fallback via deterministic backtracking (for n=8 always exists)
    used = [False] * n
    out = [-1] * n

    def _bt(idx: int) -> bool:
        if idx == n:
            return True
        for val in range(n):
            if not used[val] and val != idx and val != int(perm[idx]):
                used[val] = True
                out[idx] = val
                if _bt(idx + 1):
                    return True
                used[val] = False
                out[idx] = -1
        return False

    if not _bt(0):
        raise RuntimeError(f"Could not build derangement for perm={list(perm)}")
    return out


# ---------------------------------------------------------------------------
# Aligned Weight Folding & Bit-Exact Reversible Transplant
# ---------------------------------------------------------------------------


@torch.no_grad()
def fold_aligned_head_weights(
    src_attn: Any,
    src_head_idx: int,
    M_in: torch.Tensor,
    M_out: torch.Tensor,
    *,
    d_head: int,
) -> dict[str, torch.Tensor]:
    """Fold M_in (U_H M_in ~= U_D) and M_out (X_D M_out ~= X_H) into donor head weights in float64.

    PyTorch nn.Linear shapes for head h:
      W_Q, W_K, W_V: [d_head, d_model] -> W_aligned = W_donor @ M_in^T
      W_O:           [d_model, d_head] -> W_O_aligned = M_out^T @ W_O_donor
    """
    sl = slice(src_head_idx * d_head, (src_head_idx + 1) * d_head)
    M_in_64 = M_in.detach().to(device="cpu", dtype=torch.float64)
    M_out_64 = M_out.detach().to(device="cpu", dtype=torch.float64)
    folded: dict[str, torch.Tensor] = {}
    for name in ("q_proj", "k_proj", "v_proj"):
        lin = getattr(src_attn, name)
        w = lin.weight[sl, :].detach().to(device="cpu", dtype=torch.float64)
        folded[f"{name}.weight"] = w @ M_in_64.T
        if lin.bias is not None:
            folded[f"{name}.bias"] = lin.bias[sl].detach().to(device="cpu", dtype=torch.float64)
    w_o = src_attn.o_proj.weight[:, sl].detach().to(device="cpu", dtype=torch.float64)
    folded["o_proj.weight"] = M_out_64.T @ w_o
    return folded


@torch.no_grad()
def swap_aligned_heads_(
    host_model: TinyGPT,
    donor_model: TinyGPT,
    mapping: Sequence[tuple[tuple[int, int], tuple[int, int]]],
    transforms_by_layer_pair: dict[tuple[int, int], InterfaceTransform],
) -> list[tuple[int, int, dict[str, torch.Tensor]]]:
    """Transplant donor head (src_l, src_h) -> host slot (dst_l, dst_h) with folded alignment.

    Returns exact backups for bit-exact restoration via ``restore_head_subset_(host_model, backups)``.
    Never alters weight tying between ``wte`` and ``lm_head``.
    """
    cfg = host_model.config
    d_head = int(cfg.d_head)
    backups: list[tuple[int, int, dict[str, torch.Tensor]]] = []
    seen_dst: set[tuple[int, int]] = set()

    for (dst_l, dst_h), (src_l, src_h) in mapping:
        dl, dh = int(dst_l), int(dst_h)
        sl, sh = int(src_l), int(src_h)
        if (dl, dh) in seen_dst:
            raise ValueError(f"Duplicate destination head slot {(dl, dh)}")
        seen_dst.add((dl, dh))

        tr = transforms_by_layer_pair[(dl, sl)]
        dst_attn = host_model.blocks[dl].attn
        src_attn = donor_model.blocks[sl].attn
        dst_slice = slice(dh * d_head, (dh + 1) * d_head)

        folded = fold_aligned_head_weights(src_attn, sh, tr.M_in, tr.M_out, d_head=d_head)
        bk: dict[str, torch.Tensor] = {}
        for name in ("q_proj", "k_proj", "v_proj"):
            dst_lin = getattr(dst_attn, name)
            bk[f"{name}.weight"] = dst_lin.weight[dst_slice, :].detach().clone()
            dst_lin.weight[dst_slice, :].copy_(
                folded[f"{name}.weight"].to(
                    device=dst_lin.weight.device, dtype=dst_lin.weight.dtype
                )
            )
            if dst_lin.bias is not None and f"{name}.bias" in folded:
                bk[f"{name}.bias"] = dst_lin.bias[dst_slice].detach().clone()
                dst_lin.bias[dst_slice].copy_(
                    folded[f"{name}.bias"].to(device=dst_lin.bias.device, dtype=dst_lin.bias.dtype)
                )
        bk["o_proj.weight"] = dst_attn.o_proj.weight[:, dst_slice].detach().clone()
        dst_attn.o_proj.weight[:, dst_slice].copy_(
            folded["o_proj.weight"].to(
                device=dst_attn.o_proj.weight.device, dtype=dst_attn.o_proj.weight.dtype
            )
        )
        backups.append((dl, dh, bk))
    return backups


# ---------------------------------------------------------------------------
# Deliverable 3C: Exact O(512)-Invariant Per-Head Noether Charges (float64)
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_tinygpt_noether_charges(
    model: TinyGPT,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute exact float64 per-head Noether charges for TinyGPT (routh-audit bridge).

    Row-vector convention matching ``routh-audit/metrics.py``:
      Q, K, V: (n_layer, n_head, d_model, d_head)
      O:       (n_layer, n_head, d_head, d_model)
      C_QK = Q^T Q - K^T K  in R^{64 x 64}
      c_p  = ||Q_{(p)}||_F^2 - ||K_{(p)}||_F^2  for p in 0..31 (pairing p, p + 32)
      C_VO = V^T V - O O^T  in R^{64 x 64}
    All three are analytically invariant under arbitrary external R_in, R_out in O(512).
    """
    cfg = model.config
    n_layer = int(cfg.n_layer)
    n_head = int(cfg.n_head)
    d_model = int(cfg.d_model)
    d_head = int(cfg.d_head)
    half = d_head // 2

    C_qk_all = torch.zeros((n_layer, n_head, d_head, d_head), dtype=torch.float64)
    c_p_all = torch.zeros((n_layer, n_head, half), dtype=torch.float64)
    C_vo_all = torch.zeros((n_layer, n_head, d_head, d_head), dtype=torch.float64)
    qk_frob = torch.zeros((n_layer, n_head), dtype=torch.float64)
    qk_norm_imb = torch.zeros((n_layer, n_head), dtype=torch.float64)
    cp_l2 = torch.zeros((n_layer, n_head), dtype=torch.float64)
    cp_norm_imb = torch.zeros((n_layer, n_head), dtype=torch.float64)
    vo_frob = torch.zeros((n_layer, n_head), dtype=torch.float64)
    vo_norm_imb = torch.zeros((n_layer, n_head), dtype=torch.float64)

    per_head_rows: list[dict[str, Any]] = []
    for li, blk in enumerate(model.blocks):
        attn = blk.attn
        w_q = attn.q_proj.weight.detach().to(device="cpu", dtype=torch.float64)
        w_k = attn.k_proj.weight.detach().to(device="cpu", dtype=torch.float64)
        w_v = attn.v_proj.weight.detach().to(device="cpu", dtype=torch.float64)
        w_o = attn.o_proj.weight.detach().to(device="cpu", dtype=torch.float64)

        Q = w_q.view(n_head, d_head, d_model).transpose(-1, -2).contiguous()  # (H, D, dh)
        K = w_k.view(n_head, d_head, d_model).transpose(-1, -2).contiguous()
        V = w_v.view(n_head, d_head, d_model).transpose(-1, -2).contiguous()
        O = w_o.view(d_model, n_head, d_head).permute(1, 2, 0).contiguous()  # (H, dh, D)

        C_qk = Q.transpose(-1, -2) @ Q - K.transpose(-1, -2) @ K
        frob_qk = torch.linalg.matrix_norm(C_qk, ord="fro")
        q_sq = Q.pow(2).sum(dim=(-2, -1))
        k_sq = K.pow(2).sum(dim=(-2, -1))
        imb_qk = frob_qk / (q_sq + k_sq + eps)

        q_sq_p = (Q[..., :half].pow(2) + Q[..., half:].pow(2)).sum(dim=-2)  # (H, half)
        k_sq_p = (K[..., :half].pow(2) + K[..., half:].pow(2)).sum(dim=-2)
        c_p = q_sq_p - k_sq_p
        l2_cp = torch.linalg.vector_norm(c_p, dim=-1)
        imb_cp = l2_cp / ((q_sq_p + k_sq_p).sum(dim=-1) + eps)

        C_vo = V.transpose(-1, -2) @ V - O @ O.transpose(-1, -2)
        frob_vo = torch.linalg.matrix_norm(C_vo, ord="fro")
        v_sq = V.pow(2).sum(dim=(-2, -1))
        o_sq = O.pow(2).sum(dim=(-2, -1))
        imb_vo = frob_vo / (v_sq + o_sq + eps)

        C_qk_all[li] = C_qk
        c_p_all[li] = c_p
        C_vo_all[li] = C_vo
        qk_frob[li] = frob_qk
        qk_norm_imb[li] = imb_qk
        cp_l2[li] = l2_cp
        cp_norm_imb[li] = imb_cp
        vo_frob[li] = frob_vo
        vo_norm_imb[li] = imb_vo

        for hi in range(n_head):
            per_head_rows.append(
                {
                    "unit": li * n_head + hi,
                    "label": f"L{li}H{hi}",
                    "layer": li,
                    "head": hi,
                    "c_qk_frob": float(frob_qk[hi].item()),
                    "c_qk_norm_imbalance": float(imb_qk[hi].item()),
                    "c_p_l2": float(l2_cp[hi].item()),
                    "c_p_norm_imbalance": float(imb_cp[hi].item()),
                    "c_vo_frob": float(frob_vo[hi].item()),
                    "c_vo_norm_imbalance": float(imb_vo[hi].item()),
                    "q_frob": float(math.sqrt(max(q_sq[hi].item(), 0.0))),
                    "k_frob": float(math.sqrt(max(k_sq[hi].item(), 0.0))),
                    "v_frob": float(math.sqrt(max(v_sq[hi].item(), 0.0))),
                    "o_frob": float(math.sqrt(max(o_sq[hi].item(), 0.0))),
                }
            )

    return {
        "C_qk": C_qk_all,
        "c_p": c_p_all,
        "C_vo": C_vo_all,
        "c_qk_frob": qk_frob,
        "c_qk_norm_imbalance": qk_norm_imb,
        "c_p_l2": cp_l2,
        "c_p_norm_imbalance": cp_norm_imb,
        "c_vo_frob": vo_frob,
        "c_vo_norm_imbalance": vo_norm_imb,
        "per_head": per_head_rows,
    }


@torch.no_grad()
def verify_noether_orthogonal_invariance(
    model: TinyGPT,
    R_in_by_layer: Sequence[torch.Tensor],
    R_out_by_layer: Sequence[torch.Tensor],
) -> dict[str, float]:
    """Apply R_in, R_out in O(d_model) directly in float64 to Q,K,V,O and measure max charge drift."""
    base = compute_tinygpt_noether_charges(model)
    cfg = model.config
    n_layer, n_head, d_model, d_head = cfg.n_layer, cfg.n_head, cfg.d_model, cfg.d_head
    half = d_head // 2

    max_qk_diff = 0.0
    max_cp_diff = 0.0
    max_vo_diff = 0.0
    max_qk_mat_diff = 0.0
    max_vo_mat_diff = 0.0

    for li, blk in enumerate(model.blocks):
        attn = blk.attn
        R_in = R_in_by_layer[li].detach().to(device="cpu", dtype=torch.float64)
        R_out = R_out_by_layer[li].detach().to(device="cpu", dtype=torch.float64)

        w_q = attn.q_proj.weight.detach().to(device="cpu", dtype=torch.float64) @ R_in.T
        w_k = attn.k_proj.weight.detach().to(device="cpu", dtype=torch.float64) @ R_in.T
        w_v = attn.v_proj.weight.detach().to(device="cpu", dtype=torch.float64) @ R_in.T
        w_o = R_out.T @ attn.o_proj.weight.detach().to(device="cpu", dtype=torch.float64)

        Q = w_q.view(n_head, d_head, d_model).transpose(-1, -2).contiguous()
        K = w_k.view(n_head, d_head, d_model).transpose(-1, -2).contiguous()
        V = w_v.view(n_head, d_head, d_model).transpose(-1, -2).contiguous()
        O = w_o.view(d_model, n_head, d_head).permute(1, 2, 0).contiguous()

        C_qk = Q.transpose(-1, -2) @ Q - K.transpose(-1, -2) @ K
        frob_qk = torch.linalg.matrix_norm(C_qk, ord="fro")
        q_sq_p = (Q[..., :half].pow(2) + Q[..., half:].pow(2)).sum(dim=-2)
        k_sq_p = (K[..., :half].pow(2) + K[..., half:].pow(2)).sum(dim=-2)
        c_p = q_sq_p - k_sq_p
        l2_cp = torch.linalg.vector_norm(c_p, dim=-1)
        C_vo = V.transpose(-1, -2) @ V - O @ O.transpose(-1, -2)
        frob_vo = torch.linalg.matrix_norm(C_vo, ord="fro")

        max_qk_diff = max(max_qk_diff, float((frob_qk - base["c_qk_frob"][li]).abs().max().item()))
        max_cp_diff = max(max_cp_diff, float((l2_cp - base["c_p_l2"][li]).abs().max().item()))
        max_vo_diff = max(max_vo_diff, float((frob_vo - base["c_vo_frob"][li]).abs().max().item()))
        max_qk_mat_diff = max(max_qk_mat_diff, float((C_qk - base["C_qk"][li]).abs().max().item()))
        max_vo_mat_diff = max(max_vo_mat_diff, float((C_vo - base["C_vo"][li]).abs().max().item()))

    return {
        "max_abs_c_qk_frob_drift": max_qk_diff,
        "max_abs_c_p_l2_drift": max_cp_diff,
        "max_abs_c_vo_frob_drift": max_vo_diff,
        "max_abs_C_qk_matrix_drift": max_qk_mat_diff,
        "max_abs_C_vo_matrix_drift": max_vo_mat_diff,
    }


# ---------------------------------------------------------------------------
# Deliverable 3A: Linear Weight-Interpolation Barriers
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_linear_interpolation_barrier(
    model_a: TinyGPT,
    model_b: TinyGPT,
    *,
    mode: str,
    lambdas: Sequence[float],
    prose_batch_b: ProseBatch,
    induction_batch_b: InductionBatch,
    code_batch_b: ProseBatch | None = None,
) -> dict[str, Any]:
    """Evaluate straight-line weight interpolation theta(lam) = (1-lam)*theta_A + lam*theta_B.

    Modes:
      - ``whole_model``: interpolates every floating-point parameter (preserving wte/lm_head tying).
      - ``wte_tied_plus_l0_attn``: interpolates ONLY ``wte.weight`` (tied with ``lm_head.weight``)
        and ``blocks.0.attn.{q,k,v,o}_proj.weight`` inside Model A's body.
    """
    if mode not in ("whole_model", "wte_tied_plus_l0_attn"):
        raise ValueError(f"Unknown interpolation mode {mode!r}")

    device = next(model_a.parameters()).device
    dtype = next(model_a.parameters()).dtype
    sd_a = {k: v.detach().to(device=device, dtype=torch.float32) for k, v in model_a.state_dict().items()}
    sd_b = {k: v.detach().to(device=device, dtype=torch.float32) for k, v in model_b.state_dict().items()}

    l0_keys = {
        "wte.weight",
        "lm_head.weight",
        "blocks.0.attn.q_proj.weight",
        "blocks.0.attn.k_proj.weight",
        "blocks.0.attn.v_proj.weight",
        "blocks.0.attn.o_proj.weight",
    }

    interp_model = TinyGPT(copy.deepcopy(model_a.config)).to(device=device, dtype=dtype)
    interp_model.eval()

    def _eval_batch_ce_acc_prose(m: TinyGPT, batch: ProseBatch) -> dict[str, float]:
        x = batch.input_ids.to(device=device)
        tgt = x[:, 1:].contiguous()
        h = m.forward_hidden(x)[:, :-1, :]
        bsz = h.shape[0]
        total_nll = 0.0
        total_acc = 0.0
        total_tok = float(tgt.numel())
        for b0 in range(0, bsz, 8):
            b1 = min(bsz, b0 + 8)
            logits = m.lm_head(h[b0:b1]).float()
            lp = F.log_softmax(logits, dim=-1)
            nll = -lp.gather(-1, tgt[b0:b1].unsqueeze(-1)).squeeze(-1)
            total_nll += float(nll.sum().item())
            preds = logits.argmax(dim=-1)
            total_acc += float((preds == tgt[b0:b1]).to(torch.float32).sum().item())
        ce = total_nll / total_tok
        return {
            "ce_loss": round(ce, 5),
            "ppl": round(float(math.exp(min(ce, 30.0))), 4),
            "exact_accuracy": round(total_acc / total_tok, 5),
        }

    def _eval_batch_ce_acc_ind(m: TinyGPT, batch: InductionBatch) -> dict[str, float]:
        x = batch.input_ids.to(device=device)
        half = batch.half_len
        logit_slice = slice(half + 1, 2 * half)
        tgt = x[:, half + 2 : 2 * half + 1]
        h = m.forward_hidden(x)[:, logit_slice, :]
        logits = m.lm_head(h).float()
        lp = F.log_softmax(logits, dim=-1)
        target_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        ce = -float(target_lp.mean().item())
        preds = logits.argmax(dim=-1)
        acc = float((preds == tgt).to(torch.float32).mean().item())
        return {
            "ce_loss": round(ce, 5),
            "ppl": round(float(math.exp(min(ce, 30.0))), 4),
            "exact_accuracy": round(acc, 5),
        }

    tasks = ["prose", "induction"] + (["code"] if code_batch_b is not None else [])
    curves: dict[str, list[dict[str, Any]]] = {t: [] for t in tasks}

    for lam in lambdas:
        lam_f = float(lam)
        new_sd: dict[str, torch.Tensor] = {}
        for k, va in sd_a.items():
            if not torch.is_floating_point(va):
                new_sd[k] = va.clone()
            elif mode == "whole_model" or k in l0_keys:
                new_sd[k] = ((1.0 - lam_f) * va + lam_f * sd_b[k]).to(dtype=dtype)
            else:
                new_sd[k] = va.to(dtype=dtype)
        interp_model.load_state_dict(new_sd)
        if interp_model.config.tie_weights:
            interp_model.lm_head.weight = interp_model.wte.weight

        curves["prose"].append({"lambda": lam_f, **_eval_batch_ce_acc_prose(interp_model, prose_batch_b)})
        curves["induction"].append(
            {"lambda": lam_f, **_eval_batch_ce_acc_ind(interp_model, induction_batch_b)}
        )
        if code_batch_b is not None:
            curves["code"].append({"lambda": lam_f, **_eval_batch_ce_acc_prose(interp_model, code_batch_b)})

    del interp_model
    summary: dict[str, Any] = {"mode": mode, "lambdas": [float(x) for x in lambdas], "tasks": {}}
    for t in tasks:
        pts = curves[t]
        by_lam = {p["lambda"]: p for p in pts}
        ce0 = by_lam[0.0]["ce_loss"]
        ce1 = by_lam[1.0]["ce_loss"]
        mid_barrier = by_lam[0.5]["ce_loss"] - 0.5 * (ce0 + ce1) if 0.5 in by_lam else None
        max_barrier = max(
            p["ce_loss"] - ((1.0 - p["lambda"]) * ce0 + p["lambda"] * ce1)
            for p in pts
            if 0.0 < p["lambda"] < 1.0
        )
        summary["tasks"][t] = {
            "ce_lambda_0": ce0,
            "ce_lambda_1": ce1,
            "midpoint_barrier_nats": round(float(mid_barrier), 5) if mid_barrier is not None else None,
            "max_barrier_nats": round(float(max_barrier), 5),
            "curve": pts,
        }
    return summary


# ---------------------------------------------------------------------------
# Strict Batch A / Batch B Split Builder & Disjointness Guard
# ---------------------------------------------------------------------------


def verify_batch_a_b_disjointness(
    *,
    prose_a: torch.Tensor,
    prose_b: torch.Tensor,
    prose_cal: torch.Tensor,
    code_a: torch.Tensor,
    code_b: torch.Tensor,
    induction_a: torch.Tensor,
    induction_b: torch.Tensor,
) -> dict[str, Any]:
    """Assert zero sequence overlap between ALL Batch A calibration inputs and ALL Batch B targets."""
    assert_zero_sequence_overlap(
        {
            "prose_cal": prose_cal,
            "prose_batch_a": prose_a,
            "prose_batch_b": prose_b,
        }
    )
    assert_zero_sequence_overlap(
        {
            "code_batch_a": code_a,
            "code_batch_b": code_b,
        }
    )
    assert_zero_sequence_overlap(
        {
            "induction_batch_a": induction_a,
            "induction_batch_b": induction_b,
        }
    )
    # Also check cross-domain disjointness for equal-length sequences (Prose vs Code, both T=128)
    assert_zero_sequence_overlap(
        {
            "prose_batch_a": prose_a,
            "prose_batch_b": prose_b,
            "code_batch_a": code_a,
            "code_batch_b": code_b,
        }
    )
    tok_a = int(prose_a.numel() + code_a.numel() + induction_a.numel())
    tok_b = int(prose_b.numel() + code_b.numel() + induction_b.numel())
    return {
        "prose_a_shape": list(prose_a.shape),
        "code_a_shape": list(code_a.shape),
        "induction_a_shape": list(induction_a.shape),
        "total_batch_a_tokens": tok_a,
        "prose_b_shape": list(prose_b.shape),
        "code_b_shape": list(code_b.shape),
        "induction_b_shape": list(induction_b.shape),
        "total_batch_b_tokens": tok_b,
        "zero_overlap_verified": True,
    }


# ---------------------------------------------------------------------------
# Metric Packing & Pair Evaluation Orchestration
# ---------------------------------------------------------------------------


def _pack_eval_metrics(
    sc: MaskScore,
    intact_sc: MaskScore,
    cal: CalibrationStats,
) -> dict[str, Any]:
    ret = float(cal.normalize(sc.score))
    return {
        "ce_loss": round(float(sc.metrics["ce_loss"]), 5),
        "delta_nats": round(float(sc.metrics["ce_loss"] - intact_sc.metrics["ce_loss"]), 5),
        "ppl": round(float(sc.metrics["ppl"]), 4),
        "kld": round(float(sc.metrics["kld"]), 5),
        "exact_accuracy": round(float(sc.metrics["accuracy"]), 5),
        "top1_agreement": round(float(sc.metrics["top1_agreement"]), 5),
        "retention_b": round(ret, 5),
        "logit_margin": round(float(sc.metrics["logit_margin"]), 5),
    }


def _build_pair_context(
    host_model: TinyGPT,
    donor_model: TinyGPT,
    *,
    batch_a_seqs: Sequence[torch.Tensor],
    batch_b_seqs: Sequence[torch.Tensor],
    compute_device: torch.device,
    ridge_lambda: float = 1e-3,
    extra_layer_pairs: Sequence[tuple[int, int]] = (),
) -> dict[str, Any]:
    """Capture Batch A activations, fit all 5 alignment regimes & Hungarian perms, and score Batch B residuals."""
    n_layer = int(host_model.config.n_layer)
    acts_h_a = collect_model_layer_activations(host_model, batch_a_seqs)
    acts_d_a = collect_model_layer_activations(donor_model, batch_a_seqs)

    # Fit same-layer alignments (l, l) for l=0..7 strictly on Batch A
    same_layer_alignments: list[LayerPairAlignment] = []
    transforms_by_regime: dict[str, dict[tuple[int, int], InterfaceTransform]] = {
        reg: {} for reg in ALIGNMENT_REGIMES
    }
    for li in range(n_layer):
        al = fit_layer_pair_alignment(
            acts_h_a.pre_block_X[li],
            acts_h_a.post_ln1_U[li],
            acts_d_a.pre_block_X[li],
            acts_d_a.post_ln1_U[li],
            DX_host=acts_h_a.attn_out_DX[li],
            DX_donor=acts_d_a.attn_out_DX[li],
            dst_layer=li,
            src_layer=li,
            ridge_lambda=ridge_lambda,
            compute_device=compute_device,
        )
        same_layer_alignments.append(al)
        for reg in ALIGNMENT_REGIMES:
            transforms_by_regime[reg][(li, li)] = al.transforms[reg]

    # Fit any needed cross-layer alignments (dst_l, src_l) strictly on Batch A
    for dl, sl in sorted(set(extra_layer_pairs)):
        if (dl, sl) in transforms_by_regime["raw_unaligned"]:
            continue
        al_x = fit_layer_pair_alignment(
            acts_h_a.pre_block_X[dl],
            acts_h_a.post_ln1_U[dl],
            acts_d_a.pre_block_X[sl],
            acts_d_a.post_ln1_U[sl],
            DX_host=acts_h_a.attn_out_DX[dl],
            DX_donor=acts_d_a.attn_out_DX[sl],
            dst_layer=dl,
            src_layer=sl,
            ridge_lambda=ridge_lambda,
            compute_device=compute_device,
        )
        for reg in ALIGNMENT_REGIMES:
            transforms_by_regime[reg][(dl, sl)] = al_x.transforms[reg]

    # Hungarian head matching strictly on Batch A for every layer & every alignment regime
    hungarian_by_regime: dict[str, list[HungarianLayerMatch]] = {reg: [] for reg in ALIGNMENT_REGIMES}
    for reg in ALIGNMENT_REGIMES:
        for li in range(n_layer):
            tr = transforms_by_regime[reg][(li, li)]
            hm = compute_hungarian_head_matching(
                host_model,
                donor_model,
                acts_h_a,
                acts_d_a,
                li,
                tr.M_out,
                regime=reg,
                compute_device=compute_device,
            )
            hungarian_by_regime[reg].append(hm)

    # Evaluate alignment residuals on Batch A (in-sample) and held-out Batch B (out-of-sample)
    acts_h_b = collect_model_layer_activations(host_model, batch_b_seqs)
    acts_d_b = collect_model_layer_activations(donor_model, batch_b_seqs)
    res_a = evaluate_alignment_residuals_on_acts(
        same_layer_alignments, acts_h_a, acts_d_a, compute_device=compute_device
    )
    res_b = evaluate_alignment_residuals_on_acts(
        same_layer_alignments, acts_h_b, acts_d_b, compute_device=compute_device
    )

    layer_geom = [
        {
            "layer": al.dst_layer,
            "alpha_in": round(al.alpha_in, 5),
            "alpha_out": round(al.alpha_out, 5),
            "alpha_dx_out": round(al.alpha_dx_out, 5),
            "det_R_res": round(al.det_R_res, 1),
            "det_R_in": round(al.det_R_in, 1),
            "det_R_out": round(al.det_R_out, 1),
            "det_R_dx_out": round(al.det_R_dx_out, 1),
            "norm_ratio_U_donor_over_host": round(al.norm_ratio_U_donor_over_host, 5),
            "norm_ratio_X_host_over_donor": round(al.norm_ratio_X_host_over_donor, 5),
            "norm_ratio_DX_host_over_donor": round(al.norm_ratio_DX_host_over_donor, 5),
        }
        for al in same_layer_alignments
    ]

    hungarian_summary: dict[str, Any] = {}
    for reg in ALIGNMENT_REGIMES:
        hms = hungarian_by_regime[reg]
        hungarian_summary[reg] = {
            "total_identity_matches_out_of_64": int(sum(h.identity_match_count for h in hms)),
            "mean_matched_cos": round(float(np.mean([h.mean_matched_cos for h in hms])), 5),
            "mean_same_index_cos": round(float(np.mean([h.mean_same_index_cos for h in hms])), 5),
            "total_cos_l2_agreement_out_of_64": int(sum(h.cos_l2_agreement_count for h in hms)),
            "per_layer": [
                {
                    "layer": h.layer,
                    "perm_cos": h.perm_cos,
                    "perm_l2": h.perm_l2,
                    "mean_matched_cos": h.mean_matched_cos,
                    "mean_same_index_cos": h.mean_same_index_cos,
                    "identity_match_count": h.identity_match_count,
                }
                for h in hms
            ],
        }

    del acts_h_a, acts_d_a, acts_h_b, acts_d_b
    return {
        "same_layer_alignments": same_layer_alignments,
        "transforms_by_regime": transforms_by_regime,
        "hungarian_by_regime": hungarian_by_regime,
        "diagnostics": {
            "batch_a_tokens": int(sum(int(b.numel()) for b in batch_a_seqs)),
            "batch_b_tokens": int(sum(int(b.numel()) for b in batch_b_seqs)),
            "layer_geometry": layer_geom,
            "residuals_batch_a": res_a,
            "residuals_batch_b": res_b,
            "hungarian": hungarian_summary,
        },
    }


def _select_donor_nonessential_in_layer(
    donor_solo_map: dict[str, Any],
    layer_idx: int,
    *,
    count: int = 1,
    exclude_heads: set[int] | None = None,
) -> list[int]:
    """Select donor's lowest-impact (smallest raw_drop_b) non-essential heads in ``layer_idx``."""
    excl = set(exclude_heads or set())
    rows = [
        r
        for r in donor_solo_map["all_heads"]
        if int(r["layer"]) == int(layer_idx) and int(r["head"]) not in excl
    ]
    rows.sort(key=lambda r: (bool(r["is_essential_single_bar"]), float(r["raw_drop_b"]), int(r["head"])))
    if len(rows) < count:
        # Relax exclusion if a layer has many essential heads
        rows = [r for r in donor_solo_map["all_heads"] if int(r["layer"]) == int(layer_idx)]
        rows.sort(key=lambda r: (bool(r["is_essential_single_bar"]), float(r["raw_drop_b"]), int(r["head"])))
    return [int(r["head"]) for r in rows[:count]]


def evaluate_pair_procrustes_battery(
    host_model: TinyGPT,
    donor_model: TinyGPT,
    *,
    host_name: str,
    donor_name: str,
    host_maps: dict[str, Any],
    donor_maps: dict[str, Any],
    host_noise_sds: dict[str, float],
    tasks: Sequence[str],
    prose_cal_batches: list[torch.Tensor],
    code_cal_batches: list[torch.Tensor] | None,
    prose_batch_b: ProseBatch,
    induction_batch_b: InductionBatch,
    code_batch_b: ProseBatch | None,
    batch_a_seqs: Sequence[torch.Tensor],
    batch_b_seqs: Sequence[torch.Tensor],
    compute_device: torch.device,
    include_per_layer_all8: bool = False,
    include_role_matched_cross_window: bool = False,
    include_negative_controls: bool = False,
    include_per_head_64_for_noether: bool = False,
) -> dict[str, Any]:
    """Run full 5-regime Procrustes & Hungarian transplant battery on a (host, donor) pair."""
    n_layer = int(host_model.config.n_layer)
    n_head = int(host_model.config.n_head)

    # Pre-identify any cross-layer mappings needed for role-matched conditions
    extra_layer_pairs: list[tuple[int, int]] = []
    host_p_top = host_maps["prose"]["solo_single_bar"]["top20_by_raw_drop"]
    donor_p_top = donor_maps["prose"]["solo_single_bar"]["top20_by_raw_drop"]
    host_p1 = (int(host_p_top[0]["layer"]), int(host_p_top[0]["head"]))
    donor_p1 = (int(donor_p_top[0]["layer"]), int(donor_p_top[0]["head"]))
    donor_p2 = (int(donor_p_top[1]["layer"]), int(donor_p_top[1]["head"]))

    donor_l0_p = [
        r for r in donor_maps["prose"]["solo_single_bar"]["all_heads"] if int(r["layer"]) == 0
    ]
    donor_l0_p.sort(key=lambda r: -float(r["raw_drop_b"]))
    donor_p1_l0 = (0, int(donor_l0_p[0]["head"]))

    ind_role_map: list[tuple[tuple[int, int], tuple[int, int]]] = []
    if include_role_matched_cross_window:
        if host_p1[0] != donor_p1[0]:
            extra_layer_pairs.append((host_p1[0], donor_p1[0]))
        if host_p1[0] != donor_p2[0]:
            extra_layer_pairs.append((host_p1[0], donor_p2[0]))
        if host_p1[0] != donor_p1_l0[0]:
            extra_layer_pairs.append((host_p1[0], donor_p1_l0[0]))
        h_ind_ess = [int(u) for u in host_maps["induction"]["solo_single_bar"]["essential_units"]]
        d_ind_top = [
            int(r["unit"]) for r in donor_maps["induction"]["solo_single_bar"]["top20_by_raw_drop"]
        ]
        if h_ind_ess and len(d_ind_top) >= len(h_ind_ess):
            for hu, du in zip(h_ind_ess, d_ind_top[: len(h_ind_ess)], strict=True):
                dl, dh = hu // n_head, hu % n_head
                sl, sh = du // n_head, du % n_head
                ind_role_map.append(((dl, dh), (sl, sh)))
                if dl != sl:
                    extra_layer_pairs.append((dl, sl))

    ctx = _build_pair_context(
        host_model,
        donor_model,
        batch_a_seqs=batch_a_seqs,
        batch_b_seqs=batch_b_seqs,
        compute_device=compute_device,
        extra_layer_pairs=extra_layer_pairs,
    )
    transforms_by_regime = ctx["transforms_by_regime"]
    hungarian_by_regime = ctx["hungarian_by_regime"]

    out: dict[str, Any] = {
        "host_name": host_name,
        "donor_name": donor_name,
        "host_prose_rank1": f"L{host_p1[0]}H{host_p1[1]}",
        "donor_prose_rank1": f"L{donor_p1[0]}H{donor_p1[1]}",
        "donor_prose_rank2": f"L{donor_p2[0]}H{donor_p2[1]}",
        "donor_prose_l0_rank1": f"L{donor_p1_l0[0]}H{donor_p1_l0[1]}",
        "alignment_diagnostics": ctx["diagnostics"],
        "tasks": {},
    }

    def _run_for_task(tname: str, ev: MaskEvaluator) -> dict[str, Any]:
        all_on = ev.all_on_mask()
        intact_sc = ev.evaluate(all_on)
        floor_sc = ev.evaluate(ev.all_off_mask())
        cal = CalibrationStats(
            intact_score=intact_sc.score,
            floor_score=floor_sc.score,
            noise_sd=host_noise_sds[tname],
        )
        topo = ev.topology
        host_ess_units = [int(u) for u in host_maps[tname]["solo_single_bar"]["essential_units"]]
        host_ess_lh = [topo.to_layer_unit(u) for u in host_ess_units]

        # Mean-ablation baselines on host
        baselines: dict[str, Any] = {
            "intact": _pack_eval_metrics(intact_sc, intact_sc, cal),
            "all_off_floor": _pack_eval_metrics(floor_sc, intact_sc, cal),
        }
        # Mean-ablate host Prose rank-1 slot
        m_abl_p1 = all_on.copy()
        m_abl_p1[topo.to_flat_index(host_p1[0], host_p1[1])] = 0
        baselines["mean_ablate_host_prose_rank1"] = {
            "seat": f"L{host_p1[0]}H{host_p1[1]}",
            **_pack_eval_metrics(ev.evaluate(m_abl_p1), intact_sc, cal),
        }
        if host_ess_units:
            m_abl_ess = all_on.copy()
            m_abl_ess[host_ess_units] = 0
            baselines["mean_ablate_simEss"] = {
                "seats": [topo.label(u) for u in host_ess_units],
                **_pack_eval_metrics(ev.evaluate(m_abl_ess), intact_sc, cal),
            }

        def _eval_mapping(
            mapping: Sequence[tuple[tuple[int, int], tuple[int, int]]],
            reg: str,
        ) -> dict[str, Any]:
            bks = swap_aligned_heads_(host_model, donor_model, mapping, transforms_by_regime[reg])
            try:
                sc = ev.evaluate(all_on)
            finally:
                restore_head_subset_(host_model, bks)
            return _pack_eval_metrics(sc, intact_sc, cal)

        regimes_out: dict[str, Any] = {}
        all64_same = [((li, hi), (li, hi)) for li in range(n_layer) for hi in range(n_head)]

        for reg in ALIGNMENT_REGIMES:
            hms = hungarian_by_regime[reg]
            conds: dict[str, Any] = {}

            # 1. simEss (same-index & Hungarian-matched)
            if host_ess_lh:
                same_map = [(lh, lh) for lh in host_ess_lh]
                hung_map = [(lh, (lh[0], hms[lh[0]].perm_cos[lh[1]])) for lh in host_ess_lh]
                conds["simEss_same_index"] = {
                    "count": len(same_map),
                    "mapping": [f"L{sl}H{sh}->L{dl}H{dh}" for (dl, dh), (sl, sh) in same_map],
                    **_eval_mapping(same_map, reg),
                }
                conds["simEss_hungarian"] = {
                    "count": len(hung_map),
                    "mapping": [f"L{sl}H{sh}->L{dl}H{dh}" for (dl, dh), (sl, sh) in hung_map],
                    **_eval_mapping(hung_map, reg),
                }
            else:
                # For threshold-empty cases (e.g. seed=303 Prose), evaluate top-2 backup pair
                top2_u = [
                    int(r["unit"])
                    for r in host_maps[tname]["solo_single_bar"]["top20_by_raw_drop"][:2]
                ]
                top2_lh = [topo.to_layer_unit(u) for u in top2_u]
                same_map = [(lh, lh) for lh in top2_lh]
                hung_map = [(lh, (lh[0], hms[lh[0]].perm_cos[lh[1]])) for lh in top2_lh]
                conds["simEss_same_index"] = {"count": 0, "note": "empty_essential_set"}
                conds["simEss_hungarian"] = {"count": 0, "note": "empty_essential_set"}
                conds["top2_backup_same_index"] = {
                    "count": len(same_map),
                    "mapping": [f"L{sl}H{sh}->L{dl}H{dh}" for (dl, dh), (sl, sh) in same_map],
                    **_eval_mapping(same_map, reg),
                }
                conds["top2_backup_hungarian"] = {
                    "count": len(hung_map),
                    "mapping": [f"L{sl}H{sh}->L{dl}H{dh}" for (dl, dh), (sl, sh) in hung_map],
                    **_eval_mapping(hung_map, reg),
                }

            # 2. Same-seat & Hungarian-matched host Prose rank-1 anchor
            conds["same_seat_prose_rank1"] = {
                "mapping": [f"L{host_p1[0]}H{host_p1[1]}->L{host_p1[0]}H{host_p1[1]}"],
                **_eval_mapping([(host_p1, host_p1)], reg),
            }
            hp1_hung_src = (host_p1[0], hms[host_p1[0]].perm_cos[host_p1[1]])
            conds["hungarian_prose_rank1"] = {
                "mapping": [f"L{hp1_hung_src[0]}H{hp1_hung_src[1]}->L{host_p1[0]}H{host_p1[1]}"],
                **_eval_mapping([(host_p1, hp1_hung_src)], reg),
            }

            # 3. simAll64 (same-index; note full-layer sum is invariant to within-layer head perm)
            conds["simAll64_same_index"] = _eval_mapping(all64_same, reg)
            if include_per_layer_all8:
                all64_hung = [
                    ((li, hi), (li, hms[li].perm_cos[hi]))
                    for li in range(n_layer)
                    for hi in range(n_head)
                ]
                conds["simAll64_hungarian"] = _eval_mapping(all64_hung, reg)

            # 4. Per-layer attention swap (L0 always; L0..L7 when requested)
            layers_to_eval = list(range(n_layer)) if include_per_layer_all8 else [0]
            per_layer_attn: dict[str, Any] = {}
            for li in layers_to_eval:
                l_map = [((li, hi), (li, hi)) for hi in range(n_head)]
                per_layer_attn[f"L{li}_attn"] = _eval_mapping(l_map, reg)
            conds["per_layer_attn"] = per_layer_attn

            # 5. Cross-window role-matched conditions
            if include_role_matched_cross_window:
                conds["role_matched_prose_rank1"] = {
                    "mapping": [f"L{donor_p1[0]}H{donor_p1[1]}->L{host_p1[0]}H{host_p1[1]}"],
                    **_eval_mapping([(host_p1, donor_p1)], reg),
                }
                if donor_p1_l0 != donor_p1:
                    conds["role_matched_prose_l0_rank1"] = {
                        "mapping": [f"L{donor_p1_l0[0]}H{donor_p1_l0[1]}->L{host_p1[0]}H{host_p1[1]}"],
                        **_eval_mapping([(host_p1, donor_p1_l0)], reg),
                    }
                if donor_p1 != host_p1 and donor_p2 != host_p1:
                    dual_map = [(host_p1, donor_p1), (donor_p2, donor_p2)]
                    conds["role_matched_dual_anchor"] = {
                        "mapping": [f"L{sl}H{sh}->L{dl}H{dh}" for (dl, dh), (sl, sh) in dual_map],
                        **_eval_mapping(dual_map, reg),
                    }
                if tname == "induction" and ind_role_map:
                    conds["role_matched_induction_rank_ordered"] = {
                        "count": len(ind_role_map),
                        "mapping": [f"L{sl}H{sh}->L{dl}H{dh}" for (dl, dh), (sl, sh) in ind_role_map],
                        **_eval_mapping(ind_role_map, reg),
                    }

            regimes_out[reg] = conds

        # 6. Mandatory Negative Controls (using exact same similarity_interface, attn_out_norm_matched & ridge matrices)
        neg_controls: dict[str, Any] = {}
        if include_negative_controls:
            for ctrl_reg in ("similarity_interface", "attn_out_norm_matched", "ridge_upper_bound"):
                hms = hungarian_by_regime[ctrl_reg]
                ctrl_block: dict[str, Any] = {}

                # (a) Non-essential donor head -> host Prose anchor
                excl_p = {host_p1[1], hms[host_p1[0]].perm_cos[host_p1[1]]}
                noness_h = _select_donor_nonessential_in_layer(
                    donor_maps[tname]["solo_single_bar"],
                    host_p1[0],
                    count=1,
                    exclude_heads=excl_p,
                )[0]
                p_noness_map = [(host_p1, (host_p1[0], noness_h))]
                ctrl_block["nonessential_into_host_prose_rank1"] = {
                    "mapping": [f"L{host_p1[0]}H{noness_h}->L{host_p1[0]}H{host_p1[1]}"],
                    **_eval_mapping(p_noness_map, ctrl_reg),
                }

                # (b) Non-essential donor heads -> host simEss slots
                if host_ess_lh:
                    by_layer: dict[int, list[int]] = {}
                    for dl, dh in host_ess_lh:
                        by_layer.setdefault(dl, []).append(dh)
                    noness_ess_map: list[tuple[tuple[int, int], tuple[int, int]]] = []
                    for dl, dhs in sorted(by_layer.items()):
                        excl_l = set(dhs) | {hms[dl].perm_cos[dh] for dh in dhs}
                        chosen_noness = _select_donor_nonessential_in_layer(
                            donor_maps[tname]["solo_single_bar"],
                            dl,
                            count=len(dhs),
                            exclude_heads=excl_l,
                        )
                        for dh, sh in zip(dhs, chosen_noness, strict=True):
                            noness_ess_map.append(((dl, dh), (dl, sh)))
                    ctrl_block["nonessential_into_simEss"] = {
                        "count": len(noness_ess_map),
                        "mapping": [
                            f"L{sl}H{sh}->L{dl}H{dh}" for (dl, dh), (sl, sh) in noness_ess_map
                        ],
                        **_eval_mapping(noness_ess_map, ctrl_reg),
                    }

                    # (c) Deranged (wrong) cyclic permutation pi_l^wrong on simEss
                    wrong_ess_map: list[tuple[tuple[int, int], tuple[int, int]]] = []
                    wrong_perms: dict[int, list[int]] = {}
                    for dl, dh in host_ess_lh:
                        if dl not in wrong_perms:
                            wrong_perms[dl] = build_wrong_derangement(hms[dl].perm_cos)
                        sh = wrong_perms[dl][dh]
                        wrong_ess_map.append(((dl, dh), (dl, sh)))
                    ctrl_block["deranged_wrong_perm_simEss"] = {
                        "count": len(wrong_ess_map),
                        "mapping": [
                            f"L{sl}H{sh}->L{dl}H{dh}" for (dl, dh), (sl, sh) in wrong_ess_map
                        ],
                        **_eval_mapping(wrong_ess_map, ctrl_reg),
                    }

                # Also deranged single-seat Prose anchor
                wrong_p_l = build_wrong_derangement(hms[host_p1[0]].perm_cos)
                wp_sh = wrong_p_l[host_p1[1]]
                ctrl_block["deranged_wrong_perm_prose_rank1"] = {
                    "mapping": [f"L{host_p1[0]}H{wp_sh}->L{host_p1[0]}H{host_p1[1]}"],
                    **_eval_mapping([(host_p1, (host_p1[0], wp_sh))], ctrl_reg),
                }
                neg_controls[ctrl_reg] = ctrl_block

        # 7. Per-head 64-head single-head swap retention (raw, similarity_interface, attn_out_norm_matched)
        per_head_64: dict[str, list[float]] | None = None
        if include_per_head_64_for_noether:
            per_head_64 = {
                "raw_unaligned": [],
                "similarity_interface": [],
                "attn_out_norm_matched": [],
            }
            for reg_k in ("raw_unaligned", "similarity_interface", "attn_out_norm_matched"):
                for li in range(n_layer):
                    for hi in range(n_head):
                        m_res = _eval_mapping([((li, hi), (li, hi))], reg_k)
                        per_head_64[reg_k].append(float(m_res["retention_b"]))

        res_task: dict[str, Any] = {
            "host_essential_labels": [topo.label(u) for u in host_ess_units],
            "baselines": baselines,
            "regimes": regimes_out,
        }
        if include_negative_controls:
            res_task["negative_controls"] = neg_controls
        if per_head_64 is not None:
            res_task["per_head_64_swap_retention_b"] = per_head_64
        return res_task

    # Prose & Induction with WikiText-2 calibration means
    mk_p = TinyGPTHeadMasker(host_model, ablation_mode="zero")
    mk_p.calibrate_means(prose_cal_batches)
    mk_p.set_ablation_mode("mean")
    try:
        if "prose" in tasks:
            ev_p = TinyGPTProseEvaluator(mk_p, prose_batch_b, mask_chunk_size=8)
            out["tasks"]["prose"] = _run_for_task("prose", ev_p)
            del ev_p
        if "induction" in tasks:
            ev_i = TinyGPTInductionWithKLDEvaluator(mk_p, induction_batch_b, mask_chunk_size=16)
            out["tasks"]["induction"] = _run_for_task("induction", ev_i)
            del ev_i
    finally:
        mk_p.remove_hooks()
        del mk_p
        torch.cuda.empty_cache()

    # Code with disjoint Code calibration means
    if "code" in tasks:
        assert code_cal_batches is not None and code_batch_b is not None
        mk_c = TinyGPTHeadMasker(host_model, ablation_mode="zero")
        mk_c.calibrate_means(code_cal_batches)
        mk_c.set_ablation_mode("mean")
        try:
            ev_c = TinyGPTProseEvaluator(mk_c, code_batch_b, mask_chunk_size=8)
            ev_c.task_name = "code"
            out["tasks"]["code"] = _run_for_task("code", ev_c)
            del ev_c
        finally:
            mk_c.remove_hooks()
            del mk_c
            torch.cuda.empty_cache()

    return out


# ---------------------------------------------------------------------------
# Checkpoint Loading & Part 1E Orchestrator
# ---------------------------------------------------------------------------


def load_tinygpt_checkpoint(path: Path, device: torch.device) -> tuple[TinyGPT, dict[str, Any]]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TinyGPTConfig(**ck["config"])
    model = TinyGPT(cfg).to(device=device, dtype=torch.float32)
    model.load_state_dict(ck["state_dict"])
    if cfg.tie_weights:
        model.lm_head.weight = model.wte.weight
    model.eval()
    return model, ck


def _safe_corr(x: np.ndarray, y: np.ndarray) -> dict[str, float | None]:
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"pearson_r": None, "pearson_p": None, "spearman_r": None, "spearman_p": None}
    pr, pp = pearsonr(x, y)
    sr, sp = spearmanr(x, y)
    return {
        "pearson_r": round(float(pr), 4),
        "pearson_p": round(float(pp), 5),
        "spearman_r": round(float(sr), 4),
        "spearman_p": round(float(sp), 5),
    }


def _summarize_charge_vs_essential(
    charges: dict[str, Any],
    solo_map: dict[str, Any],
) -> dict[str, Any]:
    ess_set = set(int(u) for u in solo_map["essential_units"])
    drops = np.asarray([float(r["raw_drop_b"]) for r in solo_map["all_heads"]], dtype=np.float64)
    out: dict[str, Any] = {"essential_count": len(ess_set)}
    for key in ("c_qk_frob", "c_p_l2", "c_vo_frob", "c_qk_norm_imbalance", "c_vo_norm_imbalance"):
        vals = np.asarray([float(r[key]) for r in charges["per_head"]], dtype=np.float64)
        ess_vals = np.asarray([vals[u] for u in range(64) if u in ess_set], dtype=np.float64)
        non_vals = np.asarray([vals[u] for u in range(64) if u not in ess_set], dtype=np.float64)
        mwu_p: float | None = None
        if ess_vals.size >= 1 and non_vals.size >= 1:
            _, p = mannwhitneyu(ess_vals, non_vals, alternative="two-sided")
            mwu_p = round(float(p), 5)
        out[key] = {
            "mean_all": round(float(np.mean(vals)), 5),
            "mean_essential": round(float(np.mean(ess_vals)), 5) if ess_vals.size > 0 else None,
            "mean_nonessential": round(float(np.mean(non_vals)), 5) if non_vals.size > 0 else None,
            "mannwhitney_p": mwu_p,
            "corr_vs_raw_drop": _safe_corr(vals, drops),
        }
    return out


def _summarize_pair_charge_distance(
    charges_h: dict[str, Any],
    charges_d: dict[str, Any],
    per_head_ret_by_task: dict[str, dict[str, list[float]]],
    host_maps: dict[str, Any],
) -> dict[str, Any]:
    d_qk = torch.linalg.matrix_norm(charges_h["C_qk"] - charges_d["C_qk"], ord="fro").reshape(-1).numpy()
    d_cp = torch.linalg.vector_norm(charges_h["c_p"] - charges_d["c_p"], dim=-1).reshape(-1).numpy()
    d_vo = torch.linalg.matrix_norm(charges_h["C_vo"] - charges_d["C_vo"], ord="fro").reshape(-1).numpy()
    d_qk_scalar = (charges_h["c_qk_frob"] - charges_d["c_qk_frob"]).abs().reshape(-1).numpy()
    d_vo_scalar = (charges_h["c_vo_frob"] - charges_d["c_vo_frob"]).abs().reshape(-1).numpy()

    out: dict[str, Any] = {
        "mean_dist_C_qk_frob": round(float(np.mean(d_qk)), 5),
        "mean_dist_c_p_l2": round(float(np.mean(d_cp)), 5),
        "mean_dist_C_vo_frob": round(float(np.mean(d_vo)), 5),
        "mean_abs_diff_c_qk_norm": round(float(np.mean(d_qk_scalar)), 5),
        "mean_abs_diff_c_vo_norm": round(float(np.mean(d_vo_scalar)), 5),
        "correlations": {},
    }
    for tname, ret_dict in per_head_ret_by_task.items():
        raw_ret = np.asarray(ret_dict["raw_unaligned"], dtype=np.float64)
        sim_ret = np.asarray(ret_dict["similarity_interface"], dtype=np.float64)
        dx_ret = np.asarray(ret_dict["attn_out_norm_matched"], dtype=np.float64)
        solo_drops = np.asarray(
            [float(r["raw_drop_b"]) for r in host_maps[tname]["solo_single_bar"]["all_heads"]],
            dtype=np.float64,
        )
        out["correlations"][tname] = {
            "dist_C_qk_vs_raw_ret": _safe_corr(d_qk, raw_ret),
            "dist_C_qk_vs_sim_ret": _safe_corr(d_qk, sim_ret),
            "dist_C_qk_vs_dx_norm_ret": _safe_corr(d_qk, dx_ret),
            "dist_c_p_vs_raw_ret": _safe_corr(d_cp, raw_ret),
            "dist_c_p_vs_sim_ret": _safe_corr(d_cp, sim_ret),
            "dist_c_p_vs_dx_norm_ret": _safe_corr(d_cp, dx_ret),
            "dist_C_vo_vs_raw_ret": _safe_corr(d_vo, raw_ret),
            "dist_C_vo_vs_sim_ret": _safe_corr(d_vo, sim_ret),
            "dist_C_vo_vs_dx_norm_ret": _safe_corr(d_vo, dx_ret),
            "dist_C_qk_vs_host_solo_drop": _safe_corr(d_qk, solo_drops),
            "dist_C_vo_vs_host_solo_drop": _safe_corr(d_vo, solo_drops),
        }
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Track 1 Part 1E: Procrustes, Head-Permutation, Barriers, Emergence & Noether Charges."
    )
    p.add_argument(
        "--root-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/track1-lockin"),
    )
    p.add_argument(
        "--code-cache-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-hf/datasets/track1_code_tokens"),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/track1-lockin/part1e_procrustes"),
    )
    p.add_argument("--ridge-lambda", type=float, default=1e-3)
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    hf_root = enforce_hf_home()
    device = resolve_4090_device(allow_cpu=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[Part 1E] HF_HOME={hf_root} | Device={device} ({torch.cuda.get_device_name(0)})",
        flush=True,
    )

    # 1. Rebuild exact deterministic Batch A / Batch B splits (matching Part 1A & Part 1C-bis!)
    tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True, cache_dir=str(hf_root / "hub"))
    eval_rng = np.random.default_rng(20261209)
    split_rng, _ = eval_rng.spawn(2)
    pr_rng, ind_rng = split_rng.spawn(2)
    prose_corpus = build_wikitext2_splits(
        tokenizer, pr_rng, seq_len=128, batch_size=32, calibration_chunks=128, num_noise_batches=10
    )
    prose_cal_ids = prose_corpus.calibration_batch.input_ids
    prose_cal_batches = [prose_cal_ids[i : i + 32] for i in range(0, prose_cal_ids.shape[0], 32)]
    prose_batch_a = prose_corpus.eval_splits.batch_a
    prose_batch_b = prose_corpus.eval_splits.batch_b

    induction_splits = build_induction_splits(
        vocab_size=50257,
        bos_token_id=int(tokenizer.eos_token_id),
        rng=ind_rng,
        batch_size=64,
        half_len=25,
        num_noise_batches=10,
    )
    induction_batch_a = induction_splits.batch_a
    induction_batch_b = induction_splits.batch_b

    code_val_tokens = np.memmap(args.code_cache_dir / "code_val_tokens.bin", dtype=np.uint16, mode="r")
    code_rng = np.random.default_rng(20261211)
    code_cal_batches, code_batch_b, _code_noise_batches = build_code_eval_splits(
        code_val_tokens, code_rng, seq_len=128, batch_size=32, calibration_chunks=128, num_noise_batches=10
    )
    # Use code_cal_batches[0] (32 x 128 = 4,096 tokens, strictly disjoint from code_batch_b) as Code Batch A
    code_batch_a_ids = code_cal_batches[0]

    hygiene_info = verify_batch_a_b_disjointness(
        prose_a=prose_batch_a.input_ids,
        prose_b=prose_batch_b.input_ids,
        prose_cal=prose_cal_ids,
        code_a=code_batch_a_ids,
        code_b=code_batch_b.input_ids,
        induction_a=induction_batch_a.input_ids,
        induction_b=induction_batch_b.input_ids,
    )
    assert hygiene_info["total_batch_a_tokens"] >= 8192
    print(
        f"[Hygiene] Batch A={hygiene_info['total_batch_a_tokens']:,} tokens "
        f"(Prose 4,096 + Code 4,096 + Ind 3,264) | Batch B={hygiene_info['total_batch_b_tokens']:,} tokens "
        f"| Zero overlap verified!",
        flush=True,
    )

    batch_a_seqs = [prose_batch_a.input_ids, code_batch_a_ids, induction_batch_a.input_ids]
    batch_b_seqs = [prose_batch_b.input_ids, code_batch_b.input_ids, induction_batch_b.input_ids]

    # 2. Load existing Part 1A, Part 1C, and Part 1C-bis single-bar maps & noise SDs
    p1a_summary = json.loads((args.root_dir / "part1a_lockin_summary.json").read_text(encoding="utf-8"))
    p1c_summary = json.loads(
        (args.root_dir / "part1c_critical_period_summary.json").read_text(encoding="utf-8")
    )

    maps_reg: dict[str, dict[str, Any]] = {}
    nsd_reg: dict[str, dict[str, float]] = {}
    ckpt_reg: dict[str, Path] = {}

    # Part 1A models
    p1a_dir = args.root_dir / "part1a"
    for rid, rmap in p1a_summary["model_maps"].items():
        maps_reg[rid] = rmap
        ckpt_reg[rid] = p1a_dir / rid / "step_010000.pt"
        if rid == "parent_seed201":
            nsd_reg[rid] = p1a_summary["parent_noise_sd"]
        else:
            nsd_reg[rid] = p1a_summary["comparisons_vs_parent"][rid]["noise_sd"]

    # Part 1C (seed=301) models
    p1c_dir = args.root_dir / "part1c"
    for key, p1c_k in [
        ("seed301_mixed_control", "mixed_control"),
        ("seed301_code_first", "code_first"),
        ("seed301_code_excluded", "code_excluded_first"),
    ]:
        maps_reg[key] = p1c_summary["arms"][p1c_k]["maps"]
        nsd_reg[key] = p1c_summary["arms"][p1c_k]["noise_sd"]
        ckpt_reg[key] = p1c_dir / p1c_k / "step_010000.pt"

    # Part 1C-bis models
    p1cb_dir = args.root_dir / "part1c_bis"
    for rid in (
        "seed301_code_first_0_100",
        "seed301_code_first_0_250",
        "seed301_code_window_500_1000",
        "seed301_code_window_1000_1500",
        "seed302_mixed_control",
        "seed302_code_first_0_500",
        "seed303_mixed_control",
        "seed303_code_first_0_500",
    ):
        cached = json.loads((p1cb_dir / rid / "eval_map.json").read_text(encoding="utf-8"))
        maps_reg[rid] = cached["maps"]
        nsd_reg[rid] = cached["noise_sds"]
        ckpt_reg[rid] = p1cb_dir / rid / "step_010000.pt"

    for k, p in ckpt_reg.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing checkpoint for {k}: {p}")

    # Helper for loading models cleanly
    def _load(rid: str) -> TinyGPT:
        m, _ = load_tinygpt_checkpoint(ckpt_reg[rid], device)
        return m

    # ------------------------------------------------------------------
    # DELIVERABLE 2.1: Cross-Optimizer Dissociation (both directions)
    # ------------------------------------------------------------------
    print("\n=== [Deliverable 2.1] Cross-Optimizer: parent_seed201 <-> crossopt_muon_k0500 ===", flush=True)
    m_parent = _load("parent_seed201")
    m_muon = _load("crossopt_muon_k0500")

    crossopt_p_from_m = evaluate_pair_procrustes_battery(
        m_parent,
        m_muon,
        host_name="parent_seed201",
        donor_name="crossopt_muon_k0500",
        host_maps=maps_reg["parent_seed201"],
        donor_maps=maps_reg["crossopt_muon_k0500"],
        host_noise_sds=nsd_reg["parent_seed201"],
        tasks=("induction", "prose"),
        prose_cal_batches=prose_cal_batches,
        code_cal_batches=None,
        prose_batch_b=prose_batch_b,
        induction_batch_b=induction_batch_b,
        code_batch_b=None,
        batch_a_seqs=batch_a_seqs,
        batch_b_seqs=batch_b_seqs,
        compute_device=device,
        include_per_layer_all8=True,
        include_role_matched_cross_window=False,
        include_negative_controls=True,
        include_per_head_64_for_noether=True,
    )
    crossopt_m_from_p = evaluate_pair_procrustes_battery(
        m_muon,
        m_parent,
        host_name="crossopt_muon_k0500",
        donor_name="parent_seed201",
        host_maps=maps_reg["crossopt_muon_k0500"],
        donor_maps=maps_reg["parent_seed201"],
        host_noise_sds=nsd_reg["crossopt_muon_k0500"],
        tasks=("induction", "prose"),
        prose_cal_batches=prose_cal_batches,
        code_cal_batches=None,
        prose_batch_b=prose_batch_b,
        induction_batch_b=induction_batch_b,
        code_batch_b=None,
        batch_a_seqs=batch_a_seqs,
        batch_b_seqs=batch_b_seqs,
        compute_device=device,
        include_per_layer_all8=True,
        include_role_matched_cross_window=False,
        include_negative_controls=True,
        include_per_head_64_for_noether=False,
    )

    for tag, res in [("parent<-muon", crossopt_p_from_m), ("muon<-parent", crossopt_m_from_p)]:
        ri = res["tasks"]["induction"]["regimes"]
        rp = res["tasks"]["prose"]["regimes"]
        print(
            f"  [{tag:13s}] IND simEss(same): raw={100*ri['raw_unaligned']['simEss_same_index']['retention_b']:5.1f}% "
            f"oRes={100*ri['ortho_residual']['simEss_same_index']['retention_b']:5.1f}% "
            f"oIF={100*ri['ortho_interface']['simEss_same_index']['retention_b']:5.1f}% "
            f"simIF={100*ri['similarity_interface']['simEss_same_index']['retention_b']:5.1f}% "
            f"ridge={100*ri['ridge_upper_bound']['simEss_same_index']['retention_b']:5.1f}% | "
            f"simAll64(simIF)={100*ri['similarity_interface']['simAll64_same_index']['retention_b']:5.1f}% | "
            f"PRO simEss(simIF)={100*rp['similarity_interface']['simEss_same_index']['retention_b']:5.1f}%",
            flush=True,
        )

    # Full single-bar & top-10 solo-drop profile comparison: crossopt_muon_k0500 vs parent_seed201
    muon_vs_parent_profile: dict[str, Any] = {}
    for tname in ("induction", "prose"):
        p_s = maps_reg["parent_seed201"][tname]["solo_single_bar"]
        m_s = maps_reg["crossopt_muon_k0500"][tname]["solo_single_bar"]
        p_ess_set = set(p_s["essential_labels"])
        m_ess_set = set(m_s["essential_labels"])
        p_by_lbl = {r["label"]: r for r in p_s["all_heads"]}
        m_by_lbl = {r["label"]: r for r in m_s["all_heads"]}
        muon_vs_parent_profile[tname] = {
            "parent_essential": p_s["essential_labels"],
            "muon_essential": m_s["essential_labels"],
            "shared_essential": sorted(p_ess_set & m_ess_set),
            "muon_only_recruited": sorted(m_ess_set - p_ess_set),
            "parent_only_dropped": sorted(p_ess_set - m_ess_set),
            "parent_top10": [
                {
                    "rank": i + 1,
                    "label": r["label"],
                    "parent_raw_drop": r["raw_drop_b"],
                    "parent_drop_ret": r["drop_retention_b"],
                    "parent_ess": r["is_essential_single_bar"],
                    "muon_raw_drop": m_by_lbl[r["label"]]["raw_drop_b"],
                    "muon_drop_ret": m_by_lbl[r["label"]]["drop_retention_b"],
                    "muon_ess": m_by_lbl[r["label"]]["is_essential_single_bar"],
                }
                for i, r in enumerate(p_s["top20_by_raw_drop"][:10])
            ],
            "muon_top10": [
                {
                    "rank": i + 1,
                    "label": r["label"],
                    "muon_raw_drop": r["raw_drop_b"],
                    "muon_drop_ret": r["drop_retention_b"],
                    "muon_ess": r["is_essential_single_bar"],
                    "parent_raw_drop": p_by_lbl[r["label"]]["raw_drop_b"],
                    "parent_drop_ret": p_by_lbl[r["label"]]["drop_retention_b"],
                    "parent_ess": p_by_lbl[r["label"]]["is_essential_single_bar"],
                }
                for i, r in enumerate(m_s["top20_by_raw_drop"][:10])
            ],
        }

    # ------------------------------------------------------------------
    # DELIVERABLE 2.3 & 2.4 (Part 1A): Positive Controls & Null Reference
    # ------------------------------------------------------------------
    print("\n=== [Deliverable 2.3/2.4] Part 1A Positive Controls & Fresh-Init Null ===", flush=True)
    part1a_positive_controls: dict[str, Any] = {}
    for twin_id in ("twin_k0000_r0", "twin_k0100_r0", "twin_k0250_r0", "twin_k0500_r0"):
        m_tw = _load(twin_id)
        is_k500 = twin_id == "twin_k0500_r0"
        res_tw = evaluate_pair_procrustes_battery(
            m_parent,
            m_tw,
            host_name="parent_seed201",
            donor_name=twin_id,
            host_maps=maps_reg["parent_seed201"],
            donor_maps=maps_reg[twin_id],
            host_noise_sds=nsd_reg["parent_seed201"],
            tasks=("induction", "prose"),
            prose_cal_batches=prose_cal_batches,
            code_cal_batches=None,
            prose_batch_b=prose_batch_b,
            induction_batch_b=induction_batch_b,
            code_batch_b=None,
            batch_a_seqs=batch_a_seqs,
            batch_b_seqs=batch_b_seqs,
            compute_device=device,
            include_per_layer_all8=is_k500,
            include_role_matched_cross_window=False,
            include_negative_controls=is_k500,
            include_per_head_64_for_noether=is_k500,
        )
        part1a_positive_controls[f"parent_seed201__from__{twin_id}"] = res_tw
        ri = res_tw["tasks"]["induction"]["regimes"]
        print(
            f"  [parent<-{twin_id:13s}] IND simEss(same): raw={100*ri['raw_unaligned']['simEss_same_index']['retention_b']:5.1f}% "
            f"simIF={100*ri['similarity_interface']['simEss_same_index']['retention_b']:5.1f}% "
            f"hung(simIF)={100*ri['similarity_interface']['simEss_hungarian']['retention_b']:5.1f}% "
            f"ridge={100*ri['ridge_upper_bound']['simEss_same_index']['retention_b']:5.1f}%",
            flush=True,
        )
        del m_tw
        torch.cuda.empty_cache()

    m_null202 = _load("null_fresh_seed202")
    null_ref_res = evaluate_pair_procrustes_battery(
        m_parent,
        m_null202,
        host_name="parent_seed201",
        donor_name="null_fresh_seed202",
        host_maps=maps_reg["parent_seed201"],
        donor_maps=maps_reg["null_fresh_seed202"],
        host_noise_sds=nsd_reg["parent_seed201"],
        tasks=("induction", "prose"),
        prose_cal_batches=prose_cal_batches,
        code_cal_batches=None,
        prose_batch_b=prose_batch_b,
        induction_batch_b=induction_batch_b,
        code_batch_b=None,
        batch_a_seqs=batch_a_seqs,
        batch_b_seqs=batch_b_seqs,
        compute_device=device,
        include_per_layer_all8=True,
        include_role_matched_cross_window=False,
        include_negative_controls=True,
        include_per_head_64_for_noether=True,
    )
    ri_n = null_ref_res["tasks"]["induction"]["regimes"]
    print(
        f"  [parent<-null_seed202  ] IND simEss(same): raw={100*ri_n['raw_unaligned']['simEss_same_index']['retention_b']:5.1f}% "
        f"simIF={100*ri_n['similarity_interface']['simEss_same_index']['retention_b']:5.1f}% "
        f"hung(simIF)={100*ri_n['similarity_interface']['simEss_hungarian']['retention_b']:5.1f}% "
        f"ridge={100*ri_n['ridge_upper_bound']['simEss_hungarian']['retention_b']:5.1f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # DELIVERABLE 3A (Part 1A): Linear Interpolation Barriers
    # ------------------------------------------------------------------
    print("\n=== [Deliverable 3A-1] Part 1A Linear Interpolation Barriers ===", flush=True)
    lambdas = [0.0, 0.25, 0.5, 0.75, 1.0]
    barriers_part1a: dict[str, Any] = {}
    for other_id in (
        "twin_k0000_r0",
        "twin_k0100_r0",
        "twin_k0250_r0",
        "twin_k0500_r0",
        "crossopt_muon_k0500",
        "null_fresh_seed202",
    ):
        m_other = (
            m_muon
            if other_id == "crossopt_muon_k0500"
            else (m_null202 if other_id == "null_fresh_seed202" else _load(other_id))
        )
        whole = evaluate_linear_interpolation_barrier(
            m_parent,
            m_other,
            mode="whole_model",
            lambdas=lambdas,
            prose_batch_b=prose_batch_b,
            induction_batch_b=induction_batch_b,
        )
        l0wte = evaluate_linear_interpolation_barrier(
            m_parent,
            m_other,
            mode="wte_tied_plus_l0_attn",
            lambdas=lambdas,
            prose_batch_b=prose_batch_b,
            induction_batch_b=induction_batch_b,
        )
        barriers_part1a[f"parent_seed201__vs__{other_id}"] = {
            "whole_model": whole,
            "wte_tied_plus_l0_attn": l0wte,
        }
        print(
            f"  [Barrier parent vs {other_id:19s}] whole_mid(PRO/IND)="
            f"{whole['tasks']['prose']['midpoint_barrier_nats']:+.3f}n / "
            f"{whole['tasks']['induction']['midpoint_barrier_nats']:+.3f}n | "
            f"l0+wte_mid(PRO/IND)={l0wte['tasks']['prose']['midpoint_barrier_nats']:+.3f}n / "
            f"{l0wte['tasks']['induction']['midpoint_barrier_nats']:+.3f}n",
            flush=True,
        )
        if other_id not in ("crossopt_muon_k0500", "null_fresh_seed202"):
            del m_other
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # DELIVERABLE 3C (Part 1A models): Noether Charges
    # ------------------------------------------------------------------
    noether_models: dict[str, dict[str, Any]] = {}
    noether_invariance_checks: dict[str, Any] = {}
    rng_orth = np.random.default_rng(20261210)

    def _random_orth_list(n_l: int, d: int, flip_det: bool = True) -> list[torch.Tensor]:
        mats: list[torch.Tensor] = []
        for li in range(n_l):
            g = rng_orth.standard_normal((d, d))
            q, _ = np.linalg.qr(g)
            if flip_det and (li % 2 == 1):
                q[:, 0] *= -1.0  # test both det=+1 and det=-1 reflections
            mats.append(torch.from_numpy(q))
        return mats

    for rid, mdl in [
        ("parent_seed201", m_parent),
        ("crossopt_muon_k0500", m_muon),
        ("null_fresh_seed202", m_null202),
    ]:
        noether_models[rid] = compute_tinygpt_noether_charges(mdl)

    m_k500 = _load("twin_k0500_r0")
    noether_models["twin_k0500_r0"] = compute_tinygpt_noether_charges(m_k500)
    del m_k500

    # Verify O(512) invariance numerically on parent_seed201 with BOTH random O(512) and fitted Procrustes R
    noether_invariance_checks["parent_seed201_random_O512"] = verify_noether_orthogonal_invariance(
        m_parent, _random_orth_list(8, 512), _random_orth_list(8, 512)
    )
    # Also test using actual fitted ortho_interface matrices from crossopt_muon_k0500 -> parent_seed201
    # Re-extract R_in, R_out via quick collect on parent/muon (or compute from m_parent/m_muon)
    acts_p_tmp = collect_model_layer_activations(m_parent, batch_a_seqs[:1])
    acts_m_tmp = collect_model_layer_activations(m_muon, batch_a_seqs[:1])
    r_in_fit = []
    r_out_fit = []
    for li in range(8):
        ri_m, _, _ = solve_orthogonal_procrustes(acts_p_tmp.post_ln1_U[li], acts_m_tmp.post_ln1_U[li])
        ro_m, _, _ = solve_orthogonal_procrustes(acts_m_tmp.pre_block_X[li], acts_p_tmp.pre_block_X[li])
        r_in_fit.append(ri_m)
        r_out_fit.append(ro_m)
    noether_invariance_checks["crossopt_muon_fitted_procrustes_O512"] = (
        verify_noether_orthogonal_invariance(m_muon, r_in_fit, r_out_fit)
    )
    del acts_p_tmp, acts_m_tmp, m_parent, m_muon, m_null202
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # DELIVERABLE 3B: Behavioral Emergence Curve (parent_seed201 steps 0..10k)
    # ------------------------------------------------------------------
    print("\n=== [Deliverable 3B] Behavioral Emergence Curve (parent_seed201) ===", flush=True)
    emergence_steps = [0, 100, 250, 500, 1000, 2500, 10000]
    emergence_curve: list[dict[str, Any]] = []
    for st in emergence_steps:
        ck_p = p1a_dir / "parent_seed201" / f"step_{st:06d}.pt"
        m_st, ck_meta = load_tinygpt_checkpoint(ck_p, device)
        mk = TinyGPTHeadMasker(m_st, ablation_mode="zero")
        try:
            ev_i = TinyGPTInductionWithKLDEvaluator(mk, induction_batch_b, mask_chunk_size=16)
            ev_p = TinyGPTProseEvaluator(mk, prose_batch_b, mask_chunk_size=8)
            sc_i = ev_i.evaluate(ev_i.all_on_mask())
            sc_p = ev_p.evaluate(ev_p.all_on_mask())
            del ev_i, ev_p
        finally:
            mk.remove_hooks()
            del mk
        row = {
            "step": int(st),
            "tokens_seen": int(ck_meta.get("tokens_seen", st * 64 * 256)),
            "train_val_loss": ck_meta.get("val_loss"),
            "train_val_ppl": ck_meta.get("val_ppl"),
            "induction_batch_b": {
                "ce_loss": round(float(sc_i.metrics["ce_loss"]), 5),
                "ppl": round(float(sc_i.metrics["ppl"]), 4),
                "exact_accuracy": round(float(sc_i.metrics["accuracy"]), 5),
                "logit_margin": round(float(sc_i.metrics["logit_margin"]), 5),
            },
            "prose_batch_b": {
                "ce_loss": round(float(sc_p.metrics["ce_loss"]), 5),
                "ppl": round(float(sc_p.metrics["ppl"]), 4),
                "exact_accuracy": round(float(sc_p.metrics["accuracy"]), 5),
                "logit_margin": round(float(sc_p.metrics["logit_margin"]), 5),
            },
        }
        emergence_curve.append(row)
        print(
            f"  [step {st:5d} | {row['tokens_seen']/1e6:6.2f}M tok] "
            f"IND: CE={row['induction_batch_b']['ce_loss']:.4f} PPL={row['induction_batch_b']['ppl']:8.2f} "
            f"Acc={100*row['induction_batch_b']['exact_accuracy']:5.1f}% | "
            f"PRO: CE={row['prose_batch_b']['ce_loss']:.4f} PPL={row['prose_batch_b']['ppl']:8.2f} "
            f"Acc={100*row['prose_batch_b']['exact_accuracy']:5.1f}%",
            flush=True,
        )
        del m_st
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # DELIVERABLE 2.2: Cross-Window Domain Shock (seed=301 both dirs, 302, 303)
    # ------------------------------------------------------------------
    print("\n=== [Deliverable 2.2] Cross-Window Domain Shock (seed=301, 302, 303) ===", flush=True)
    cross_window_results: dict[str, Any] = {}

    m_s301_mix = _load("seed301_mixed_control")
    m_s301_cf = _load("seed301_code_first")
    noether_models["seed301_mixed_control"] = compute_tinygpt_noether_charges(m_s301_mix)
    noether_models["seed301_code_first"] = compute_tinygpt_noether_charges(m_s301_cf)

    # seed=301 forward & reverse
    for host_id, donor_id, m_h, m_d, want_noether in [
        ("seed301_mixed_control", "seed301_code_first", m_s301_mix, m_s301_cf, True),
        ("seed301_code_first", "seed301_mixed_control", m_s301_cf, m_s301_mix, False),
    ]:
        pk = f"{host_id}__from__{donor_id}"
        res_cw = evaluate_pair_procrustes_battery(
            m_h,
            m_d,
            host_name=host_id,
            donor_name=donor_id,
            host_maps=maps_reg[host_id],
            donor_maps=maps_reg[donor_id],
            host_noise_sds=nsd_reg[host_id],
            tasks=("prose", "code", "induction"),
            prose_cal_batches=prose_cal_batches,
            code_cal_batches=code_cal_batches,
            prose_batch_b=prose_batch_b,
            induction_batch_b=induction_batch_b,
            code_batch_b=code_batch_b,
            batch_a_seqs=batch_a_seqs,
            batch_b_seqs=batch_b_seqs,
            compute_device=device,
            include_per_layer_all8=(host_id == "seed301_mixed_control"),
            include_role_matched_cross_window=True,
            include_negative_controls=True,
            include_per_head_64_for_noether=want_noether,
        )
        cross_window_results[pk] = res_cw
        rp = res_cw["tasks"]["prose"]["regimes"]
        ri = res_cw["tasks"]["induction"]["regimes"]
        print(
            f"  [{pk:42s}] PRO role(raw/simIF/ridge)="
            f"{100*rp['raw_unaligned']['role_matched_prose_rank1']['retention_b']:5.1f}% / "
            f"{100*rp['similarity_interface']['role_matched_prose_rank1']['retention_b']:5.1f}% / "
            f"{100*rp['ridge_upper_bound']['role_matched_prose_rank1']['retention_b']:5.1f}% | "
            f"L0(raw/simIF/ridge)="
            f"{100*rp['raw_unaligned']['per_layer_attn']['L0_attn']['retention_b']:5.1f}% / "
            f"{100*rp['similarity_interface']['per_layer_attn']['L0_attn']['retention_b']:5.1f}% / "
            f"{100*rp['ridge_upper_bound']['per_layer_attn']['L0_attn']['retention_b']:5.1f}% | "
            f"IND hung(raw/simIF/ridge)="
            f"{100*ri['raw_unaligned']['simEss_hungarian']['retention_b']:5.1f}% / "
            f"{100*ri['similarity_interface']['simEss_hungarian']['retention_b']:5.1f}% / "
            f"{100*ri['ridge_upper_bound']['simEss_hungarian']['retention_b']:5.1f}%",
            flush=True,
        )

    # Deliverable 2.3 (Part 1C-bis same-basin positive controls on seed=301)
    print("\n=== [Deliverable 2.3] Part 1C-bis Same-Basin Positive Controls ===", flush=True)
    part1c_positive_controls: dict[str, Any] = {}
    for donor_id in ("seed301_code_window_500_1000", "seed301_code_window_1000_1500"):
        m_d = _load(donor_id)
        pk = f"seed301_mixed_control__from__{donor_id}"
        res_pos = evaluate_pair_procrustes_battery(
            m_s301_mix,
            m_d,
            host_name="seed301_mixed_control",
            donor_name=donor_id,
            host_maps=maps_reg["seed301_mixed_control"],
            donor_maps=maps_reg[donor_id],
            host_noise_sds=nsd_reg["seed301_mixed_control"],
            tasks=("prose", "code", "induction"),
            prose_cal_batches=prose_cal_batches,
            code_cal_batches=code_cal_batches,
            prose_batch_b=prose_batch_b,
            induction_batch_b=induction_batch_b,
            code_batch_b=code_batch_b,
            batch_a_seqs=batch_a_seqs,
            batch_b_seqs=batch_b_seqs,
            compute_device=device,
            include_per_layer_all8=False,
            include_role_matched_cross_window=True,
            include_negative_controls=(donor_id == "seed301_code_window_1000_1500"),
            include_per_head_64_for_noether=False,
        )
        part1c_positive_controls[pk] = res_pos
        rp = res_pos["tasks"]["prose"]["regimes"]
        ri = res_pos["tasks"]["induction"]["regimes"]
        print(
            f"  [{pk:48s}] PRO L0(raw/simIF/ridge)="
            f"{100*rp['raw_unaligned']['per_layer_attn']['L0_attn']['retention_b']:5.1f}% / "
            f"{100*rp['similarity_interface']['per_layer_attn']['L0_attn']['retention_b']:5.1f}% / "
            f"{100*rp['ridge_upper_bound']['per_layer_attn']['L0_attn']['retention_b']:5.1f}% | "
            f"IND simEss(raw/simIF/ridge)="
            f"{100*ri['raw_unaligned']['simEss_same_index']['retention_b']:5.1f}% / "
            f"{100*ri['similarity_interface']['simEss_same_index']['retention_b']:5.1f}% / "
            f"{100*ri['ridge_upper_bound']['simEss_same_index']['retention_b']:5.1f}%",
            flush=True,
        )
        del m_d
        torch.cuda.empty_cache()

    # Deliverable 3A (Part 1C / 1C-bis Linear Interpolation Barriers on seed=301)
    print("\n=== [Deliverable 3A-2] Part 1C / 1C-bis Linear Interpolation Barriers (seed=301) ===", flush=True)
    barriers_part1c: dict[str, Any] = {}
    for other_id in (
        "seed301_code_first_0_100",
        "seed301_code_first_0_250",
        "seed301_code_first",
        "seed301_code_window_500_1000",
        "seed301_code_window_1000_1500",
    ):
        m_other = m_s301_cf if other_id == "seed301_code_first" else _load(other_id)
        whole = evaluate_linear_interpolation_barrier(
            m_s301_mix,
            m_other,
            mode="whole_model",
            lambdas=lambdas,
            prose_batch_b=prose_batch_b,
            induction_batch_b=induction_batch_b,
            code_batch_b=code_batch_b,
        )
        l0wte = evaluate_linear_interpolation_barrier(
            m_s301_mix,
            m_other,
            mode="wte_tied_plus_l0_attn",
            lambdas=lambdas,
            prose_batch_b=prose_batch_b,
            induction_batch_b=induction_batch_b,
            code_batch_b=code_batch_b,
        )
        barriers_part1c[f"seed301_mixed_control__vs__{other_id}"] = {
            "whole_model": whole,
            "wte_tied_plus_l0_attn": l0wte,
        }
        print(
            f"  [Barrier s301_mix vs {other_id:27s}] whole_mid(PRO/IND/COD)="
            f"{whole['tasks']['prose']['midpoint_barrier_nats']:+.3f}n / "
            f"{whole['tasks']['induction']['midpoint_barrier_nats']:+.3f}n / "
            f"{whole['tasks']['code']['midpoint_barrier_nats']:+.3f}n | "
            f"l0+wte_mid(PRO/IND)={l0wte['tasks']['prose']['midpoint_barrier_nats']:+.3f}n / "
            f"{l0wte['tasks']['induction']['midpoint_barrier_nats']:+.3f}n",
            flush=True,
        )
        if other_id != "seed301_code_first":
            del m_other
            torch.cuda.empty_cache()

    del m_s301_mix, m_s301_cf
    torch.cuda.empty_cache()

    # seed=302 and seed=303 cross-window replicates
    for seed in (302, 303):
        host_id = f"seed{seed}_mixed_control"
        donor_id = f"seed{seed}_code_first_0_500"
        m_h = _load(host_id)
        m_d = _load(donor_id)
        pk = f"{host_id}__from__{donor_id}"
        res_rep = evaluate_pair_procrustes_battery(
            m_h,
            m_d,
            host_name=host_id,
            donor_name=donor_id,
            host_maps=maps_reg[host_id],
            donor_maps=maps_reg[donor_id],
            host_noise_sds=nsd_reg[host_id],
            tasks=("prose", "code", "induction"),
            prose_cal_batches=prose_cal_batches,
            code_cal_batches=code_cal_batches,
            prose_batch_b=prose_batch_b,
            induction_batch_b=induction_batch_b,
            code_batch_b=code_batch_b,
            batch_a_seqs=batch_a_seqs,
            batch_b_seqs=batch_b_seqs,
            compute_device=device,
            include_per_layer_all8=False,
            include_role_matched_cross_window=True,
            include_negative_controls=True,
            include_per_head_64_for_noether=False,
        )
        cross_window_results[pk] = res_rep
        rp = res_rep["tasks"]["prose"]["regimes"]
        ri = res_rep["tasks"]["induction"]["regimes"]
        print(
            f"  [{pk:42s}] PRO role(raw/simIF/ridge)="
            f"{100*rp['raw_unaligned']['role_matched_prose_rank1']['retention_b']:5.1f}% / "
            f"{100*rp['similarity_interface']['role_matched_prose_rank1']['retention_b']:5.1f}% / "
            f"{100*rp['ridge_upper_bound']['role_matched_prose_rank1']['retention_b']:5.1f}% | "
            f"L0(raw/simIF/ridge)="
            f"{100*rp['raw_unaligned']['per_layer_attn']['L0_attn']['retention_b']:5.1f}% / "
            f"{100*rp['similarity_interface']['per_layer_attn']['L0_attn']['retention_b']:5.1f}% / "
            f"{100*rp['ridge_upper_bound']['per_layer_attn']['L0_attn']['retention_b']:5.1f}% | "
            f"IND hung(raw/simIF/ridge)="
            f"{100*ri['raw_unaligned']['simEss_hungarian']['retention_b']:5.1f}% / "
            f"{100*ri['similarity_interface']['simEss_hungarian']['retention_b']:5.1f}% / "
            f"{100*ri['ridge_upper_bound']['simEss_hungarian']['retention_b']:5.1f}%",
            flush=True,
        )
        del m_h, m_d
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # DELIVERABLE 3C: Finalize Noether Charge Summaries & Correlations
    # ------------------------------------------------------------------
    print("\n=== [Deliverable 3C] O(512)-Invariant Per-Head Noether Charges ===", flush=True)
    noether_within: dict[str, Any] = {}
    for rid, ch in noether_models.items():
        noether_within[rid] = {
            "per_head": ch["per_head"],
            "vs_essential_induction": _summarize_charge_vs_essential(
                ch, maps_reg[rid]["induction"]["solo_single_bar"]
            ),
            "vs_essential_prose": _summarize_charge_vs_essential(
                ch, maps_reg[rid]["prose"]["solo_single_bar"]
            ),
        }
        ei = noether_within[rid]["vs_essential_induction"]
        print(
            f"  [Noether {rid:22s}] ||C_QK||_F all={ei['c_qk_frob']['mean_all']:.3f} "
            f"ess={ei['c_qk_frob']['mean_essential']} non={ei['c_qk_frob']['mean_nonessential']} "
            f"(MWU p={ei['c_qk_frob']['mannwhitney_p']}, Sp={ei['c_qk_frob']['corr_vs_raw_drop']['spearman_r']}) | "
            f"||C_VO||_F all={ei['c_vo_frob']['mean_all']:.3f} "
            f"ess={ei['c_vo_frob']['mean_essential']} non={ei['c_vo_frob']['mean_nonessential']} "
            f"(Sp={ei['c_vo_frob']['corr_vs_raw_drop']['spearman_r']})",
            flush=True,
        )

    noether_pair_distances = {
        "parent_seed201__vs__twin_k0500_r0": _summarize_pair_charge_distance(
            noether_models["parent_seed201"],
            noether_models["twin_k0500_r0"],
            {
                t: part1a_positive_controls["parent_seed201__from__twin_k0500_r0"]["tasks"][t][
                    "per_head_64_swap_retention_b"
                ]
                for t in ("induction", "prose")
            },
            maps_reg["parent_seed201"],
        ),
        "parent_seed201__vs__crossopt_muon_k0500": _summarize_pair_charge_distance(
            noether_models["parent_seed201"],
            noether_models["crossopt_muon_k0500"],
            {
                t: crossopt_p_from_m["tasks"][t]["per_head_64_swap_retention_b"]
                for t in ("induction", "prose")
            },
            maps_reg["parent_seed201"],
        ),
        "parent_seed201__vs__null_fresh_seed202": _summarize_pair_charge_distance(
            noether_models["parent_seed201"],
            noether_models["null_fresh_seed202"],
            {
                t: null_ref_res["tasks"][t]["per_head_64_swap_retention_b"]
                for t in ("induction", "prose")
            },
            maps_reg["parent_seed201"],
        ),
        "seed301_mixed_control__vs__seed301_code_first": _summarize_pair_charge_distance(
            noether_models["seed301_mixed_control"],
            noether_models["seed301_code_first"],
            {
                t: cross_window_results["seed301_mixed_control__from__seed301_code_first"]["tasks"][t][
                    "per_head_64_swap_retention_b"
                ]
                for t in ("prose", "code", "induction")
            },
            maps_reg["seed301_mixed_control"],
        ),
    }

    # Verify numerical invariance check passed < 1e-10
    for chk_name, chk in noether_invariance_checks.items():
        print(
            f"  [O(512) Invariance | {chk_name}] max_drift: "
            f"C_QK={chk['max_abs_c_qk_frob_drift']:.2e}, "
            f"c_p={chk['max_abs_c_p_l2_drift']:.2e}, "
            f"C_VO={chk['max_abs_c_vo_frob_drift']:.2e}",
            flush=True,
        )

    # Save master summary JSON
    summary = {
        "experiment": "track1_part1e_procrustes_barriers_and_noether",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "device": str(torch.cuda.get_device_name(0)),
        "ridge_lambda": float(args.ridge_lambda),
        "hygiene": hygiene_info,
        "deliverable_2_1_cross_optimizer": {
            "parent_seed201__from__crossopt_muon_k0500": crossopt_p_from_m,
            "crossopt_muon_k0500__from__parent_seed201": crossopt_m_from_p,
            "muon_vs_parent_solo_profile": muon_vs_parent_profile,
        },
        "deliverable_2_2_cross_window": cross_window_results,
        "deliverable_2_3_positive_controls": {
            "part1a_twins": part1a_positive_controls,
            "part1c_post_lockin_shocks": part1c_positive_controls,
        },
        "deliverable_2_4_independent_init_null": {
            "parent_seed201__from__null_fresh_seed202": null_ref_res,
        },
        "deliverable_3_1_linear_interpolation_barriers": {
            "part1a": barriers_part1a,
            "part1c_seed301": barriers_part1c,
        },
        "deliverable_3_2_emergence_curve_parent_seed201": emergence_curve,
        "deliverable_3_3_noether_charges": {
            "invariance_checks": noether_invariance_checks,
            "within_model": noether_within,
            "pair_distances_and_correlations": noether_pair_distances,
        },
    }

    out_path = args.out_dir / "part1e_procrustes_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Done] Part 1E completed in {summary['elapsed_seconds']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
