"""OLMoE-1B-7B post-softmax pre-top-k expert masking and task evaluation.

Hard scientific invariant (Stage A5 fix):
    Compute the full 64-way ``F.softmax(router_logits, dtype=torch.float32, dim=-1)`` FIRST,
    and mask experts AFTER softmax and BEFORE ``topk`` selection inside ``OlmoeTopKRouter``.
    Because OLMoE-1B-7B uses ``norm_topk_prob = False``, injecting ``-inf`` BEFORE softmax
    stripped denominator mass from masked experts and inflated surviving top-8 gating weights
    across all 16 layers. Masking AFTER softmax and BEFORE ``topk`` preserves exact unmasked
    gating weights for surviving experts while still cleanly rerouting masked slots:
      - When ``k_avail >= top_k`` experts remain active in layer ``l``, masked experts are NEVER
        selected and traffic reroutes cleanly to the highest-logit runner-up active expert.
      - Masking off non-top-k experts leaves surviving top-k weights and MLP outputs numerically
        identical to the unmasked model (when ``norm_topk_prob = False``).
      - When ``0 < k_avail < top_k`` experts remain active, only those ``k_avail`` active experts
        are selected and remaining slots are padded with ``OlmoeExperts``'s sentinel index
        ``num_experts`` and weight ``0.0`` (masked experts are never executed, zero NaNs).
      - When ``k_avail == 0`` (e.g., ``all_off_mask()`` floor calibration), all slots use sentinel
        ``num_experts`` and weight ``0.0`` so the MoE block emits exact zeros with zero NaNs.
      - When all experts are active (``all_on_mask()``), the hook returns the original router output
        untouched (bit-for-bit identical to the unhooked model).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from head_census.core.interfaces import CalibrationStats, MaskEvaluator, MaskScore, UnitTopology
from head_census.core.search import top_k_mask_from_ranking
from head_census.science import validate_binary_mask
from head_census.tasks.prose import ProseBatch


@dataclass(frozen=True)
class RoutingFrequencyStats:
    """Intact top-k routing statistics collected strictly on Batch A."""

    selection_counts: np.ndarray  # shape (num_layers, num_experts) int64
    selection_rates: np.ndarray  # shape (num_layers, num_experts) float64, fraction of tokens
    mean_router_probs: np.ndarray  # shape (num_layers, num_experts) float64
    total_tokens: int


@dataclass(frozen=True)
class RankingBaselinePoint:
    """Retention at sparsity level ``k`` for a ranked pruning baseline (routing freq or LOO)."""

    k: int
    score_a: float
    retention_a: float
    score_b: float | None = None
    retention_b: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "score_a": self.score_a,
            "retention_a": self.retention_a,
            "score_b": self.score_b,
            "retention_b": self.retention_b,
        }


@dataclass
class RankingPruningResult:
    """Pruning curve and matched-k Batch B scores for static routing or greedy LOO baselines."""

    method: str
    task_name: str
    working_retention: float
    ranked_units: tuple[int, ...]
    ranking_scores_a: np.ndarray
    curve: list[RankingBaselinePoint]
    sparsest_working_k_a: int | None
    matched_k_points: dict[int, RankingBaselinePoint]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "task_name": self.task_name,
            "working_retention": self.working_retention,
            "ranked_units": list(self.ranked_units),
            "sparsest_working_k_a": self.sparsest_working_k_a,
            "matched_k_points": {str(k): pt.to_dict() for k, pt in self.matched_k_points.items()},
            "curve": [pt.to_dict() for pt in self.curve],
        }


class OLMoEExpertMasker:
    """Attach post-softmax pre-top-k expert masking hooks to every MoE layer of ``OlmoeForCausalLM``.

    Supports ``masking_mode="post_softmax"`` (default, Stage A5 fix preserving unmasked gating
    weights when ``norm_topk_prob=False``) and ``masking_mode="pre_softmax_legacy"`` (strictly
    for before-vs-after diagnostic comparisons on saved Phase 3 masks).
    """

    def __init__(self, model, *, masking_mode: str = "post_softmax") -> None:
        if masking_mode not in ("post_softmax", "pre_softmax_legacy"):
            raise ValueError(
                f"masking_mode must be 'post_softmax' or 'pre_softmax_legacy', got {masking_mode!r}"
            )
        self.model = model
        self.model.eval()
        self.masking_mode = masking_mode
        cfg = self.model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_experts = int(cfg.num_experts)
        self.top_k = int(cfg.num_experts_per_tok)
        self.norm_topk_prob = bool(getattr(cfg, "norm_topk_prob", False))
        self.topology = UnitTopology.uniform(self.num_layers, self.num_experts, unit_prefix="E")
        self.device = next(self.model.parameters()).device
        self.dtype = next(self.model.parameters()).dtype

        self._active_mask_bool: torch.Tensor | None = None  # (num_layers, num_experts)
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

        # Optional telemetry capture for unit testing and routing diagnostics
        self.capture_last_selected: bool = False
        self.last_selected_indices: dict[int, torch.Tensor] = {}
        self.last_selected_weights: dict[int, torch.Tensor] = {}
        self.last_router_probs: dict[int, torch.Tensor] = {}

        self._install_hooks()

    def _install_hooks(self) -> None:
        self.remove_hooks()
        for layer_idx in range(self.num_layers):
            gate = self.model.model.layers[layer_idx].mlp.gate
            self._handles.append(gate.register_forward_hook(self._make_gate_hook(layer_idx)))

    def _make_gate_hook(self, layer_idx: int):
        num_experts = self.num_experts
        top_k = self.top_k
        norm_topk_prob = self.norm_topk_prob

        def gate_hook(_module, _args, output):
            router_logits, router_scores, router_indices = output
            if self._active_mask_bool is None:
                if self.capture_last_selected:
                    self.last_selected_indices[layer_idx] = router_indices.detach().cpu()
                    self.last_selected_weights[layer_idx] = router_scores.detach().cpu()
                    self.last_router_probs[layer_idx] = (
                        F.softmax(router_logits, dtype=torch.float32, dim=-1).detach().cpu()
                    )
                return output

            layer_active = self._active_mask_bool[layer_idx].to(
                device=router_logits.device
            )  # (num_experts,) bool
            k_avail = int(layer_active.sum().item())

            if k_avail == num_experts:
                if self.capture_last_selected:
                    self.last_selected_indices[layer_idx] = router_indices.detach().cpu()
                    self.last_selected_weights[layer_idx] = router_scores.detach().cpu()
                    self.last_router_probs[layer_idx] = (
                        F.softmax(router_logits, dtype=torch.float32, dim=-1).detach().cpu()
                    )
                return output

            if k_avail == 0:
                masked_logits = torch.full_like(router_logits, float("-inf"))
                zero_scores = torch.zeros_like(router_scores)
                sentinel_indices = torch.full_like(router_indices, num_experts)
                if self.capture_last_selected:
                    self.last_selected_indices[layer_idx] = sentinel_indices.detach().cpu()
                    self.last_selected_weights[layer_idx] = zero_scores.detach().cpu()
                    self.last_router_probs[layer_idx] = torch.zeros(
                        router_logits.shape, dtype=torch.float32
                    )
                return masked_logits, zero_scores, sentinel_indices

            k_select = min(top_k, k_avail)
            masked_logits = router_logits.masked_fill(~layer_active.unsqueeze(0), float("-inf"))

            if self.masking_mode == "post_softmax":
                # Stage A5 fix: compute 64-way softmax BEFORE masking so surviving experts retain
                # their exact unmasked gating weights when norm_topk_prob=False, then pick top-k
                # strictly among active experts.
                unmasked_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
                router_probs = unmasked_probs.masked_fill(~layer_active.unsqueeze(0), 0.0)
                _, top_idx = torch.topk(masked_logits, k_select, dim=-1)
                top_vals = unmasked_probs.gather(-1, top_idx)
            else:
                # Legacy Phase 3 behavior (pre-softmax -inf masking) retained only for A5 diffing.
                router_probs = F.softmax(masked_logits, dtype=torch.float32, dim=-1)
                top_vals, top_idx = torch.topk(router_probs, k_select, dim=-1)

            if norm_topk_prob:
                top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)

            if k_select < top_k:
                pad_n = top_k - k_select
                pad_vals = torch.zeros(
                    (top_vals.shape[0], pad_n),
                    device=top_vals.device,
                    dtype=top_vals.dtype,
                )
                pad_idx = torch.full(
                    (top_idx.shape[0], pad_n),
                    num_experts,
                    device=top_idx.device,
                    dtype=top_idx.dtype,
                )
                top_vals = torch.cat([top_vals, pad_vals], dim=-1)
                top_idx = torch.cat([top_idx, pad_idx], dim=-1)

            top_vals = top_vals.to(router_logits.dtype)
            if self.capture_last_selected:
                self.last_selected_indices[layer_idx] = top_idx.detach().cpu()
                self.last_selected_weights[layer_idx] = top_vals.detach().cpu()
                self.last_router_probs[layer_idx] = router_probs.detach().cpu()
            return masked_logits, top_vals, top_idx

        return gate_hook

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def clear_mask(self) -> None:
        self._active_mask_bool = None

    def set_mask(self, mask: np.ndarray | None) -> None:
        if mask is None:
            self.clear_mask()
            return
        checked = validate_binary_mask(mask, self.topology.num_units)
        grid = checked.reshape(self.num_layers, self.num_experts)
        self._active_mask_bool = torch.as_tensor(grid == 1, device=self.device, dtype=torch.bool)

    @torch.no_grad()
    def collect_routing_stats(
        self,
        batches: Iterable[torch.Tensor],
        *,
        micro_batch_size: int = 8,
    ) -> RoutingFrequencyStats:
        """Record intact top-k routing counts and mean softmax probabilities across ``batches``."""
        self.clear_mask()
        counts = torch.zeros((self.num_layers, self.num_experts), dtype=torch.int64)
        prob_sums = torch.zeros((self.num_layers, self.num_experts), dtype=torch.float64)
        total_tokens = 0
        stat_handles: list[torch.utils.hooks.RemovableHandle] = []

        def make_recorder(layer_idx: int):
            def recorder(_module, _args, output):
                router_logits, _scores, router_indices = output
                flat_idx = router_indices.reshape(-1)
                valid = flat_idx[flat_idx < self.num_experts]
                bc = torch.bincount(valid, minlength=self.num_experts).cpu()
                counts[layer_idx] += bc
                probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
                prob_sums[layer_idx] += probs.sum(dim=0, dtype=torch.float64).cpu()

            return recorder

        try:
            for layer_idx in range(self.num_layers):
                gate = self.model.model.layers[layer_idx].mlp.gate
                stat_handles.append(gate.register_forward_hook(make_recorder(layer_idx)))

            for batch in batches:
                bsz = int(batch.shape[0])
                for b0 in range(0, bsz, micro_batch_size):
                    sub = batch[b0 : b0 + micro_batch_size].to(self.device)
                    _ = self.model.model(input_ids=sub, use_cache=False)
                    total_tokens += int(sub.shape[0] * sub.shape[1])
        finally:
            for h in stat_handles:
                h.remove()

        if total_tokens == 0:
            raise ValueError("collect_routing_stats received 0 tokens.")
        counts_np = counts.numpy()
        rates_np = counts_np.astype(np.float64) / float(total_tokens)
        mean_probs_np = prob_sums.numpy() / float(total_tokens)
        return RoutingFrequencyStats(
            selection_counts=counts_np,
            selection_rates=rates_np,
            mean_router_probs=mean_probs_np,
            total_tokens=total_tokens,
        )


class OLMoELMEvaluator(MaskEvaluator):
    """Evaluate binary 1,024-expert masks on any token-chunk task (Code, Math, Prose).

    Uses micro-batching (default ``micro_batch_size=8``) so peak VRAM on RTX 4090 stays well
    under 22 GB in BF16 (~15-17 GB total).
    Primary score: ``-ce_loss`` (higher is better).
    Secondary metrics: ``ce_loss``, ``ppl``, ``kld``, ``top1_agreement``.
    """

    def __init__(
        self,
        masker: OLMoEExpertMasker,
        batch: ProseBatch,
        *,
        task_name: str,
        micro_batch_size: int = 8,
    ) -> None:
        self.masker = masker
        self.topology = masker.topology
        self.task_name = str(task_name)
        self.batch = batch
        self.micro_batch_size = max(1, int(micro_batch_size))
        self._input_ids_cpu = batch.input_ids.contiguous()
        if self._input_ids_cpu.shape[1] < 2:
            raise ValueError("Batch seq_len must be >= 2.")
        self._num_seqs = int(self._input_ids_cpu.shape[0])
        self._seq_len = int(self._input_ids_cpu.shape[1])

        self._embed_device = self.masker.model.model.embed_tokens.weight.device
        self._lm_device = self.masker.model.lm_head.weight.device

        # Precompute intact top-1 tokens and log-prob / entropy chunks on CPU (compact VRAM)
        self._intact_chunks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            self.masker.clear_mask()
            for b0 in range(0, self._num_seqs, self.micro_batch_size):
                sub = self._input_ids_cpu[b0 : b0 + self.micro_batch_size].to(self._embed_device)
                hidden = self.masker.model.model(
                    input_ids=sub, use_cache=False
                ).last_hidden_state[:, :-1, :].to(self._lm_device)
                logits = self.masker.model.lm_head(hidden).float()
                lp = F.log_softmax(logits, dim=-1)
                probs = lp.exp()
                neg_ent = (probs * lp).sum(dim=-1).cpu()
                top1 = logits.argmax(dim=-1).cpu()
                # Store probs in bfloat16 on CPU (~50 MB total) to avoid extra GPU VRAM
                self._intact_chunks.append((probs.to(torch.bfloat16).cpu(), neg_ent, top1))
                del hidden, logits, lp, probs

    @torch.no_grad()
    def evaluate(self, mask: np.ndarray) -> MaskScore:
        checked = self.validate_mask(mask)
        self.masker.set_mask(checked)

        total_nll = 0.0
        total_ce_intact = 0.0
        total_neg_ent = 0.0
        total_agree = 0.0
        total_acc = 0.0
        total_tokens = float(self._num_seqs * (self._seq_len - 1))

        try:
            for chunk_idx, b0 in enumerate(range(0, self._num_seqs, self.micro_batch_size)):
                sub = self._input_ids_cpu[b0 : b0 + self.micro_batch_size].to(self._embed_device)
                targets = sub[:, 1:].contiguous().to(self._lm_device)
                hidden = self.masker.model.model(
                    input_ids=sub, use_cache=False
                ).last_hidden_state[:, :-1, :].to(self._lm_device)
                logits = self.masker.model.lm_head(hidden).float()
                lp = F.log_softmax(logits, dim=-1)

                nll = -lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                total_nll += float(nll.sum().item())

                probs_cpu, neg_ent_cpu, top1_cpu = self._intact_chunks[chunk_idx]
                probs_dev = probs_cpu.to(device=self._lm_device, dtype=torch.float32)
                ce_intact = -(probs_dev * lp).sum(dim=-1)
                total_ce_intact += float(ce_intact.sum().item())
                total_neg_ent += float(neg_ent_cpu.sum().item())
                preds = logits.argmax(dim=-1)
                agree = (preds == top1_cpu.to(self._lm_device)).to(torch.float32)
                total_agree += float(agree.sum().item())
                acc = (preds == targets).to(torch.float32)
                total_acc += float(acc.sum().item())
                del sub, targets, hidden, logits, lp, probs_dev
        finally:
            self.masker.clear_mask()

        ce_loss = total_nll / total_tokens
        ppl = float(math.exp(min(ce_loss, 30.0)))
        kld = max(0.0, (total_neg_ent + total_ce_intact) / total_tokens)
        top1_agree = total_agree / total_tokens
        accuracy = total_acc / total_tokens
        return MaskScore(
            score=-ce_loss,
            metrics={
                "ce_loss": ce_loss,
                "ppl": ppl,
                "kld": kld,
                "accuracy": accuracy,
                "top1_agreement": top1_agree,
            },
        )


def run_ranked_pruning_baseline(
    method: str,
    evaluator_a: MaskEvaluator,
    calibration_a: CalibrationStats,
    ranking_scores_a: np.ndarray,
    *,
    working_retention: float = 0.95,
    evaluator_b: MaskEvaluator | None = None,
    calibration_b: CalibrationStats | None = None,
    eval_k_on_b: Sequence[int] | None = None,
    grid_step: int = 16,
) -> RankingPruningResult:
    """Evaluate a ranking-based pruning baseline (static routing freq or greedy LOO) on A & B.

    Evaluates a coarse grid ``0, grid_step, ..., N`` plus exact local refinement around the first
    crossing of ``working_retention`` and every requested ``eval_k_on_b`` (e.g., ``|m*|``).
    """
    num_units = evaluator_a.num_units
    scores_arr = np.asarray(ranking_scores_a, dtype=np.float64)
    if scores_arr.shape != (num_units,):
        raise ValueError(f"Expected ranking_scores_a shape ({num_units},), got {scores_arr.shape}")

    # Deterministic descending sort (tie-break by ascending unit index)
    order = np.lexsort((np.arange(num_units, dtype=np.int64), -scores_arr))
    ranked_units = tuple(int(u) for u in order)

    req_ks_b = sorted({int(k) for k in (eval_k_on_b or ()) if 0 <= int(k) <= num_units})
    coarse_ks = sorted(
        set(range(0, num_units + 1, max(1, int(grid_step)))) | {0, num_units, *req_ks_b}
    )

    cache_a: dict[int, tuple[float, float]] = {}

    def eval_ks_a(ks: Sequence[int]) -> None:
        todo = [int(k) for k in ks if int(k) not in cache_a]
        if not todo:
            return
        masks = np.stack(
            [top_k_mask_from_ranking(ranked_units, k, num_units) for k in todo], axis=0
        )
        res = evaluator_a.evaluate_batch(masks)
        for k, ms in zip(todo, res, strict=True):
            cache_a[k] = (float(ms.score), float(calibration_a.normalize(ms.score)))

    eval_ks_a(coarse_ks)

    # Locate the first coarse crossing of working_retention and refine exactly in [lo, hi]
    sorted_coarse = sorted(cache_a)
    first_hi: int | None = None
    prev_lo = 0
    for k in sorted_coarse:
        if cache_a[k][1] >= working_retention:
            first_hi = k
            break
        prev_lo = k

    sparsest_k_a: int | None = None
    if first_hi is not None:
        if first_hi - prev_lo <= 1:
            sparsest_k_a = first_hi
        else:
            # Binary search + exact neighborhood scan around the threshold crossing
            lo, hi = prev_lo, first_hi
            while hi - lo > 4:
                mid = (lo + hi) // 2
                eval_ks_a([mid])
                if cache_a[mid][1] >= working_retention:
                    hi = mid
                else:
                    lo = mid
            eval_ks_a(list(range(lo, hi + 1)))
            for k in range(lo, hi + 1):
                if cache_a[k][1] >= working_retention:
                    sparsest_k_a = k
                    break

    ks_to_eval_b = set(req_ks_b)
    if sparsest_k_a is not None and evaluator_b is not None:
        ks_to_eval_b.add(sparsest_k_a)

    cache_b: dict[int, tuple[float, float]] = {}
    if evaluator_b is not None and ks_to_eval_b:
        if calibration_b is None:
            raise ValueError("calibration_b must be provided when evaluator_b is set.")
        ks_b_sorted = sorted(ks_to_eval_b)
        masks_b = np.stack(
            [top_k_mask_from_ranking(ranked_units, k, num_units) for k in ks_b_sorted], axis=0
        )
        res_b = evaluator_b.evaluate_batch(masks_b)
        for k, ms in zip(ks_b_sorted, res_b, strict=True):
            cache_b[k] = (float(ms.score), float(calibration_b.normalize(ms.score)))

    curve: list[RankingBaselinePoint] = []
    point_by_k: dict[int, RankingBaselinePoint] = {}
    for k in sorted(cache_a):
        sc_a, ret_a = cache_a[k]
        sc_b, ret_b = cache_b.get(k, (None, None))
        pt = RankingBaselinePoint(
            k=k,
            score_a=sc_a,
            retention_a=ret_a,
            score_b=sc_b,
            retention_b=ret_b,
        )
        curve.append(pt)
        point_by_k[k] = pt

    matched_k_points = {k: point_by_k[k] for k in sorted(ks_to_eval_b) if k in point_by_k}
    return RankingPruningResult(
        method=method,
        task_name=evaluator_a.task_name,
        working_retention=float(working_retention),
        ranked_units=ranked_units,
        ranking_scores_a=scores_arr,
        curve=curve,
        sparsest_working_k_a=sparsest_k_a,
        matched_k_points=matched_k_points,
    )
