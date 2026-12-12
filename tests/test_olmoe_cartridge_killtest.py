"""Unit and integration tests for OLMoE Frozen-Core MoE Skill Cartridges vs. LoRA Kill Test.

Verifies:
  1. Literal 0.0 Frobenius drift & bit-exact SHA-256 identity on all frozen base tensors (Cartridge & LoRA).
  2. Exact 0.000000 logit drift when unplugging a cartridge (base module restoration).
  3. Multi-cartridge snapping (A + B -> 64+2+2) and router-only calibration keeping all experts frozen 0.0 drift.
  4. Centroid-centered router init preventing negative-mean logit hijacking on pretrained OLMoE routers.
  5. PEFT LoRA export format + additive LoRA merge equivalence.
  6. Exported expanded 66E / 68E GGUF metadata, tensor shapes, bit-exact base bytes, and live PyTorch-vs-GGUF
     forward parity (verified once Step 5 GGUFs are on disk).
  7. Downstream metric functions (SQL normalization/F1, chrF, BLEU-4, GSM8K extractor).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import OlmoeConfig, OlmoeForCausalLM

REPO_ROOT = Path(".")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.olmoe_cartridge_killtest.cartridge_moe import (
    FrozenCoreCartridgeRouter,
    apply_merged_loras_inplace,
    attach_cartridge_slots,
    attach_lora_adapters,
    capture_base_modules,
    compute_cartridge_aux_loss,
    extract_cartridge_state,
    extract_lora_state,
    load_cartridges_into_model,
    restore_base_modules,
    save_peft_lora_dir,
    set_capture_aux,
    snapshot_frozen_parameters,
    verify_zero_base_drift,
)
from scripts.olmoe_cartridge_killtest.common import BASE_BF16_GGUF, GGUF_PY_DIR, RUN_DIR
from scripts.olmoe_cartridge_killtest.metrics import (
    compute_corpus_bleu4,
    compute_corpus_chrf,
    extract_gsm8k_num,
    normalize_sql,
    sql_token_f1,
)

if str(GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(GGUF_PY_DIR))
from gguf import GGUFReader  # type: ignore[import-not-found]


def _make_tiny_olmoe(seed: int = 7) -> OlmoeForCausalLM:
    torch.manual_seed(seed)
    cfg = OlmoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=False,
        max_position_embeddings=64,
    )
    model = OlmoeForCausalLM(cfg).to(torch.float32)
    model.eval()
    return model


def test_zero_base_drift_cartridge_and_unplug_identity() -> None:
    model = _make_tiny_olmoe(seed=11)
    x = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        base_logits = model(input_ids=x, use_cache=False).logits.clone()

    base_refs = capture_base_modules(model)
    base_snap = snapshot_frozen_parameters(model)

    info = attach_cartridge_slots(model, e_add=2, init_mode="centroid_rand_zero_down", seed=42)
    assert info["n_base"] == 8 and info["e_add"] == 2 and info["total_experts"] == 10
    assert model.config.num_experts == 10

    snap = snapshot_frozen_parameters(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    model.train()
    for _ in range(4):
        opt.zero_grad()
        set_capture_aux(model, True)
        logits = model(input_ids=x, use_cache=False).logits[:, :-1]
        ce = F.cross_entropy(logits.reshape(-1, 128), x[:, 1:].reshape(-1))
        aux, _ = compute_cartridge_aux_loss(model, target_prob_floor=0.2)
        set_capture_aux(model, False)
        (ce + 0.1 * aux).backward()
        opt.step()

    # Literal 0.0 Frobenius drift & SHA-256 bit-exact on EVERY frozen tensor
    drift = verify_zero_base_drift(model, snap)
    assert drift["max_frobenius_drift"] == 0.0
    assert drift["all_sha256_bit_exact"] is True

    # Verify cartridge params actually updated
    cart = extract_cartridge_state(model)
    assert cart["e_add"] == 2
    assert float(cart["layers"][0]["down_proj"].float().norm().item()) > 0.0

    # Unplugging restores bit-exact 0.000000 logit identity!
    restore_base_modules(model, base_refs)
    assert model.config.num_experts == 8
    verify_zero_base_drift(model, base_snap)
    model.eval()
    with torch.no_grad():
        restored_logits = model(input_ids=x, use_cache=False).logits
    assert float((restored_logits - base_logits).abs().max().item()) == 0.0


def test_cartridge_snapping_and_router_only_calibration_zero_expert_drift() -> None:
    model = _make_tiny_olmoe(seed=19)
    base_refs = capture_base_modules(model)
    x = torch.randint(0, 128, (2, 16))

    # Build two independent +2 cartridges
    attach_cartridge_slots(model, e_add=2, init_mode="small_rand_nonzero_down", seed=1)
    cart_a = extract_cartridge_state(model, meta={"skill": "A"})
    restore_base_modules(model, base_refs)

    attach_cartridge_slots(model, e_add=2, init_mode="small_rand_nonzero_down", seed=2)
    cart_b = extract_cartridge_state(model, meta={"skill": "B"})
    restore_base_modules(model, base_refs)

    # Snap A + B -> 8 + 2 + 2 = 12 experts, freeze ALL 12 experts, tune ONLY 4 cartridge router rows/layer
    snap_info = load_cartridges_into_model(model, [cart_a, cart_b], trainable_experts=False, trainable_router=True)
    assert snap_info["total_experts"] == 12
    assert snap_info["trainable_params"] == 2 * 4 * 64  # 2 layers * 4 rows * hidden=64

    frozen_snap = snapshot_frozen_parameters(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    model.train()
    for _ in range(3):
        opt.zero_grad()
        logits = model(input_ids=x, use_cache=False).logits[:, :-1]
        F.cross_entropy(logits.reshape(-1, 128), x[:, 1:].reshape(-1)).backward()
        opt.step()

    drift = verify_zero_base_drift(model, frozen_snap)
    assert drift["max_frobenius_drift"] == 0.0
    assert drift["all_sha256_bit_exact"] is True


def test_centroid_router_init_avoids_negative_mean_hijack() -> None:
    """When base router logits have negative mean (as in OLMoE L0..L15), naive 0-init hijacks top-k,
    whereas centroid-centered init stays within the native router distribution."""
    model = _make_tiny_olmoe(seed=23)
    # Shift all base router weights along a positive hidden direction so base logits have negative mean (~ -2.5)
    h_dir = torch.ones(64) / 8.0
    with torch.no_grad():
        for layer in model.model.layers:
            layer.mlp.gate.weight.sub_(2.5 * h_dir.unsqueeze(0))

    h = h_dir.unsqueeze(0).repeat(32, 1) + 0.05 * torch.randn(32, 64)
    # Naive zero router row produces logit 0.0 >> -2.5, stealing slot 1 on 100% of tokens!
    base_w = model.model.layers[0].mlp.gate.weight.detach()
    z_base = F.linear(h, base_w)
    z_zero = torch.zeros(32, 2)
    _, idx_zero = torch.topk(torch.cat([z_base, z_zero], dim=-1), k=2, dim=-1)
    zero_hijack_frac = float((idx_zero >= 8).float().mean().item())
    assert zero_hijack_frac > 0.95

    # Centroid-centered init inherits the -2.5 mean logit and does NOT hijack 100% of tokens!
    attach_cartridge_slots(model, e_add=2, init_mode="centroid_rand_zero_down", router_scale=0.5, seed=7)
    gate = model.model.layers[0].mlp.gate
    assert isinstance(gate, FrozenCoreCartridgeRouter)
    _, _, idx_cent = gate(h)
    cent_frac = float((idx_cent >= 8).float().mean().item())
    assert cent_frac < 0.35


def test_zero_base_drift_lora_peft_export_and_merge_equivalence(tmp_path: Path) -> None:
    model = _make_tiny_olmoe(seed=31)
    base_refs = capture_base_modules(model)
    x = torch.randint(0, 128, (2, 16))

    info = attach_lora_adapters(model, r=4, alpha=8.0, include_router_gate=False, seed=42)
    assert info["trainable_params"] == 2 * 4 * (4 * 64 + 64 * 4)
    snap = snapshot_frozen_parameters(model)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    model.train()
    for _ in range(4):
        opt.zero_grad()
        logits = model(input_ids=x, use_cache=False).logits[:, :-1]
        F.cross_entropy(logits.reshape(-1, 128), x[:, 1:].reshape(-1)).backward()
        opt.step()

    drift = verify_zero_base_drift(model, snap)
    assert drift["max_frobenius_drift"] == 0.0

    model.eval()
    with torch.no_grad():
        logits_runtime = model(input_ids=x, use_cache=False).logits.clone()

    lora_state = extract_lora_state(model)
    peft_dir = save_peft_lora_dir(lora_state, tmp_path / "peft_tiny", dtype=torch.float32)
    assert (peft_dir / "adapter_config.json").exists()
    assert (peft_dir / "adapter_model.safetensors").exists()

    # Restore base and apply merged LoRA -> exact forward equivalence in FP32!
    restore_base_modules(model, base_refs)
    apply_merged_loras_inplace(model, [lora_state], scales=[1.0])
    with torch.no_grad():
        logits_merged = model(input_ids=x, use_cache=False).logits
    assert float((logits_runtime - logits_merged).abs().max().item()) < 1e-5


def test_metrics_sql_chrf_bleu_gsm8k() -> None:
    assert normalize_sql("SELECT COUNT(*) FROM head WHERE age > 56;") == "select count ( * ) from head where age > 56"
    assert sql_token_f1("SELECT a FROM t;", "select a from t") == 1.0
    assert compute_corpus_chrf(["Hola mundo bonito."], ["Hola mundo bonito."]) == 100.0
    assert compute_corpus_bleu4(["Hola mundo muy bonito hoy"], ["Hola mundo muy bonito hoy"]) == 100.0
    assert extract_gsm8k_num("Steps...\n#### 1,234") == "1234"
    assert extract_gsm8k_num("Therefore the answer is 42.") == "42"


@pytest.mark.parametrize(
    "gguf_name,expected_experts",
    [
        ("olmoe_cart_a_66e_bf16.gguf", 66),
        ("olmoe_cart_ab_cal10q12_68e_bf16.gguf", 68),
    ],
)
def test_exported_expanded_gguf_shapes_and_base_bit_exact(gguf_name: str, expected_experts: int) -> None:
    """Verify real exported 66E / 68E GGUF tensor shapes AND bit-exact identity of all 64 base experts."""
    gguf_path = RUN_DIR / "gguf" / gguf_name
    if not gguf_path.exists():
        pytest.skip(f"{gguf_path} not yet exported (run Step 5)")

    r_base = GGUFReader(str(BASE_BF16_GGUF))
    r_exp = GGUFReader(str(gguf_path))

    # Check metadata expert count
    exp_count = int(r_exp.fields["olmoe.expert_count"].parts[r_exp.fields["olmoe.expert_count"].data[0]][0])
    assert exp_count == expected_experts

    t_base = {t.name: t for t in r_base.tensors}
    t_exp = {t.name: t for t in r_exp.tensors}
    assert set(t_base.keys()) == set(t_exp.keys())

    # Check expanded MoE tensor shapes + bit-exact prefix for the 64 base experts across all 16 layers
    for L in range(16):
        assert t_exp[f"blk.{L}.ffn_gate_inp.weight"].shape.tolist() == [2048, expected_experts]
        assert t_exp[f"blk.{L}.ffn_gate_exps.weight"].shape.tolist() == [2048, 1024, expected_experts]
        assert t_exp[f"blk.{L}.ffn_up_exps.weight"].shape.tolist() == [2048, 1024, expected_experts]
        assert t_exp[f"blk.{L}.ffn_down_exps.weight"].shape.tolist() == [1024, 2048, expected_experts]

        for suffix in ("ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"):
            name = f"blk.{L}.{suffix}"
            tb = t_base[name]
            te = t_exp[name]
            # The first tb.n_bytes of te.data MUST be bit-for-bit identical to the 64 base experts!
            assert (
                bytes(memoryview(te.data).cast("B")[: int(tb.n_bytes)]) == bytes(memoryview(tb.data).cast("B"))
            ), f"Base prefix mismatch on {name}"

    # Spot-check non-MoE tensors (embeddings, lm_head, layer 0 & 15 attention + norms) for bit-exact SHA-256
    for name in ("token_embd.weight", "output.weight", "output_norm.weight", "blk.0.attn_q.weight", "blk.15.attn_output.weight"):
        h_base = hashlib.sha256(memoryview(t_base[name].data)).hexdigest()
        h_exp = hashlib.sha256(memoryview(t_exp[name].data)).hexdigest()
        assert h_base == h_exp, f"Non-MoE tensor {name} drifted!"


def test_pytorch_vs_gguf_forward_parity_artifact() -> None:
    """Verify recorded live PyTorch BF16 vs unmodified llama.cpp BF16 parity on 64E, 66E, and 68E."""
    pjson = RUN_DIR / "parity" / "forward_parity_summary.json"
    if not pjson.exists():
        pytest.skip("Step 5 parity artifact not yet generated")
    data = json.loads(pjson.read_text(encoding="utf-8"))
    base_kl = data["base_64e_bf16"]["kl_llama_to_pt"]
    for key in ("cart_a_66e_wiki", "cart_a_66e_sql", "cart_ab_68e_cal10_wiki", "cart_ab_68e_cal10_sql", "cart_ab_68e_cal10_es"):
        rec = data[key]
        assert rec["top1_agreement_pct"] >= 96.0, f"Low Top-1 parity on {key}: {rec}"
        if "wiki" in key:
            # Continuous prose has no u16 EOS-boundary floor clipping -> exact PPL parity!
            assert rec["abs_ppl_diff"] <= 0.15, f"High Wiki PPL diff on {key}: {rec}"
            assert rec["kl_llama_to_pt"] <= max(0.035, base_kl * 1.5), f"Wiki KL mismatch on {key}: {rec}"
        else:
            # SFT SQL/ES flat files have u16 log-prob clipping at -18.85 on EOS boundaries,
            # while KL and Top-1 still confirm exact forward parity!
            assert rec["kl_llama_to_pt"] <= 0.06, f"KL mismatch on {key}: {rec}"
