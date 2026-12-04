"""CPU smoke test of DPVR-LF on a tiny, randomly initialised LLaVA.

Needs no GPU, no pretrained weights, no dataset and no network access.

The other DPVR-LF tests wrap a mocked LLaVA front end. This one builds a genuine
``LlavaForConditionalGeneration`` (CLIP tower + projector + Llama) from a config and
checks, end to end:

  * forward            real image features go through the DPVR-LF routing, logits are finite
  * training step      loss is finite, gradients and optimiser updates touch only the side branch,
                       loss falls over a few steps on a fixed batch
  * KV-cache decode    greedy ``generate(use_cache=True)`` equals ``generate(use_cache=False)``,
                       and the cache holds text-only K/V in the deep text-only layers

Run:  pytest -q tests/test_smoke_cpu_dpvr_lf.py
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
from transformers import CLIPVisionConfig, LlamaConfig, LlavaConfig
from transformers.modeling_utils import PreTrainedModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dpvr.models.modeling_llava import LlavaForConditionalGeneration  # noqa: E402
from dpvr.models.side_branch import build_side_branch, set_branch_trainable  # noqa: E402
from dpvr.models.token_diversion_x3_fusion import (  # noqa: E402
    _DPVR_LF_TEXT_LEN,
    TokenDiversionX3FusionLlava,
)
from dpvr.training.freezing import apply_llava_freeze_strategy  # noqa: E402

IMG_TOKEN, VOCAB, N_LAYERS, SPLIT = 100, 128, 6, 3


def build_tiny_dpvr_lf(fusion_count: int = 1) -> TokenDiversionX3FusionLlava:
    """Same wiring as ``TokenDiversionX3FusionLlava.__init__`` minus ``from_pretrained``."""
    cfg = LlavaConfig(
        vision_config=CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                       num_attention_heads=2, image_size=56, patch_size=14),
        text_config=LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=N_LAYERS,
                                num_attention_heads=4, num_key_value_heads=4, vocab_size=VOCAB,
                                max_position_embeddings=256, eos_token_id=2, pad_token_id=0),
        image_token_index=IMG_TOKEN,
    )
    # The loss code reads llava_model.config.vocab_size. The config.json of a released
    # LLaVA-HF checkpoint has a top-level "vocab_size"; a LlavaConfig built from
    # sub-configs does not, so it is set here.
    cfg.vocab_size = VOCAB
    # The wrapper gets its own config object, as in __init__ (it loads the config
    # separately); sharing one object with the inner model makes transformers reject
    # the attention implementation.
    wrapper_cfg = copy.deepcopy(cfg)
    torch.manual_seed(0)
    llava = LlavaForConditionalGeneration(cfg).float().eval()

    model = TokenDiversionX3FusionLlava.__new__(TokenDiversionX3FusionLlava)
    PreTrainedModel.__init__(model, wrapper_cfg)
    model.llava_model = llava
    model.split_layer, model.vision_depth, model.fusion_count = SPLIT, 1, fusion_count
    model.branch_type = "transformer"
    model.single_transformer = build_side_branch(
        llava.language_model.config, SPLIT, depth=1, branch_type="transformer",
        branch_init="random", source_layers=llava.language_model.layers,
        lora_rank=4, lora_alpha=8.0, dtype=torch.float32,  # build_side_branch defaults to bfloat16; the CPU backbone is fp32
    )
    apply_llava_freeze_strategy(llava, strategy="all_but_single", split_layer=SPLIT,
                                trainable_modules=list(model.single_transformer))
    set_branch_trainable(model.single_transformer, "transformer")
    return model


def make_batch(model, batch: int = 2, n_txt: int = 7, seed: int = 1):
    vc = model.llava_model.config.vision_config
    n_img = (vc.image_size // vc.patch_size) ** 2  # 16 patch tokens
    g = torch.Generator().manual_seed(seed)
    ids = torch.cat([
        torch.ones(batch, 1, dtype=torch.long),
        torch.full((batch, n_img), IMG_TOKEN, dtype=torch.long),
        torch.randint(3, IMG_TOKEN, (batch, n_txt), generator=g),
    ], dim=1)
    labels = ids.clone()
    labels[:, : 1 + n_img] = -100
    return {
        "input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels,
        "pixel_values": torch.randn(batch, 3, vc.image_size, vc.image_size, generator=g),
    }, n_img


def test_forward_with_real_image_features():
    model = build_tiny_dpvr_lf().eval()
    batch, _ = make_batch(model)
    with torch.no_grad():
        out = model(input_ids=batch["input_ids"], pixel_values=batch["pixel_values"],
                    attention_mask=batch["attention_mask"], use_cache=False)
    assert out.logits.shape == (2, batch["input_ids"].shape[1], VOCAB)
    assert torch.isfinite(out.logits).all()
    assert out.past_key_values is None


def test_training_step_updates_only_the_side_branch():
    model = build_tiny_dpvr_lf().train()
    batch, _ = make_batch(model)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    losses = []
    for step in range(8):
        opt.zero_grad()
        out = model(input_ids=batch["input_ids"], pixel_values=batch["pixel_values"],
                    attention_mask=batch["attention_mask"], labels=batch["labels"])
        assert torch.isfinite(out.loss)
        out.loss.backward()
        if step == 0:
            assert any(p.grad is not None and p.grad.abs().sum() > 0
                       for n, p in model.named_parameters() if n.startswith("single_transformer."))
            leaked = [n for n, p in model.named_parameters()
                      if not n.startswith("single_transformer.") and p.grad is not None]
            assert not leaked, leaked[:3]
        opt.step()
        losses.append(out.loss.item())
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert changed and all(n.startswith("single_transformer.") for n in changed), sorted(changed)[:3]
    assert losses[-1] < losses[0], losses


@pytest.mark.parametrize("fusion_count", [1, 2])
def test_kv_cache_decode_matches_recompute(fusion_count):
    model = build_tiny_dpvr_lf(fusion_count).eval()
    batch, n_img = make_batch(model)
    prompt = {k: v for k, v in batch.items() if k != "labels"}
    kw = dict(max_new_tokens=6, do_sample=False, pad_token_id=0, eos_token_id=None)
    with torch.no_grad():
        cached = model.generate(**prompt, use_cache=True, **kw)
        recomputed = model.generate(**prompt, use_cache=False, **kw)
        assert torch.equal(cached, recomputed)
        cache = model(input_ids=prompt["input_ids"], pixel_values=prompt["pixel_values"],
                      attention_mask=prompt["attention_mask"], use_cache=True).past_key_values
    s = prompt["input_ids"].shape[1]
    assert getattr(cache, _DPVR_LF_TEXT_LEN) == s - n_img
    assert cache.get_seq_length(0) == s                  # shallow layer: image + text
    assert cache.get_seq_length(N_LAYERS - 1) == s       # fusion layer: image + text
    if fusion_count == 1:
        assert cache.get_seq_length(SPLIT) == s - n_img  # deep text-only layer: text only
