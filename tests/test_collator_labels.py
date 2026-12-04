"""Unit tests: LlavaDataCollator must mask user-turn tokens in labels.

The fix ensures only ASSISTANT response tokens contribute to the loss,
matching LLaVA-1.5's official preprocess_v1 behaviour.

Run (no GPU required):
    pytest tests/test_collator_labels.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from dpvr.data import LlavaDataCollator


# ---------------------------------------------------------------------------
# Minimal fake processor (no vision model required)
# ---------------------------------------------------------------------------

class _FakeProcessor:
    """Wraps a real tokenizer, stubs out image processing for label tests."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, images, text, return_tensors=None, padding=True,
                 truncation=True, max_length=2048):
        return self.tokenizer(
            text,
            return_tensors=return_tensors,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_SKIP_HINT = (
    "requires the tokenizer of llava-1.5-7b-hf under MODEL_ROOT "
    "(set MODEL_ROOT in .env and fetch the model with "
    "`python scripts/revision/download_assets.py models --only llava-1.5-7b-hf`)"
)


def _get_tokenizer():
    """Load LLaVA tokenizer from local model path; skip with a stated reason if unavailable."""
    from dpvr.utils import load_config, load_paths, resolve_paths
    try:
        cfg = load_config(str(REPO_ROOT / "configs/method/token_diversion.yaml"))
        paths = load_paths()
        cfg = resolve_paths(cfg, paths)
        model_path = cfg["model"]["base_model_path"]
    except Exception as e:
        pytest.skip(f"path roots are not configured ({type(e).__name__}); {_SKIP_HINT}")
    if not Path(model_path).exists():
        pytest.skip(f"model directory {model_path} not found; {_SKIP_HINT}")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_path)


def _make_sample(user_text: str, assistant_text: str) -> dict:
    return {
        "image": None,
        "conversations": [
            {"from": "human", "value": user_text},
            {"from": "gpt",   "value": assistant_text},
        ],
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_assistant_tokens_unmasked():
    """Labels on the assistant response must equal input_ids (not -100)."""
    tokenizer = _get_tokenizer()
    processor = _FakeProcessor(tokenizer)
    collator = LlavaDataCollator(processor, image_base_path="/tmp")

    user_q = "What is the capital of France?"
    asst_a = "Paris."
    batch = [_make_sample(user_q, asst_a)]

    out = collator(batch)
    labels = out["labels"][0]
    input_ids = out["input_ids"][0]

    # At least the answer tokens ("Paris</s>") should be unmasked
    unmasked = (labels != -100).sum().item()
    assert unmasked > 0, "No labels unmasked — assistant response completely masked"

    # Wherever labels != -100, they must equal input_ids
    mask = labels != -100
    assert torch.all(labels[mask] == input_ids[mask]), \
        "Unmasked labels don't match input_ids"


def test_user_tokens_masked():
    """Labels on the user-turn tokens must all be -100."""
    tokenizer = _get_tokenizer()
    processor = _FakeProcessor(tokenizer)
    collator = LlavaDataCollator(processor, image_base_path="/tmp")

    user_q = "Describe this image in detail."
    asst_a = "A cat sitting on a mat."
    batch = [_make_sample(user_q, asst_a)]

    out = collator(batch)
    labels = out["labels"][0]

    # Compute L_p the same way the implementation does: L_a - L_ans.
    # (Tokenizing the prefix instead would be off by one because of
    # trailing-space boundary effects in the LLaMA tokenizer.)
    L_ans = len(tokenizer(f"{asst_a}</s>", add_special_tokens=False,
                          return_tensors="pt").input_ids[0])
    full_text = f"USER: {user_q} ASSISTANT: {asst_a}</s>"
    L_a = len(tokenizer(full_text, add_special_tokens=True,
                        return_tensors="pt").input_ids[0])
    L_p = L_a - L_ans

    # Everything before the assistant answer must be -100
    assert torch.all(labels[:L_p] == -100), \
        f"User-turn tokens at positions 0..{L_p} are not fully masked"


def test_loss_token_count_matches_assistant_length():
    """(labels != -100).sum() should roughly equal the assistant token count."""
    tokenizer = _get_tokenizer()
    processor = _FakeProcessor(tokenizer)
    collator = LlavaDataCollator(processor, image_base_path="/tmp")

    user_q = "What color is the sky?"
    asst_a = "The sky is blue."
    batch = [_make_sample(user_q, asst_a)]

    out = collator(batch)
    labels = out["labels"][0]

    # Count assistant answer tokens (with EOS)
    answer_text = f"{asst_a}</s>"
    answer_ids = tokenizer(answer_text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    expected_unmasked = len(answer_ids)

    actual_unmasked = (labels != -100).sum().item()
    # Allow ±2 tokens for tokenizer boundary effects
    assert abs(actual_unmasked - expected_unmasked) <= 2, (
        f"Expected ~{expected_unmasked} unmasked tokens, got {actual_unmasked}"
    )


def test_multi_turn_both_answers_unmasked():
    """For a 2-turn conversation, both assistant answers must be unmasked."""
    tokenizer = _get_tokenizer()
    processor = _FakeProcessor(tokenizer)
    collator = LlavaDataCollator(processor, image_base_path="/tmp")

    sample = {
        "image": None,
        "conversations": [
            {"from": "human", "value": "What is 1+1?"},
            {"from": "gpt",   "value": "Two."},
            {"from": "human", "value": "And 2+2?"},
            {"from": "gpt",   "value": "Four."},
        ],
    }

    out = collator([sample])
    labels = out["labels"][0]

    unmasked = (labels != -100).sum().item()
    assert unmasked > 0, "Multi-turn: no tokens unmasked"

    # Both "Two." and "Four." should contribute; should be more than a single answer
    answer1_ids = tokenizer("Two.</s>", add_special_tokens=False).input_ids
    answer2_ids = tokenizer("Four.</s>", add_special_tokens=False).input_ids
    min_expected = len(answer1_ids) + len(answer2_ids) - 2  # allow small boundary slack
    assert unmasked >= min_expected, (
        f"Multi-turn: expected at least {min_expected} unmasked, got {unmasked}"
    )


def test_pad_tokens_masked():
    """Padding tokens must remain -100 (batch with different-length sequences)."""
    tokenizer = _get_tokenizer()
    processor = _FakeProcessor(tokenizer)
    collator = LlavaDataCollator(processor, image_base_path="/tmp")

    batch = [
        _make_sample("Short?", "Yes."),
        _make_sample("A much longer user question about the world around us.", "Indeed."),
    ]

    out = collator(batch)
    labels = out["labels"]
    input_ids = out["input_ids"]

    pad_id = tokenizer.pad_token_id
    if pad_id is not None:
        pad_positions = input_ids == pad_id
        assert torch.all(labels[pad_positions] == -100), \
            "Pad token positions have non-(-100) labels"

def test_batch_padding_does_not_shift_labels():
    """With left padding, the supervised window must not shift left.

    L_p and L_a are computed in unpadded text coordinates, so they must be offset by the row's
    pad length before they are written into the left-padded tensor. Without the offset, each
    row's supervised window moves left by pad_len positions: it labels the end of the prompt
    and pad tokens and misses the answer.
    This test uses samples of very different length and asserts, row by row, that the positions
    that are not -100 equal exactly the gold interval plus the pad offset.
    """
    tokenizer = _get_tokenizer()
    processor = _FakeProcessor(tokenizer)
    collator = LlavaDataCollator(processor, image_base_path="/tmp")

    batch = [
        _make_sample("Hi?", "Yes."),
        _make_sample(
            "Please describe in detail what you can see in this picture "
            "and explain every object and its spatial relationship.",
            "A small wooden table stands beside a window, with two red cups "
            "and a folded newspaper resting on its surface.",
        ),
        _make_sample("What is 2+2?", "Four."),
    ]

    out = collator(batch)
    ids, labels = out["input_ids"], out["labels"]
    pad_id = tokenizer.pad_token_id
    W = ids.shape[1]

    pads = []
    for i in range(len(batch)):
        pad = 0
        while pad < W and ids[i, pad] == pad_id:
            pad += 1
        pads.append(pad)
    assert max(pads) > 0, "expected at least one left-padded row"
    assert min(pads) == 0, "expected the longest row to be unpadded"

    for i, sample in enumerate(batch):
        pad = pads[i]

        # true gold intervals (in unpadded coordinates)
        cum, gold = "", []
        for c in sample["conversations"]:
            if c["from"] == "human":
                cum += f"USER: {c['value']} "
            else:
                aend = cum + "ASSISTANT: " + f"{c['value']}</s>"
                L_a = len(tokenizer(aend, add_special_tokens=True).input_ids)
                L_ans = len(tokenizer(f"{c['value']}</s>", add_special_tokens=False).input_ids)
                gold.append((L_a - L_ans, L_a))
                cum = aend

        expected = torch.zeros(W, dtype=torch.bool)
        for (gs, ge) in gold:
            expected[gs + pad:ge + pad] = True
        masked = labels[i] != -100

        assert torch.equal(masked, expected), (
            f"row {i}: unmasked positions differ from gold+pad "
            f"(pad={pad}, masked={int(masked.sum())}, expected={int(expected.sum())})"
        )
        # additionally: answer tokens must be supervised
        for (gs, ge) in gold:
            assert masked[gs + pad:ge + pad].all()
        # pad positions must not be supervised
        assert torch.all(labels[i][:pad] == -100), f"row {i}: pad positions are supervised"
