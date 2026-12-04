"""LoRA baseline: ``generate()`` must be able to receive ``logits_to_keep``.

Symptom without it: lmms-eval generation raises
``Tensors must have same number of dimensions: got 2 and 3``.
Cause: ``GenerationMixin`` decides whether ``logits_to_keep`` is supported from
``inspect.signature(forward)`` (``_supports_logits_to_keep()``). If the wrapper
``LoRALlava.forward`` does not declare it, ``generate()`` does not set the default 1, the base
``prepare_inputs_for_generation`` passes ``logits_to_keep=None``, and
``hidden_states[:, None, :]`` gives the logits an extra dimension.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dpvr.models.lora_baseline import LoRALlava  # noqa: E402


def test_lora_forward_declares_logits_to_keep():
    params = inspect.signature(LoRALlava.forward).parameters
    assert "logits_to_keep" in params
    assert params["logits_to_keep"].default == 0


def test_forward_passes_logits_to_keep_to_inner_model():
    # No model is built: only the pass-through logic is checked, with a fake inner model that captures kwargs.
    import torch

    class Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = {}

        def forward(self, **kw):
            self.seen = kw
            return kw

    obj = object.__new__(LoRALlava)  # skip __init__ (it would load the 7B weights)
    torch.nn.Module.__init__(obj)
    obj.llava_model = Inner()
    sentinel = torch.tensor([0])
    out = obj.forward(input_ids=torch.tensor([1]), logits_to_keep=sentinel)
    assert out["logits_to_keep"] is sentinel
