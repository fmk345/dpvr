# Patches

`legacy_collator_label_alignment.patch` reverts the label placement in `LlavaDataCollator` (`src/dpvr/data/__init__.py`). The patch writes labels at unshifted positions, so with left padding the supervised window moves left by the pad length.
Apply it from the repository root with `git apply patches/legacy_collator_label_alignment.patch`, and undo it with `git apply -R`.
With the patch applied and a tokenizer that pads on the left, `test_pad_tokens_masked` and `test_batch_padding_does_not_shift_labels` in `tests/test_collator_labels.py` fail. This is the expected result.
The new LLaVA trainings reported in the paper (three-seed runs, branch-capacity runs, LF combined with compression methods) finished before the alignment fix and are descriptive observations only.
