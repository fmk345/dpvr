# Paper-to-code map

This file connects each table and figure of the paper "Dual-Path Vision Token Routing: Decoupling Visual and Textual Depth in Multimodal Decoders" to the code, configuration, job file, entry script and result files behind it. Table and figure numbers are the ones printed in the paper (Tables 10 to 13 are in the appendix). Section numbers also refer to the paper.

## 1. Conventions

- Paths are relative to the repository root.
- "Method key" is the value of `method.name` in a configuration file. `dpvr.models.build_model` looks the key up in the method registry (`src/dpvr/models/registry.py`).
- The paper uses the symbols `s` (number of shared shallow decoder layers), `d` (number of side-branch blocks), `K` (number of final full-sequence fusion layers) and `L` (decoder depth). Layer indices are zero-based.
- Result files live in `results/<experiment id>/<run>/`. Section 3 defines the experiment ids. `results/README.md` explains how the files were prepared, and `results/INDEX.md` lists them file by file.
- A status describes which links of the chain code, configuration, job file, entry script and result file exist in this repository. It does not say that a run was repeated.
  - FULL: every link is present, the result files cover every printed value, and the row can be produced from this repository with public models and data (training included where the row is a trained model).
  - PARTIAL: code and result files are present, but part of the item cannot be produced from this repository alone, for example because a legacy checkpoint is needed. A letter in brackets points to a note in Section 5 that gives the reason, a usage requirement or a caveat.
  - MISSING: the item is not in this repository.
- No script in this repository writes the LaTeX tables or draws the figures. Section 6 lists what exists instead.

## 2. Terminology

| Paper term | Meaning | Code identifier | Location |
|---|---|---|---|
| DPVR-LF | Late fusion. Image states bypass layers `s` to `L-K-1`, text runs alone, and the last `K` layers see both. | Method key `token_diversion_x3_fusion`, class `TokenDiversionX3FusionLlava`. Qwen2.5-VL: key `token_diversion_x3_fusion_qwen25vl`, class `TokenDiversionX3FusionQwen25VL`. | `src/dpvr/models/token_diversion_x3_fusion.py`, `src/dpvr/models/token_diversion_x3_fusion_qwen.py` |
| DPVR-PC | Per-layer copy. Image positions are overwritten with the branch output before every deep layer. | Key `token_diversion`, class `TokenDiversionLlava`. It is also the method assumed for a checkpoint whose saved configuration has no method name. | `src/dpvr/models/token_diversion.py`, `src/dpvr/models/checkpoint_io.py` |
| DPVR-KV | Key/value substitution. Image keys and values stay as context, image queries and feed-forward updates are omitted. The paper reports no accuracy row for it. | Key `token_diversion_substitution`, class `TokenDiversionSubstitutionLlava`. | `src/dpvr/models/token_diversion_substitution.py` |
| VTW | Visual token withdrawal after layer `s`, training-free. | Key `vtw`, class `VTWLlava`. | `src/dpvr/models/training_free.py` |
| Freeze-image | Full layers run, and image states are restored to their layer-`s` value after each later layer. Training-free. | Key `freeze_image`, class `FreezeImageLlava`. Job names `freeze7b_s*`. | `src/dpvr/models/training_free.py` |
| IB-LF, identity fusion | LF graph with the side branch replaced by the identity. Training-free. | Key `lf_no_branch`, class `LFNoBranchLlava`. Job names `nobranch7b_s18_k*`. | `src/dpvr/models/training_free.py` |
| Side branch, `B_theta` | Trainable module that processes the image rows. | Attribute `single_transformer` (state-dict prefix `single_transformer.`), builder `build_side_branch`. | `src/dpvr/models/side_branch.py` |
| `s`, split layer | Number of shared shallow decoder layers. | `method.split_layer` | method configs, `--override method.split_layer=...` |
| `d` | Number of side-branch blocks. | `method.vision_depth` | method configs |
| `K` | Number of final fusion layers. | `method.fusion_count` (default 1). | method configs |
| T, M, L16, L64 | Branch type: one Transformer block, a residual SwiGLU MLP, LoRA on a frozen copied block with rank 16 or 64. | `method.branch_type` = `transformer`, `mlp`, `lora`. `method.lora_rank` and `method.lora_alpha` are 16 and 32 for L16, 64 and 128 for L64. | `src/dpvr/models/side_branch.py`, `jobs/E10.yaml` |
| Random, copied | Branch initialised randomly or from backbone layer `s`. | `method.branch_init` = `random`, `layer`. | `src/dpvr/models/side_branch.py` |
| D2 | Two-block Transformer branch. | `method.vision_depth=2`. | `jobs/E10.yaml` |
| Frozen base | All backbone weights frozen, only the branch trains. | `method.freeze_strategy: all_but_single`. | `src/dpvr/training/freezing.py` |
| LoRA (r = 16) baseline | Whole-backbone LoRA adapter baseline. | Key `lora`, class `LoRALlava`. | `src/dpvr/models/lora_baseline.py` |
| FastV, PD, PM, VZ | Local re-implementations of FastV, PyramidDrop, PruMerge and VisionZip. | Key `reduced`, class `ReducedVanillaLlava`, selected by `method.reduction` = `fastv`, `pdrop`, `prumerge`, `visionzip`. Parameters are under `method.params`. | `src/dpvr/models/token_reduction.py` |
| LF + FV, PM, VZ | A trained LF checkpoint combined with a reduction method. | Key `lf_reduced`, class `ReducedLFLlava`, checkpoint in `method.checkpoint`. | `src/dpvr/models/token_reduction.py` |
| Probes, visual saturation | Adjacent-layer cosine, residual ratio, text-to-image attention mass, logit-lens KL. | Module `dpvr.analysis.saturation`. Keys in `per_layer` of a probe `summary.json`: `cos_img`, `cos_txt`, `resid_img`, `resid_txt`, `attn`, `attn_last`, `kl_img`, `kl_txt`. | `src/dpvr/analysis/saturation.py` |
| Image-KL transition | Layer index found by the operational detector on the median KL curve. | `transitions.kl_img.median_curve` in a probe `summary.json`, function `detect_transition`. | `src/dpvr/analysis/saturation.py` |
| Pooled image tokens | Average pooling of the projected image features: 576, 288, 144, 36 tokens. | `--image_grid` = `24x24`, `12x24`, `12x12`, `6x6`. | `scripts/revision/saturation.py` |
| Eight metrics, six-metric mean | POPE, MME-P, MME-C, MMB-EN, MMB-CN, SQA, SEED-I, BLINK. The six-metric mean leaves out both MME columns. | Task names `pope`, `mme`, `mmbench_en`, `mmbench_cn`, `scienceqa`, `seedbench`, `blink`. The group name `eight` selects all of them. | `scripts/revision/eval_lmms.py`, `configs/lmms_tasks/` |
| lmms-eval plugins | Evaluation handlers for routed checkpoints. | `dpvr_hf`, `dpvr_qwen25vl`. | `src/dpvr/lmms_plugin/models/` |
| Image-bearing subset | Training records that contain an image. The loader removes the others and prints the count. The paper reports 40,688 removed and 624,610 retained of 665,298. | `load_raw_dataset`, `data.subset_fraction`. | `src/dpvr/data/__init__.py` |
| Assistant-target alignment error | Label placement of the LLaVA data collator for left-padded or truncated sequences (Section 5.3). | `LlavaDataCollator`. See the README and `patches/`. | `src/dpvr/data/__init__.py` |
| `use_cache=False` | No key/value cache reuse in accuracy evaluation. | `--use_cache False`, the default of `eval_lmms.py`. | `scripts/revision/eval_lmms.py` |
| Analytic FLOPs | Closed-form matrix-multiply count from model dimensions. The module names the LF route `dpvr_lf`. That name is local to the module and is not a registry key. | `prefill_flops`, `saving_table`. | `src/dpvr/profiling/analytic_flops.py`, `scripts/revision/analytic_flops.py` |

The identifier `x3` in `token_diversion_x3_fusion` is historical. It does not encode the fusion count. `K` is set by `method.fusion_count`.

Metric keys in a result `summary.json` (table value = key value times 100, except MME):

| Table column | Task entry | Key |
|---|---|---|
| POPE | `pope_local` | `pope_accuracy,none` |
| MME-P | `mme_local` | `mme_perception_score,none` |
| MME-C | `mme_local` | `mme_cognition_score,none` |
| MMB-EN | `mmbench_en_local` | `accuracy,none` |
| MMB-CN | `mmbench_cn_local` | `accuracy,none` |
| SQA | `scienceqa_local` | `mc_accuracy,none` |
| SEED-I | `seedbench_local` | `seed_image,none` |
| BLINK | `blink_local` | `accuracy,none` |

## 3. Experiment ids

The ids E0 to E12 name groups of runs. They appear in the job file names (`jobs/E<n>*.yaml`), in the run directories written by the queue runner (`${CKPT_ROOT}/revision_runs/E<n>/<job>/`) and in the result folders (`results/E<n>/<job>/`). There is no E11.

The paper text uses two of them. E9 is the three-seed training study of the 7B DPVR-LF model (seeds 1, 2 and 3; `jobs/E9.yaml`). E10 is the side-branch study (`jobs/E10.yaml`). Every other id is used only in this repository.

| Id | Content | Job file | Paper items |
|---|---|---|---|
| E0 | Environment and acceptance checks: weight provenance, benchmark sample counts, vanilla re-evaluation, a latency run and a 50-step training smoke run. | `jobs/E0.yaml` | none (supporting checks) |
| E1 | Generation benchmark: time to first token, decoding cost and total time, with and without the key/value cache. | `jobs/E1.yaml` | Table 9, Figure 7 |
| E2 | Probes on five backbones. | `jobs/E2.yaml` | Table 7, Figure 5 |
| E3 | Training-free evaluations on vanilla LLaVA-1.5: the vanilla models and VTW in `jobs/E3_vtw.yaml`, FastV, PyramidDrop, PruMerge and VisionZip in `jobs/E3_baselines.yaml`. | `jobs/E3_vtw.yaml`, `jobs/E3_baselines.yaml` | Tables 1 to 3, 6, 11, 13, Figures 3 and 4 |
| E4 | Freeze-image and identity-fusion (IB-LF) controls on LLaVA-1.5-7B. | `jobs/E4.yaml` | Tables 2 and 13, Figure 4 |
| E5 | Analytic FLOPs and prefill latency. | `jobs/E5.yaml` | Tables 2 and 8 |
| E6 | Qwen2.5-VL-7B-Instruct: vanilla evaluation, DPVR-LF training and evaluation. `jobs/E6_split.yaml` compares three split layers on 10% of the training data. | `jobs/E6.yaml`, `jobs/E6_split.yaml` | Table 4, Figure 3 (the `E6_split` job file is not used for a paper item) |
| E7 | Trained DPVR-LF combined with token reduction, inference only. | `jobs/E7.yaml` | Table 6 |
| E8 | Probes with pooled image tokens. | `jobs/E8.yaml` | Table 12, Figure 6 |
| E9 | Three-seed training study of the 7B DPVR-LF model (`s = 18`, `K = 1`, seeds 1, 2, 3) and its evaluation. | `jobs/E9.yaml` | Tables 1, 2, 6 (seed 1), 10, Figures 3 and 4 |
| E10 | Side-branch study on the 7B model (`s = 18`, `K = 1`, seed 1). | `jobs/E10.yaml` | Table 5 |
| E12 | Re-evaluation of the legacy checkpoints (7B LoRA and DPVR-PC, 13B DPVR-PC and DPVR-LF). | `jobs/E12.yaml` | Tables 1 and 3, Figure 3 |

The E9 checkpoints and the E10 reference checkpoint are separate training runs, even where they share seed 1 and the same configuration.

## 4. Tables

Entry scripts: `scripts/train.py` for training, `scripts/revision/eval_lmms.py` for accuracy, `scripts/revision/bench_latency.py` and `scripts/revision/bench_generate.py` for timing, `scripts/revision/saturation.py` for probes, `scripts/revision/analytic_flops.py` for FLOPs. `scripts/revision/run_queue.py` runs a job file. Commands are in `docs/reproduction.md`.

| Paper | Content | Code | Config | Job file | Entry scripts | Result files | Status |
|---|---|---|---|---|---|---|---|
| Table 1 `tab:main7b` | LLaVA-1.5-7B accuracy: vanilla, LoRA, PC, LF (mean and sample SD over seeds 1 to 3) | `src/dpvr/models/token_diversion_x3_fusion.py`, `src/dpvr/models/lora_baseline.py`, `src/dpvr/models/token_diversion.py` | `configs/method/token_diversion_x3_fusion.yaml`. The LoRA and PC checkpoints keep their own saved configuration. | `jobs/E9.yaml`, `jobs/E3_vtw.yaml` (`vanilla7b`), `jobs/E12.yaml` (`lora7b`, `pc7b_s18`) | `scripts/train.py`, `scripts/revision/eval_lmms.py` | `results/E9/eval_seed{1,2,3}`, `results/E3/vanilla7b`, `results/E12/lora7b`, `results/E12/pc7b_s18` | PARTIAL (A, B) |
| Table 2 `tab:controls` | Structural controls at `s = 18` with analytic cost | `src/dpvr/models/training_free.py`, `src/dpvr/profiling/analytic_flops.py` | `configs/method/vtw.yaml`, `configs/method/freeze_image.yaml`, `configs/method/lf_no_branch.yaml`, `configs/method/token_diversion_x3_fusion.yaml` | `jobs/E3_vtw.yaml`, `jobs/E4.yaml`, `jobs/E5.yaml` (`analytic_flops`), `jobs/E9.yaml` | `scripts/revision/eval_lmms.py`, `scripts/revision/analytic_flops.py` | `results/E3/{vanilla7b,vtw7b_s18,vtw7b_s20}`, `results/E4/{freeze7b_s18,nobranch7b_s18_k1}`, `results/E9/eval_seed{1,2,3}`, `results/E5/analytic_flops/analytic_flops.json` | PARTIAL (A) |
| Table 3 `tab:main13b` | LLaVA-1.5-13B accuracy: vanilla, PC, LF, VTW at `s = 24, 28, 34` | `src/dpvr/models/training_free.py`, `src/dpvr/models/token_diversion.py`, `src/dpvr/models/token_diversion_x3_fusion.py` | `configs/method/vtw.yaml` with `model.base_model=llava-1.5-13b-hf`. LF recipe: `configs/method/token_diversion_x3_fusion_13b_split24_d1.yaml`. | `jobs/E3_vtw.yaml` (`vanilla13b`, `vtw13b_s{24,28,34}`), `jobs/E12.yaml` (`pc13b_s28`, `lf13b_s24_cache_False`) | `scripts/revision/eval_lmms.py` | `results/E3/{vanilla13b,vtw13b_s24,vtw13b_s28,vtw13b_s34}`, `results/E12/{pc13b_s28,lf13b_s24_cache_False}` | PARTIAL (C, D) |
| Table 4 `tab:qwen` | Qwen2.5-VL-7B-Instruct: vanilla and LF (`s = 22`, `K = 1`) | `src/dpvr/models/token_diversion_x3_fusion_qwen.py`, `src/dpvr/models/routing.py`, `src/dpvr/data/qwen.py` | `configs/method/token_diversion_x3_fusion_qwen25vl.yaml` | `jobs/E6.yaml` | `scripts/train.py` (4 processes), `scripts/revision/eval_lmms.py` | `results/E6/vanilla_eval`, `results/E6/eval` | FULL (E) |
| Table 5 `tab:branches` | Side-branch variants T, M (random and copied), T copied, L16, L64, two-block branch (two runs) | `src/dpvr/models/side_branch.py`, `src/dpvr/models/token_diversion_x3_fusion.py` | `configs/method/token_diversion_x3_fusion.yaml` with `method.branch_type`, `method.branch_init`, `method.lora_rank`, `method.lora_alpha`, `method.vision_depth` overrides | `jobs/E10.yaml` | `scripts/train.py`, `scripts/revision/eval_lmms.py` | `results/E10/eval_{ref,mlp,mlp_layerinit,layerinit,lora16,lora64}_f1.0`, `results/E10/eval_depth2_f1.0_A`, `results/E10/eval_depth2_f1.0_B` | PARTIAL (A, F) |
| Table 6 `tab:composition` | Compression baselines and LF with compression (7B, E9 seed 1) | `src/dpvr/models/token_reduction.py` | `configs/method/fastv_tf.yaml`, `pdrop.yaml`, `prumerge.yaml`, `visionzip.yaml`, `lf_fastv.yaml`, `lf_prumerge.yaml` (all under `configs/method/`) | `jobs/E3_baselines.yaml`, `jobs/E7.yaml`, `jobs/E9.yaml` | `scripts/revision/eval_lmms.py` | `results/E3/{fastv7b_k2_r0.5_last,fastv7b_k2_r0.25_last,pdrop7b,prumerge7b,visionzip7b_64,visionzip7b_128,visionzip7b_192}`, `results/E7/{lf7b_fastv_k2_r0.5,lf7b_fastv_k2_r0.25,lf7b_prumerge,lf7b_visionzip_64}`, `results/E9/eval_seed1` | PARTIAL (A, G) |
| Table 7 `tab:saturation-summary` | Probe transition indices for five backbones | `src/dpvr/analysis/saturation.py` | none (command-line flags) | `jobs/E2.yaml` | `scripts/revision/saturation.py` | `results/E2/{llava15_7b,llava15_13b,llava16_mistral_7b,qwen25vl_7b,internvl3_8b}/summary.json` | FULL |
| Table 8 `tab:compute` | Prefill latency, analytic FLOPs, peak memory | `src/dpvr/profiling/analytic_flops.py`, `src/dpvr/models/token_diversion_x3_fusion.py` | `configs/method/token_diversion_x3_fusion.yaml` (with `method.fusion_count=k`), `configs/method/token_diversion_x3_fusion_13b_split{24,28,34}_d1.yaml` | `jobs/E5.yaml` | `scripts/revision/bench_latency.py`, `scripts/revision/analytic_flops.py` | `results/E5/lat{7b,13b}_*/latency.json`, `results/E5/analytic_flops/analytic_flops.json` | FULL (H) |
| Table 9 `tab:prefill-decode` | First-token and decoding cost, cache on and off | `src/dpvr/models/token_diversion_x3_fusion.py` | `configs/method/token_diversion_x3_fusion.yaml`, `configs/method/token_diversion_x3_fusion_13b_split{24,28}_d1.yaml` | `jobs/E1.yaml` | `scripts/revision/bench_generate.py` | `results/E1/gen{7b,13b}_*_cache_{true,false}/generate.json` | FULL (H) |
| Table 10 `tab:seed-revision` | Per-seed results of the 7B LF model | as Table 1 | as Table 1 | `jobs/E9.yaml` | `scripts/train.py`, `scripts/revision/eval_lmms.py` | `results/E9/eval_seed{1,2,3}` | PARTIAL (A) |
| Table 11 `tab:fastv-sensitivity` | FastV retention ratio and query-scoring variant | `src/dpvr/models/token_reduction.py` | `configs/method/fastv_tf.yaml` | `jobs/E3_baselines.yaml` | `scripts/revision/eval_lmms.py` | `results/E3/fastv7b_k2_r{0.5,0.25}_{last,mean}` | FULL |
| Table 12 `tab:token-transitions` | Transition index against pooled image-token count | `src/dpvr/analysis/saturation.py` | none | `jobs/E8.yaml` | `scripts/revision/saturation.py` | `results/E8/{7b,13b}_g{24x24,12x24,12x12,6x6}/summary.json` | FULL |
| Table 13 `tab:control-sweeps` | Full VTW, freeze-image and IB-LF sweeps on the 7B model | `src/dpvr/models/training_free.py` | `configs/method/vtw.yaml`, `configs/method/freeze_image.yaml`, `configs/method/lf_no_branch.yaml` | `jobs/E3_vtw.yaml`, `jobs/E4.yaml` | `scripts/revision/eval_lmms.py` | `results/E3/vtw7b_s{8,12,16,18,20,24}`, `results/E4/freeze7b_s{8,12,16,18,20,24,28}`, `results/E4/nobranch7b_s18_k{1,2,3,4}` | FULL |

No script in this repository writes the LaTeX of these tables. Each table cell is the value of the metric key listed in Section 2 from the result file, scaled and rounded as described in Section 7. `scripts/revision/verify_results.py` is a verification script, not a generator: it recomputes the hashes of the files in `results/` and checks that the metric values stored in `results/manifest.json` equal the values in the corresponding result files.

## 5. Notes on the table status

The letters in the status column refer to these notes.

- A. The trained LLaVA columns (LF, and the LF columns of the branch and composition tables) come from new LLaVA training runs. These runs finished before the label-placement correction described in `README.md`, so the paper reports their scores as descriptive observations (Section 5.3). The trained checkpoints are not distributed. A new training run with this repository uses the corrected collator, and `patches/legacy_collator_label_alignment.patch` restores the earlier label placement. Scores of a new run do not have to equal the printed ones.
- B. The 7B LoRA and DPVR-PC rows come from legacy checkpoints that were trained before this code base. Their training configurations are not part of this repository. `jobs/E12.yaml` re-evaluates them when their run directories are placed under `${CKPT_ROOT}/legacy/`. The paper states that the original training implementation of these checkpoints is incompletely documented (Section 5.3).
- C. Table 3: PC (`s = 28`) and LF (`s = 24`) are legacy 13B checkpoints (as in B). No configuration for the 13B PC checkpoint (`s = 28`) is included. For LF, `configs/method/token_diversion_x3_fusion_13b_split24_d1.yaml` records the recipe of Appendix A.1 (one example per device, four accumulation steps, paged 8-bit AdamW). The paper notes that the original execution commit and data manifest of that checkpoint are absent, so a run of this file is not a reproduction of the legacy checkpoint.
- D. The summary file `results/E3/vtw13b_s24/summary.json` agrees with the printed VTW `s = 24` column. The raw lmms-eval output of that run was not archived, so its values cannot be traced to a run directory.
- E. Table 4: the shipped Qwen2.5-VL configuration and `jobs/E6.yaml` default to `s = 16`. The paper's model uses `s = 22`. Run the job with `--set split=22`, or pass `method.split_layer=22` and a matching `training.output_subdir` to `scripts/train.py`.
- F. Table 5: the job file writes one directory `eval_depth2_f1.0`. The paper reports two separate runs of that evaluation, stored here as `results/E10/eval_depth2_f1.0_A` (first run, column D2-A) and `results/E10/eval_depth2_f1.0_B` (rerun, column D2-B). The other columns are, in order: T random `eval_ref_f1.0`, M random `eval_mlp_f1.0`, M copied `eval_mlp_layerinit_f1.0`, T copied `eval_layerinit_f1.0`, L16 `eval_lora16_f1.0`, L64 `eval_lora64_f1.0`.
- G. Table 6: the LF-plus-compression columns need a trained 7B LF checkpoint, passed as `--set lf7b_ckpt=<checkpoint dir>` to `jobs/E7.yaml`. The paper uses the E9 seed-1 checkpoint. The LF plus VisionZip-64 column is configured through `configs/method/lf_prumerge.yaml` with the overrides `method.reduction=visionzip`, `method.params.dominant=54`, `method.params.contextual=10` and `method.params.keep_cls=True`.
- H. Tables 8 and 9 time configuration-built models with a randomly initialised branch on synthetic inputs, as the paper states. Absolute times depend on the GPU; the paper used one NVIDIA H20-3e. The latency and generation jobs ask the queue runner for a card with at least 70 GB free (`min_free_gb: 70`), and each should run alone on its card.

## 6. Figures

The figure files (vector PDF and SVG) belong to the paper and are not part of this repository. This repository contains no script that draws them. The table lists the result files each data figure is made from.

| Paper | Figure file | Content | Data source in this repository | Status |
|---|---|---|---|---|
| Figure 1 | `routing_overview` | Layer allocation of vanilla and DPVR-LF in LLaVA-1.5-7B (schematic; block widths are not latency estimates) | none, drawing | MISSING (drawing, no data) |
| Figure 2 | `routing_revision` | Computation graphs of vanilla, PC, KV and LF for `L = 32`, `s = 18` | none, drawing. The graphs are implemented in `src/dpvr/models/` (Section 2). | MISSING (drawing, no data) |
| Figure 3 | `benchmark_changes` | LF minus vanilla for each metric and backbone. 7B: mean of seeds 1 to 3, error bars are the sample SD. 13B and Qwen: single runs. | 7B: `results/E9/eval_seed{1,2,3}` and `results/E3/vanilla7b`. 13B: `results/E12/lf13b_s24_cache_False` and `results/E3/vanilla13b`. Qwen: `results/E6/eval` and `results/E6/vanilla_eval`. | PARTIAL (data present, plotting code missing) |
| Figure 4 | `split_sensitivity` | POPE and SEED-image against the split layer for VTW and freeze-image, with the vanilla reference and the LF marker at `s = 18` | `results/E3/vtw7b_s{8,12,16,18,20,24}`, `results/E4/freeze7b_s{8,12,16,18,20,24,28}`, `results/E3/vanilla7b`, `results/E9/eval_seed{1,2,3}` | PARTIAL (data present, plotting code missing) |
| Figure 5 | `probe_trajectories` | Cosine, text-to-image attention mass and logit-lens KL by layer, LLaVA-1.5-7B (top) and Qwen2.5-VL-7B (bottom). Lines are medians and bands are interquartile ranges over 500 examples. | `results/E2/llava15_7b/summary.json` and `results/E2/qwen25vl_7b/summary.json`, keys `per_layer.{cos_img,cos_txt,attn,attn_last,kl_img,kl_txt}.{median,q25,q75}` | PARTIAL (data present, plotting code missing) |
| Figure 6 | `token_budget` | Image-KL transition against the pooled image-token count, as layer index and as normalised depth | `results/E8/{7b,13b}_g{24x24,12x24,12x12,6x6}/summary.json`, key `transitions.kl_img.median_curve` | PARTIAL (data present, plotting code missing) |
| Figure 7 | `efficiency_breakdown` | Total generation time for 64 and 256 new tokens and time to first token, cache enabled, batch size 1 | `results/E1/gen{7b,13b}_{vanilla,lf_s18,lf_s24}_cache_true/generate.json`, keys `by_length.{64,256}.total_ms.mean` and `ttft_ms.mean`. LF uses `s = 18` for 7B and `s = 24` for 13B. | PARTIAL (data present, plotting code missing) |

Figures 5 and 6 have a partial counterpart in the code. `scripts/revision/saturation.py` writes a quick-look `saturation.pdf` for each run (needs matplotlib, extra `analysis`), and `scripts/revision/compare_saturation.py` writes an overlay PDF and a Markdown table of transition layers. Their layout differs from the paper figures.

## 7. Conventions behind the printed numbers

- Accuracy cells are the metric values in the result files (Section 2), multiplied by 100 for the percentage metrics and left unscaled for MME, rounded to two decimals.
- Standard deviations over training seeds (Tables 1 and 2) are sample standard deviations over seeds 1 to 3 (`n = 3`, ddof = 1) of the unrounded values.
- Table 8 reports the mean and the sample standard deviation of 100 timed forward passes after 10 warm-up passes (`bench_latency.py`, `latency_ms.mean` and `latency_ms.std`). Peak memory is `peak_mem_gb`. The change in latency is relative to the vanilla row with the same batch size.
- Table 9 reports the mean and the population standard deviation (ddof = 0) of 5 repetitions after 2 warm-up runs (`bench_generate.py`). TTFT is the time of a one-token generation call. The decoding cost D is `(T - TTFT) / (new tokens - 1)`, computed from the two separately measured means (`decode_ms_per_token`).
- Analytic FLOPs (Tables 2 and 8) come from `scripts/revision/analytic_flops.py` with dense attention, 576 image tokens and 128 text tokens. The count includes the vision encoder, the projector and a language head over all positions. Matrix multiplications are counted, and normalisation, RoPE, nonlinearities and softmax are not.
- Transition indices (Tables 7 and 12) are zero-based decoder-layer indices of the median curve over 500 samples drawn with seed 0. The parenthesised value divides the index by the number of layers.

## 8. Scope of the released results

- Trained checkpoints are not distributed. The trained columns (LF in Tables 1, 2, 4, 5, 6, 10 and the LF markers in Figures 3 and 4) can be recomputed only after the corresponding training job has been run again, and the legacy checkpoints of Tables 1 and 3 are not available.
- Rows without a trained model need only the public base models and benchmarks: vanilla, VTW, freeze-image and IB-LF in Tables 1 to 3 and 13, the compression baselines in Tables 6 and 11, and the probes in Tables 7 and 12 (with Figures 5 and 6). Tables 8 and 9 and Figure 7 need no trained checkpoint either, because they time models built from a configuration.
- Per-example predictions and raw lmms-eval logs are not part of the repository. The result files hold the aggregated metrics and the run settings.
