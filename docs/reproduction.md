# Reproduction guide

This guide lists the steps for re-running the experiments of the paper "Dual-Path Vision Token Routing: Decoupling Visual and Textual Depth in Multimodal Decoders". `docs/paper_map.md` says which command produces which table or figure. All commands run from the repository root.

Tables 8 and 9 and the probes are cheap. The accuracy tables need many GPU hours (Section 9). A step that needs a GPU says so.

## 1. What runs without a GPU

These steps need neither GPU, model weights nor network access, apart from installing the packages.

| Command | What it does |
|---|---|
| `pytest -q tests/test_smoke_cpu_dpvr_lf.py` | Builds a tiny, randomly initialised LLaVA, wraps it as DPVR-LF and checks the forward pass, one training step (only the side branch changes) and cached against uncached greedy decoding. |
| `pytest -q tests` | The full unit-test suite on small synthetic models. |
| `python scripts/revision/analytic_flops.py` | Prints the analytic FLOPs table (Tables 2 and 8 of the paper). |
| `python scripts/revision/check_env.py --skip gpu --skip paths --skip imports` | Compares the installed package versions with `requirements-lock.txt`. |
| `python scripts/revision/verify_results.py` | Recomputes the hashes of the files in `results/` and compares the stored metrics with the manifest. |

The collator tests (`tests/test_collator_labels.py`, `tests/test_collator_multimodal_labels.py`) are skipped unless the tokenizer of `llava-1.5-7b-hf` is found under `MODEL_ROOT`. They need only the tokenizer and processor files of that model, not its weights (Section 3). They check the label placement described in Section 10.

The first import of `torch` and `transformers` can take several minutes on a slow or networked file system. On such a machine the smoke test spends almost all of its time on imports.

## 2. Environment

The paper's results use Python 3.10, PyTorch 2.9.0 with CUDA 12.8, Transformers 4.57.1 and lmms-eval 0.5.0. `requirements-lock.txt` pins the versions. `pyproject.toml` states lower bounds only and keeps `transformers` below 5.

```bash
conda create -n dpvr python=3.10 -y
conda activate dpvr
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-lock.txt -c requirements-lock.txt
pip install -c requirements-lock.txt -e ".[eval,train-8bit,analysis,dev]"
```

The extras are: `eval` (lmms-eval 0.5.0 and the packages its Qwen2.5-VL handler needs), `train-8bit` (bitsandbytes, required by the configurations with `optim: paged_adamw_8bit`, among them the three 13B DPVR-LF configurations), `analysis` (matplotlib, for the probe plots) and `dev` (pytest and ruff). The tests of the evaluation scripts call `pytest.importorskip("lmms_eval")` and are skipped when lmms-eval is missing.

To check an installation against the lock file:

```bash
python scripts/revision/check_env.py --skip gpu --skip paths --skip imports
```

Without `--skip` the script also checks the GPUs, the path roots and the presence of models and data, and exits with status 1 when a required item is missing.

## 3. Paths, models and data

All locations come from four environment variables, read from `.env` in the repository root. `configs/paths.yaml`, copied from `configs/paths.yaml.example`, overrides them.

```bash
cp .env.example .env
```

Edit `.env` and set:

| Variable | Meaning |
|---|---|
| `DATA_ROOT` | Training data (`llava-1.5-665k-instructions/`) and, by default, the benchmarks (`benchmarks/`). |
| `MODEL_ROOT` | Hugging Face format models, for example `llava-1.5-7b-hf/`. |
| `CKPT_ROOT` | Trained checkpoints and the run directories of the queue runner. |
| `BENCH_ROOT` | Optional. Benchmark root, default `${DATA_ROOT}/benchmarks`. |
| `HF_ENDPOINT` | Optional. Hugging Face endpoint. Leave it empty to use huggingface.co. |

The scripts read the roots on start-up and stop with an error when `DATA_ROOT`, `MODEL_ROOT` or `CKPT_ROOT` is unset.

List what the download script fetches, then fetch it:

```bash
python scripts/revision/download_assets.py --list
python scripts/revision/download_assets.py models benchmarks llava665k
```

You can restrict a download to single items with `--only`, for example `python scripts/revision/download_assets.py models --only llava-1.5-7b-hf`, and preview with `--dry-run`. The models are `llava-1.5-7b-hf`, `llava-1.5-13b-hf`, `Qwen2.5-VL-7B-Instruct`, `llava-v1.6-mistral-7b-hf` and `InternVL3-8B-hf`, plus two reference weights that only `check_weight_provenance.py` uses. The benchmarks are POPE, MME, MMBench (English and Chinese), ScienceQA, SEED-Bench and BLINK. `llava665k` fetches the training JSON only.

After downloading the benchmarks, compare their sample counts with the ones behind the paper's numbers:

```bash
python scripts/revision/download_assets.py --verify --out runs/assets.json
```

The expected counts are POPE 9000, MME 2374, MMBench-EN and MMBench-CN 4329 each, ScienceQA 2017, SEED-Bench 17990 and BLINK 1901. The command prints one line per benchmark, writes the same report to the `--out` file and exits with an error when a count differs. A different count means that numbers are not comparable with the paper's.

The images of the training data come from their original hosts:

```bash
bash scripts/download_llava_images.sh "$DATA_ROOT/llava-1.5-665k-instructions"
python scripts/prepare_data.py
```

`prepare_data.py` counts the image files named in the training JSON and stops when more than 5% are missing. The data collator silently replaces an image that cannot be opened with a gray 336 by 336 image, so run this check before training.

Two steps of the download script need a manual check against the upstream LLaVA instructions (`https://github.com/haotian-liu/LLaVA`, section "Visual Instruction Tuning"):

- OCR-VQA. The script downloads the Hugging Face dataset `howard-hou/OCR-VQA`. That dataset holds only parquet files under `data/` and no `images/` folder, so the script does not create `${DATA_ROOT}/llava-1.5-665k-instructions/ocr_vqa/images/`. The 80,000 images have to be placed there as `.jpg` files by other means. The upstream instructions point to a Google Drive download script for them.
- Visual Genome. The script requests `images1.zip` and `images2.zip` from `https://cs.stanford.edu/people/rak248/VG_100K_2/`. The upstream instructions name the two parts `images.zip` and `images2.zip`. Confirm that `vg/VG_100K` and `vg/VG_100K_2` are filled after the download.

`prepare_data.py` shows the share of missing images, so run it after these steps.

Only the processor and tokenizer files of `llava-1.5-7b-hf` are needed for the collator tests. If you have no use for the weights yet, download just those small files from `llava-hf/llava-1.5-7b-hf` into `${MODEL_ROOT}/llava-1.5-7b-hf/`.

## 4. Training

Training uses `scripts/train.py`, a YAML configuration from `configs/method/` and optional `key.path=value` overrides.

```bash
# DPVR-LF on LLaVA-1.5-7B (s = 18, d = 1, K = 1), one GPU, seed 42 (the default of configs/_base.yaml)
python scripts/train.py --config configs/method/token_diversion_x3_fusion.yaml

# The three seeds of the paper (output name as in jobs/E9.yaml)
python scripts/train.py --config configs/method/token_diversion_x3_fusion.yaml \
    seed=1 training.output_subdir=revision/E9/lf7b_s18_seed1
```

The 7B recipe is one epoch over the image-bearing subset of LLaVA-665k, effective batch size 4 (four examples per step on one GPU), learning rate 1e-4 with cosine decay and 3% warmup, bf16 and gradient checkpointing, with the backbone frozen (`all_but_single`). The loader prints `Filtered 40688 text-only entries (624610 remaining).`, and one epoch takes 156153 optimizer steps. The paper reports 24.8 hours per run on one GPU (Appendix A.2). The run needs a bf16-capable GPU. `scripts/train.py` cannot run on a CPU with the default configuration.

Setting `seed` changes the model initialisation and the data order together (`data_seed` follows `seed`). The trained model is written to `${CKPT_ROOT}/<training.output_subdir>`, together with `training_config.json`, which the evaluation script reads.

Other methods use the same entry point:

| Method | Configuration | Notes |
|---|---|---|
| DPVR-LF, LLaVA-1.5-7B | `configs/method/token_diversion_x3_fusion.yaml` | The default. Side-branch variants of Table 5 are overrides (Section 7). |
| DPVR-LF, LLaVA-1.5-13B | `configs/method/token_diversion_x3_fusion_13b_split{24,28,34}_d1.yaml` | Batch 1 per device with four accumulation steps, paged 8-bit AdamW (extra `train-8bit`). |
| DPVR-LF, Qwen2.5-VL-7B | `configs/method/token_diversion_x3_fusion_qwen25vl.yaml` | Four GPUs with `torchrun`, see below. |
| DPVR-PC | `configs/method/token_diversion.yaml` | |
| DPVR-KV | `configs/method/token_diversion_substitution.yaml` | The paper reports no accuracy row for it. |
| LoRA baseline | `configs/method/lora.yaml` | |

Qwen2.5-VL-7B-Instruct trains on four GPUs with one example each, which keeps the effective batch size at 4. The paper's model uses the split layer `s = 22`. The shipped configuration and the job file default to `s = 16`, so set the value explicitly:

```bash
torchrun --standalone --nproc_per_node 4 scripts/train.py \
    --config configs/method/token_diversion_x3_fusion_qwen25vl.yaml \
    method.split_layer=22 training.output_subdir=revision/E6/qwen25vl_lf_s22
```

The paper reports 13.5 hours on four GPUs for this run (Appendix A.2).

## 5. Accuracy evaluation

`scripts/revision/eval_lmms.py` is the single entry point. It writes the lmms-eval output to `<out>/lmms` and a flat `<out>/summary.json` with every metric and the run metadata. The protocol is lmms-eval 0.5.0, batch size 1, bf16, no sample limit and `use_cache=False`, through the `dpvr_hf` plugin (LLaVA) or the `dpvr_qwen25vl` plugin (Qwen2.5-VL). `--tasks eight` selects the seven tasks that give the paper's eight metrics. `--backbone auto` picks the handler from the base model name or the checkpoint.

```bash
# vanilla LLaVA-1.5-7B
python scripts/revision/eval_lmms.py --checkpoint none --tasks eight --out runs/vanilla7b

# a trained checkpoint
python scripts/revision/eval_lmms.py --checkpoint "$CKPT_ROOT/revision/E9/lf7b_s18_seed1" \
    --tasks eight --out runs/eval_seed1

# a training-free method from a configuration (here VTW at s = 20)
python scripts/revision/eval_lmms.py --method_config configs/method/vtw.yaml \
    --override method.split_layer=20 --tasks eight --out runs/vtw7b_s20

# 13B and Qwen2.5-VL: name the base model
python scripts/revision/eval_lmms.py --checkpoint none --base_model llava-1.5-13b-hf \
    --tasks eight --out runs/vanilla13b
python scripts/revision/eval_lmms.py --checkpoint none --base_model Qwen2.5-VL-7B-Instruct \
    --tasks eight --out runs/qwen_vanilla
```

Add `--dry-run` to any call to prepare the task files and print the lmms-eval command without running it, and `--limit N` for a quick check on N samples per task. A dry run still needs the path roots, and without `--dry-run` the script stops when the benchmark data or the model is missing.

Each run uses one GPU. The queue records of the original runs on NVIDIA H20-3e cards give wall times of about 1.6 to 4.6 hours for most 7B evaluations, up to about 12 hours for some 7B and 13B evaluations, and about 7.5 hours for each Qwen2.5-VL-7B evaluation. The long times include runs that shared a node with other jobs. Treat these figures as rough orders of magnitude, since they depend on the GPU, on the other load and on the file system.

Evaluation scores can be compared with the paper's only when the sample counts match (`download_assets.py --verify`, Section 3).

Accuracy numbers also depend on the decoding path. The paper's numbers use `use_cache=False`, the default of `--use_cache`. Do not pass `--use_cache True` when comparing with the tables (Section 10).

## 6. Job files and the queue runner

`jobs/E*.yaml` list the commands of each experiment group (`docs/paper_map.md` Section 3). `scripts/revision/run_queue.py` expands a job file, assigns GPUs, starts jobs when their dependencies have finished and records logs and a `DONE` marker per job under `${CKPT_ROOT}/revision_runs/<experiment>/<job>/` (change the root with `--run_root`). Running the same command again skips finished jobs. Run it in a terminal multiplexer, because it returns only when every job has finished.

Print the expanded jobs first:

```bash
python scripts/revision/run_queue.py jobs/E9.yaml --gpus 0-7 --dry-run
```

| Job file | Content | GPUs per job | Command |
|---|---|---|---|
| `jobs/E9.yaml` | Three seeds of 7B DPVR-LF: training and evaluation | 1 | `python scripts/revision/run_queue.py jobs/E9.yaml --gpus 0-7` |
| `jobs/E10.yaml` | Side-branch variants: training and evaluation | 1 | `python scripts/revision/run_queue.py jobs/E10.yaml --gpus 0-7` |
| `jobs/E3_vtw.yaml` | Vanilla and VTW evaluations, 7B and 13B | 1 | `python scripts/revision/run_queue.py jobs/E3_vtw.yaml --gpus 0-7` |
| `jobs/E3_baselines.yaml` | FastV, PyramidDrop, PruMerge, VisionZip evaluations | 1 | `python scripts/revision/run_queue.py jobs/E3_baselines.yaml --gpus 0-7` |
| `jobs/E4.yaml` | Freeze-image and identity-fusion evaluations | 1 | `python scripts/revision/run_queue.py jobs/E4.yaml --gpus 0-7` |
| `jobs/E6.yaml` | Qwen2.5-VL: vanilla evaluation, smoke run, training (4 GPUs), evaluation | 1 or 4 | `python scripts/revision/run_queue.py jobs/E6.yaml --gpus 0-7 --set split=22` |
| `jobs/E7.yaml` | DPVR-LF with token reduction, inference on a trained checkpoint | 1 | `python scripts/revision/run_queue.py jobs/E7.yaml --gpus 0-7 --set lf7b_ckpt=<checkpoint dir>` |
| `jobs/E12.yaml` | Re-evaluation of the legacy checkpoints | 1 | `python scripts/revision/run_queue.py jobs/E12.yaml --gpus 0-2` |

The job files give each job a `min_free_gb`: the queue starts a job on a GPU only when that GPU has at least that much memory free and little memory in use (`--busy_mb`). A job that needs a GPU waits until one qualifies. `--only NAME` runs single jobs, and `--set NAME=VALUE` overrides a variable of the job file. A job whose variable is still `REQUIRED` (`lf7b_ckpt` in `jobs/E7.yaml`, `prov_ckpt` in `jobs/E0.yaml`) is marked failed with a message that asks for `--set`. The jobs `lat7b_lf_fastv_k2_r{0.5,0.25}` of `jobs/E7.yaml` are latency runs that no table uses.

`jobs/E12.yaml` expects the legacy run directories under `${CKPT_ROOT}/legacy/`. They are not distributed, so these jobs fail without them (the others in the file still run). `scripts/revision/find_ckpt.py <run dir>` prints the checkpoint directory that the job would evaluate.

To collect the small output files of a queue run into one folder, use `python scripts/revision/collect_results.py --out runs/collected`. Add `--run_root <dir>` if the runs are not under `${CKPT_ROOT}/revision_runs`.

## 7. Training-free methods, side-branch variants and compositions

Training-free evaluations (VTW, freeze-image, identity fusion) take the split layer, and for identity fusion the fusion count, as overrides of a method configuration:

```bash
python scripts/revision/eval_lmms.py --method_config configs/method/freeze_image.yaml \
    --override method.split_layer=18 --tasks eight --out runs/freeze7b_s18
python scripts/revision/eval_lmms.py --method_config configs/method/lf_no_branch.yaml \
    --override method.split_layer=18 --override method.fusion_count=2 --tasks eight --out runs/nobranch7b_s18_k2
```

The 13B VTW rows of Table 3 add `--override model.base_model=llava-1.5-13b-hf --base_model llava-1.5-13b-hf` (see `jobs/E3_vtw.yaml`).

Side-branch variants (Table 5) train with overrides of the default configuration. For example, a rank-16 LoRA branch and a two-block branch:

```bash
python scripts/train.py --config configs/method/token_diversion_x3_fusion.yaml seed=1 \
    method.branch_type=lora method.lora_rank=16 method.lora_alpha=32 \
    training.output_subdir=revision/E10/lf7b_s18_lora16_f1.0
python scripts/train.py --config configs/method/token_diversion_x3_fusion.yaml seed=1 \
    method.vision_depth=2 training.output_subdir=revision/E10/lf7b_s18_depth2_f1.0
```

`jobs/E10.yaml` holds all variants. The variable `frac` (default 1.0) sets `data.subset_fraction`. Table 5 uses 1.0.

Token-reduction baselines and the compositions with a trained LF checkpoint (Table 6) are evaluated with `jobs/E3_baselines.yaml` and `jobs/E7.yaml` (Section 6). FastV, for example:

```bash
python scripts/revision/eval_lmms.py --method_config configs/method/fastv_tf.yaml \
    --override method.params.keep_ratio=0.5 --override method.params.score=last \
    --tasks eight --out runs/fastv7b_k2_r0.5_last
```

## 8. Probes, timing and analytic FLOPs

### Probes (Tables 7 and 12, Figures 5 and 6)

`scripts/revision/saturation.py` computes adjacent-layer cosine, residual ratio, text-to-image attention mass and logit-lens KL on 500 samples of the LLaVA-665k mixture (seed 0) and writes `summary.json` with per-layer medians, interquartile ranges and the transition indices. It needs one GPU and the models under `MODEL_ROOT`. Probing a model other than the LLaVA-1.5 models needs those models in HF format (Section 3).

```bash
python scripts/revision/saturation.py --model llava-1.5-7b-hf --n_samples 500 --split 18 --out runs/probes/llava15_7b
# pooled image tokens (576 -> 144)
python scripts/revision/saturation.py --model llava-1.5-7b-hf --image_grid 12x12 --n_samples 500 --out runs/probes/7b_g12x12
python scripts/revision/compare_saturation.py "LLaVA-1.5-7B=runs/probes/llava15_7b" --normalize --out runs/probes/compare
```

`jobs/E2.yaml` (five backbones) and `jobs/E8.yaml` (pooled tokens) run all probes. In the recorded runs each probe took between about 2 minutes and 18 minutes on one GPU. The probe of Qwen2.5-VL uses `--max_pixels 640*28*28` by default, which differs from the training and evaluation image budget. The paper states this.

### Latency and generation (Tables 8 and 9, Figure 7)

Both scripts build the model from a configuration with a randomly initialised side branch and use synthetic inputs, so they need a GPU and the model configuration under `MODEL_ROOT`, but no trained checkpoint. They stop without CUDA. Run them alone on an otherwise idle card.

```bash
# prefill latency: 10 warm-up and 100 timed forward passes, use_cache=False
python scripts/revision/bench_latency.py --vanilla --base_model llava-1.5-7b-hf \
    --batch 1 --n_txt 128 --out runs/lat7b_vanilla_b1/latency.json
python scripts/revision/bench_latency.py --config configs/method/token_diversion_x3_fusion.yaml \
    --batch 1 --n_txt 128 --out runs/lat7b_lf_s18_k1_b1/latency.json

# generation: forced 64 and 256 new tokens, 2 warm-up and 5 timed repetitions
python scripts/revision/bench_generate.py --config configs/method/token_diversion_x3_fusion.yaml \
    --use_cache true --new_tokens 64,256 --out runs/gen7b_lf_s18_cache_true/generate.json
```

A trailing `method.fusion_count=2` selects `K = 2` (`bench_latency.py` takes `key=value` overrides after its options). The job files `jobs/E5.yaml` (latency) and `jobs/E1.yaml` (generation) hold all settings of Tables 8 and 9. `bench_generate.py` takes `--use_cache true` or `--use_cache false`. Each job takes a few minutes. The queue asks for a card with 70 GB free, which suits the 80 GB or larger cards of the paper. Absolute times depend on the GPU and the software. The paper used an NVIDIA H20-3e. Percentage changes between configurations on one card are the comparable quantity.

### Analytic FLOPs (Tables 2 and 8)

```bash
python scripts/revision/analytic_flops.py --out runs/analytic_flops.json
```

The script needs no GPU. It reads the model dimensions from `${MODEL_ROOT}/<model>-hf/config.json` when a model is present and falls back to built-in LLaVA-1.5 presets otherwise (`--n_img 576 --n_txt 128 --attention dense` are the defaults of the paper). For LLaVA-1.5-7B it prints, among other rows, `dpvr_lf` at `s = 18`, `K = 1` with -29.0% total FLOPs, `lf_no_branch` with -31.4% and `vtw` at `s = 20` with -29.0%. The 13B rows are -27.8%, -19.8% and -7.9% for `s = 24, 28, 34`.

## 9. GPU requirements

| Task | GPUs | Notes |
|---|---|---|
| Tests, smoke test, analytic FLOPs, environment check | 0 | |
| 7B DPVR-LF training | 1 | About 24.8 hours per run in the paper. bf16 and gradient checkpointing. The queue asks for 60 GB free. |
| 13B DPVR-LF training | 1 | One example per device with four accumulation steps and 8-bit AdamW. No 13B training run is reported in the paper (the 13B LF checkpoint is a legacy one). |
| Qwen2.5-VL-7B DPVR-LF training | 4 | `torchrun`, one example per GPU. About 13.5 hours in the paper. |
| Accuracy evaluation | 1 per run | Roughly 2 to 5 hours for most 7B runs and up to about 12 hours for the longest 7B and 13B runs in the recorded queue (Section 5). About 7.5 hours for Qwen2.5-VL-7B. |
| Probes | 1 | Minutes per backbone. |
| Latency and generation benchmarks | 1, idle | Minutes per job. |

The recorded wall times are from the original runs, include start-up and saving, and are not a guarantee.

## 10. Known pitfalls

- **Qwen2.5-VL split layer.** The paper trains and evaluates Qwen2.5-VL with `s = 22`. `configs/method/token_diversion_x3_fusion_qwen25vl.yaml` and `jobs/E6.yaml` default to `s = 16`, which is the 18/32 depth ratio of the 7B LLaVA run applied to 28 layers. Pass `--set split=22` to the queue runner, or `method.split_layer=22` to `scripts/train.py`. The default output directory of the configuration (`.../qwen25vl_lf_s16`) then no longer matches the split, so also set `training.output_subdir`.
- **No cache in accuracy evaluation.** All accuracy numbers use `use_cache=False`. `eval_lmms.py` defaults to it. The Qwen2.5-VL routing wrapper has no cache path and always recomputes the full prefix.
- **Decoding with DPVR-LF on LLaVA.** The LLaVA implementation supports heterogeneous per-layer key/value caches. Prefill stores full-sequence keys and values in the shallow and fusion layers and text-only keys and values in the intervening layers, and cached greedy decoding matches uncached decoding on the tiny test model (`tests/test_smoke_cpu_dpvr_lf.py`, `tests/test_x3_fusion_kv_cache.py`). The paper's cache measurements (Table 9) show lower time to first token and slightly slower cached decoding and total generation than the vanilla model, and these runs use synthetic inputs and a random branch. They are not evidence about speed or accuracy of trained checkpoints under `use_cache=True`. LF accuracy in the paper was not measured with the cache.
- **Training label placement.** The LLaVA data collator in this repository places the assistant labels correctly for left-padded batches. The new LLaVA training runs of the paper (the three seeds, the branch study and the LF checkpoints behind the compression compositions) finished before this correction and show the earlier placement, in which the supervised window shifts left by the pad length. The paper reports them as descriptive observations. `patches/legacy_collator_label_alignment.patch` restores the earlier placement (`git apply patches/legacy_collator_label_alignment.patch`, undo with `git apply -R`). With the patch applied, the regression test `test_batch_padding_does_not_shift_labels` in `tests/test_collator_labels.py` fails, which is expected. These tests run only when the tokenizer of `llava-1.5-7b-hf` is under `MODEL_ROOT`. The Qwen2.5-VL collator is a separate one.
- **Weight provenance.** The model builder replaces the language-model layers and the projector of `llava-1.5-7b-hf` with the original Vicuna weights and the stage-1 projector only if `llama_subdir` and `projector_subdir` (see `configs/_base.yaml`) exist under `MODEL_ROOT`. The paper starts from the packaged LLaVA-1.5 HF weights. Do not create those directories under the default names. `python scripts/revision/check_weight_provenance.py --checkpoint <checkpoint dir>` reports which weights a checkpoint started from.
- **SEED-Bench size.** The paper's 7B and 13B numbers use the full SEED-Bench test split of 17,990 questions and report `seed_image`. Check the count with `download_assets.py --verify`.
- **Offline evaluation.** `eval_lmms.py` sets `HF_DATASETS_OFFLINE=1` and `HF_HUB_OFFLINE=1` unless they are already set, so models and benchmarks must be downloaded beforehand.
- **Trained checkpoints.** Checkpoints are not distributed. Rows that need one (`docs/paper_map.md`) require a new training run, and its scores will differ from the printed ones.
