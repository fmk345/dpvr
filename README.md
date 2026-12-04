# DPVR: Dual-Path Vision Token Routing

This repository holds the code for the paper "Dual-Path Vision Token Routing: Decoupling Visual and Textual Depth in Multimodal Decoders" by Siyuan Liu, Mingkuan Feng, Hengshan Guo and Jinyang Wu. The paper is under review at Pattern Recognition.

## Method

In LLaVA-style decoders, projected image features and text tokens pass through the same decoder layers. DPVR-LF (Dual-Path Vision Token Routing with Late Fusion) separates the depth that each modality traverses. A shared multimodal prefix of `s` layers runs on the full sequence. At layer `s`, the image rows go through a trainable side branch of `d` blocks, while the text rows continue through the frozen decoder layers `s` to `L-K-1` alone. The last `K` layers run on the full sequence again, with the image rows starting from the branch output. The split is fixed and shared across examples. No learned router selects tokens. The vision encoder, the projector, the embeddings, the shared layers, the fusion layers and the language head keep their pretrained weights, and only the side branch is trained.

```
        image + text tokens (one interleaved sequence)
                          |
          layers 0 .. s-1   frozen, image + text
                          |
        split into image rows and text rows at layer s
            |                                    |
   side branch B_theta                   layers s .. L-K-1
   d trainable blocks                    frozen, text rows only
   (image rows only)                             |
            |                                    |
            +------------------+-----------------+
                               |
          layers L-K .. L-1   frozen, K fusion layers, image + text
          (image rows start from the branch output)
                               |
                  final norm + language head
```

For LLaVA-1.5-7B (`L = 32`) the paper uses `s = 18`, `d = 1`, `K = 1`. Image positions then bypass 13 of the 32 backbone layers (layers 18 to 30) and meet the text again in layer 31. The paper compares DPVR-LF with three direct controls: visual token withdrawal (VTW), freezing the image states (freeze-image) and an identity branch with late fusion (IB-LF). It also describes two earlier routing graphs, per-layer copy (DPVR-PC) and key/value substitution (DPVR-KV); the paper reports an accuracy row for PC and none for KV. Further parts of the paper cover side-branch variants, token-reduction baselines and their combination with DPVR-LF, probes of layerwise representations, and a second backbone (Qwen2.5-VL-7B-Instruct).

Key numbers from the paper (576 image tokens, 128 text tokens):

- Counted FLOPs: DPVR-LF (`s = 18`, `K = 1`) on LLaVA-1.5-7B lowers the total by 29.0%. Training-free withdrawal at `s = 20` lowers it by 29.0% and identity fusion at `s = 18` by 31.4%.
- Training-free accuracy on LLaVA-1.5-7B: withdrawal at `s = 20` gives POPE 85.46 and SEED-image 65.45, identity fusion at `s = 18` gives 85.43 and 65.44, and the vanilla model gives 85.36 and 65.45.
- Measured prefill latency on one NVIDIA H20-3e at batch size 1: 94.36 ms for the vanilla model and 70.78 ms for DPVR-LF, a 25.0% reduction. The measurement uses synthetic inputs and a randomly initialised branch.
- Cached generation: time to first token falls from 97.18 to 73.75 ms, while total generation time is slightly higher (1.034 s against 1.041 s for 64 new tokens, 3.893 s against 3.958 s for 256).

The accuracy tables report eight metrics: POPE, MME-P, MME-C, MMB-EN, MMB-CN, SQA, SEED-I and BLINK. The scope of the trained-model results is described under "Known limitations".

## Installation

The paper's results use Python 3.10, PyTorch 2.9.0 (CUDA 12.8), Transformers 4.57.1 and lmms-eval 0.5.0. `requirements-lock.txt` pins these versions.

```bash
git clone https://github.com/fmk345/dpvr.git
cd dpvr
conda create -n dpvr python=3.10 -y
conda activate dpvr
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-lock.txt -c requirements-lock.txt
pip install -c requirements-lock.txt -e ".[eval,train-8bit,analysis,dev]"
```

Paths come from four environment variables. Copy `.env.example` to `.env` and set `DATA_ROOT` (training data and benchmarks), `MODEL_ROOT` (Hugging Face format models), `CKPT_ROOT` (checkpoints and run directories) and optionally `BENCH_ROOT` and `HF_ENDPOINT`. `docs/reproduction.md` lists the download commands.

## Checks without a GPU

These commands need neither a GPU nor model weights.

```bash
pytest -q tests/test_smoke_cpu_dpvr_lf.py     # tiny random LLaVA: forward pass, one training step, cached decoding
pytest -q tests                               # unit tests on small synthetic models
python scripts/revision/analytic_flops.py     # analytic FLOPs table
python scripts/revision/verify_results.py     # hashes and metrics of the files in results/
```

The collator tests are skipped unless the tokenizer files of `llava-1.5-7b-hf` are under `MODEL_ROOT`.

## Reproducing the paper

`docs/reproduction.md` has the full procedure, including data and weight download, job files, GPU counts and run times. `docs/paper_map.md` states, for every table and figure of the paper, which code, configuration, job file, entry script and result file belongs to it.

One command per kind of result (GPU needed):

```bash
# training: DPVR-LF on LLaVA-1.5-7B, seed 1 (s = 18, d = 1, K = 1)
python scripts/train.py --config configs/method/token_diversion_x3_fusion.yaml \
    seed=1 training.output_subdir=revision/E9/lf7b_s18_seed1

# accuracy: the eight metrics of the paper (lmms-eval 0.5.0, batch size 1, use_cache=False)
python scripts/revision/eval_lmms.py --checkpoint "$CKPT_ROOT/revision/E9/lf7b_s18_seed1" \
    --tasks eight --out runs/eval_seed1

# prefill latency of the DPVR-LF graph (random branch, synthetic input)
python scripts/revision/bench_latency.py --config configs/method/token_diversion_x3_fusion.yaml \
    --batch 1 --n_txt 128 --out runs/lat7b_lf_s18_k1_b1/latency.json

# probes of layerwise representations (500 samples, seed 0)
python scripts/revision/saturation.py --model llava-1.5-7b-hf --n_samples 500 --split 18 \
    --out runs/probes/llava15_7b
```

The job files in `jobs/` group the commands of each experiment, and `scripts/revision/run_queue.py` runs them on several GPUs, for example `python scripts/revision/run_queue.py jobs/E9.yaml --gpus 0-7`. The experiment ids E0 to E12 are explained in `docs/paper_map.md`.

## Repository layout

```
src/dpvr/        library: routing models, side branch, training-free controls, token
                 reduction, probes, data collators, lmms-eval plugins, job queue,
                 analytic FLOPs, training utilities
scripts/         train.py, prepare_data.py, download_llava_images.sh
scripts/revision/  evaluation (eval_lmms.py), timing, probes, FLOPs, job queue,
                 asset download and checks
configs/         method configurations, training defaults, lmms-eval task definitions
jobs/            job files, one per experiment group
tests/           unit tests, including the CPU smoke test
results/         aggregated result files cited by the tables and figures
patches/         patch that restores the earlier label placement of the LLaVA collator
docs/            paper_map.md and reproduction.md
```

The paper's terms and the code identifiers differ in places (for example, DPVR-LF is the method key `token_diversion_x3_fusion`, and the side branch is the attribute `single_transformer`). `docs/paper_map.md` has the dictionary. The identifiers are kept as they are because saved checkpoints and result files refer to them.

## Known limitations

- **Training label placement.** The new LLaVA training runs in the paper (the three seeds of the 7B model, the branch-capacity study, and the LF checkpoints used in the combinations with token reduction) finished before an assistant-target alignment error in the LLaVA data collator was corrected. The error affected left-padded or truncated sequences. The collator in this repository is the corrected one. The paper reports the scores of those runs as descriptive observations and not as clean tests of the intended training objective. `patches/legacy_collator_label_alignment.patch` restores the earlier label placement (`git apply patches/legacy_collator_label_alignment.patch`). Training with this repository without the patch can give scores that differ from the printed ones. The paper does not assume the same error for the legacy LoRA, DPVR-PC and 13B checkpoints, whose original training code is only partly documented. The Qwen2.5-VL run uses a separate collator.
- **Decoding.** All accuracy numbers use `use_cache=False`. The LLaVA implementation of DPVR-LF supports heterogeneous per-layer key/value caches, and the unit tests compare cached with uncached decoding on small synthetic models. The cache measurements in the paper show lower time to first token and slightly slower cached generation than the vanilla model, so the prefill saving does not carry over to total generation time. The Qwen2.5-VL wrapper has no cache path.
- **Timing.** The latency and generation measurements use configuration-built models with a randomly initialised branch and synthetic inputs, on one H20-3e. They describe execution of the graph, not the speed of trained checkpoints in deployment.
- **Qwen2.5-VL split layer.** The paper uses `s = 22`. The shipped configuration and `jobs/E6.yaml` default to `s = 16`, so pass `--set split=22` to the queue runner or `method.split_layer=22` to `scripts/train.py`.
- **Checkpoints.** Trained checkpoints are not distributed. The 7B LoRA and DPVR-PC checkpoints and the 13B DPVR-PC and DPVR-LF checkpoints of the paper were trained before this code base, and only their re-evaluation summaries are in `results/`.
- **Scope of the architecture.** The adaptation concerns image inputs. The paper does not claim support for video or general multi-image inputs.
- **Table and figure generation.** No script in this repository writes the LaTeX tables or draws the figures. `docs/paper_map.md` lists the result files that each of them is made from.

## Citation

Liu, S., Feng, M., Guo, H. and Wu, J. Dual-Path Vision Token Routing: Decoupling Visual and Textual Depth in Multimodal Decoders. Pattern Recognition, under review.

```bibtex
@article{liu_dpvr,
  title   = {Dual-Path Vision Token Routing: Decoupling Visual and Textual Depth in Multimodal Decoders},
  author  = {Liu, Siyuan and Feng, Mingkuan and Guo, Hengshan and Wu, Jinyang},
  journal = {Pattern Recognition},
  note    = {Under review}
}
```

`CITATION.cff` holds the same information. Please update the reference when the paper is published.

## License

MIT. See `LICENSE`.
