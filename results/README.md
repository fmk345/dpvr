# Result files

This directory holds the compact result files behind the tables and data figures of "Dual-Path Vision Token Routing: Decoupling Visual and Textual Depth in Multimodal Decoders". The printed cells of the 13 result tables can be recomputed from these files with `scripts/revision/recompute_tables.py`, except 13 cells that are listed below.

Directories are named by experiment id (E1 to E12; `docs/paper_map.md`, Section 3 defines the ids). Each run directory is named like the job that produced it in `jobs/E<n>*.yaml`. `INDEX.md` lists every file with the paper tables and figures that use it, its experiment id and its job file.

## Contents

| Path | Files | Content |
|---|---:|---|
| `E<n>/<run>/summary.json` (evaluation) | 52 | lmms-eval accuracy run: `meta`, `tasks`, `metrics`, `returncode` |
| `E2/*/summary.json`, `E8/*/summary.json` | 13 | representation probe: `per_layer`, `transitions`, `n_layers`, `normalized`, `meta` |
| `E1/<run>/generate.json` | 10 | generation microbenchmark (time to first token, decoding cost, total time) |
| `E5/<run>/latency.json` | 10 | prefill latency |
| `E5/analytic_flops/analytic_flops.json` | 1 | analytic FLOPs |
| `E3/*/method_config.json`, `E4/*/method_config.json`, `E7/*/method_config.json` | 33 | resolved method configuration of the runs whose summary has `meta.checkpoint` of the form `config:results/<E>/<run>/method_config.json` |
| `manifest.json` | 1 | hashes, run identities, reported metric values, table and figure bindings |
| `INDEX.md` | 1 | file by file listing, generated from the manifest |
| `paper_tables.json` | 1 | printed cells of the 13 result tables, input of `recompute_tables.py` |
| `training_records.json` | 1 | values quoted in the paper's implementation appendix that were read from training logs |

Evaluation summaries by group: E3 20, E4 11, E6 2, E7 4, E9 3, E10 8, E12 4. The other groups are probes (E2 5, E8 8), generation (E1 10) and latency with FLOPs (E5 11).

## Check the files

All three scripts use only the Python standard library and run from the repository root. They need no GPU, no network and no other repository.

```bash
python scripts/revision/verify_results.py                 # hashes, payload hashes, reported metrics, bindings
python scripts/revision/recompute_tables.py               # recompute the printed cells of the 13 tables
python scripts/revision/build_results_index.py --check    # INDEX.md matches manifest.json
```

`verify_results.py` ends with a `SUMMARY` line and exits with status 1 if any check fails. It checks that

1. the sha256 of every file equals `sha256_published` in the manifest;
2. the payload hash of every source file equals `payload_sha256` (see below);
3. every value in `reported_metrics` equals the value read from the file with the recorded task key and metric key, and each display value equals the raw value times the display multiplier;
4. the `safe_meta` entries equal the `meta` entries of the file;
5. each table and figure binding in the manifest is listed in both directions;
6. the mean and sample SD (ddof = 1) over the three E9 seeds equal `e9_aggregate`;
7. every `config:` pointer resolves to a listed `method_config.json`;
8. no file under `results/` is missing from the manifest, apart from the three documentation files and `results/collected/`.

`recompute_tables.py` prints one PASS or FAIL line per table. It compares 673 of the 686 printed cells. The other 13 cells are listed in its output: five zero entries of the training-free columns in the "Trainable (M)" row of Table 2, and the eight analytic parameter counts of Table 5, which no result file contains. The 202.38 M of the trained LF column is compared with `training_records.json`.

## Hash rule

The published files are stored as LF bytes, and `.gitattributes` marks `results/**` as `-text`, so no checkout converts line endings. The sha256 of a file is the sha256 of exactly those bytes. A checkout that converts line endings makes `verify_results.py` report a CRLF failure for the file.

Each source entry of the manifest carries four hashes:

| Field | Meaning |
|---|---|
| `sha256_published` | sha256 of the file in this repository |
| `sha256_original_lf` | sha256 of the original file before the scrub rules below (LF bytes) |
| `legacy_sha256_crlf` | sha256 of the original bytes converted to CRLF line endings, the form used by the provenance record of the manuscript source package |
| `payload_sha256` | sha256 of the canonical JSON (sorted keys, compact separators) of the measured content |

The payload is `tasks`, `metrics` and `returncode` for evaluation summaries, everything except `meta` for probe summaries, and the whole document without the location-only keys `dims_source`, `bench_root`, `host`, `pid`, `gpus` and `cmd` for latency, generation and FLOPs files. The manifest records `payload_sha256` computed from the original file. Because `verify_results.py` recomputes it from the published file, a match shows that the scrub rules left the measured content unchanged.

The original files are not part of this repository. Whoever holds them can check `sha256_original_lf` and apply the scrub rules to compare the result with the published bytes.

## Scrub rules

The published files differ from the originals only by these deterministic rules.

| Rule | Effect |
|---|---|
| R1 | Absolute paths below the checkpoint, model, dataset and environment roots of the original machine become `${CKPT_ROOT}/`, `${MODEL_ROOT}/`, `${DATA_ROOT}/` and `${ENV_ROOT}/`. No published file contained a path below the environment root. |
| R2 | The scheduler keys `host`, `pid`, `gpus` and `cmd` are removed at any depth. |
| R3 | Pointers `config:<abs>/revision_runs/<E>/<run>/method_config.json` become `config:results/<E>/<run>/method_config.json`. |
| R4 | Serialisation is `json.dumps(indent=2)` with ASCII escapes, LF line endings and no trailing newline. |
| R5 | `.gitattributes` marks `results/**` as `-text`. |

The rules rewrite these fields: `meta.checkpoint` (49 summaries), `meta.model` and `meta.data_json` (13 probe summaries), `meta.overrides` (4 summaries), `dims_source` in the FLOPs file (two entries), and the path keys of the 33 configurations (`data.*`, `model.*`, `training.output_dir`, and `method.checkpoint` in four of them). They remove `meta.host` from the 13 probe summaries. Of the 86 source files, 63 changed and 23 are byte-identical to the originals. All 33 configurations changed.

Every published JSON file was compared with its original by walking both parsed documents. The comparison covered 119 files (86 sources and 33 configurations) and 16,453 numbers. All numbers and all strings were equal, apart from the rewritten path strings and the removed scheduler keys. A deliberately altered copy was detected. The comparison needs the originals, so it is not part of this repository.

## The two depth-2 runs

Table 5 has two columns for the two-layer side-branch configuration (`method.vision_depth=2`), D2-A and D2-B. They are two separately recorded runs of the same configuration with nominal seed 1; the second is a rerun. Their metric values differ.

| Directory | Run | Table 5 column |
|---|---|---|
| `E10/eval_depth2_f1.0_A/` | first run | D2-A |
| `E10/eval_depth2_f1.0_B/` | rerun | D2-B |

The job file `jobs/E10.yaml` has one job `eval_depth2_f1.0` and so writes one directory. The original archive held both summaries under one path, with the rerun overwriting the first run. Run A was recovered from the history of the original archive. The manifest lists both runs as separate sources with `run_identity` values `eval_depth2_f1.0#first` and `eval_depth2_f1.0#rerun`.

## Which results come from which training code

The LLaVA data collator in this repository places the assistant-target labels correctly for left-padded batches. The new LLaVA trainings of the paper finished before that correction. `patches/legacy_collator_label_alignment.patch` restores the earlier label placement. The paper reports their scores as descriptive observations (Section 5.3).

Each source entry has a `training_scope` value:

| Value | Files | Meaning |
|---|---:|---|
| `pre_correction` | 15 | E9 three seeds (3), E10 branch runs (8), E7 compositions (4). E7 evaluates the E9 seed-1 checkpoint, so it inherits its scope. |
| `undetermined` | 4 | E12: the legacy 7B DPVR-PC and LoRA checkpoints and the 13B DPVR-PC and DPVR-LF checkpoints. They were trained before this code base. Whether they were trained with the uncorrected label placement is not documented, so the paper does not assume it. |
| `qwen_collator` | 1 | E6 Qwen2.5-VL LF run. It uses its own collator, which is not affected. |
| `not_trained` | 66 | Training-free controls and vanilla evaluations, probes, generation and latency measurements, and FLOPs. The latency and generation files use configuration-built models with a random side branch and synthetic inputs. |

The evaluation code does not use the data collator, so the correction cannot change an evaluation of a given checkpoint.

## Code state of the recorded runs

The `recorded_commits` fields hold commit ids of the original development history, which is not part of this repository. They identify code states only.

46 of the 52 evaluation summaries record a commit (32 one id, 14 another) of the development line from which the code of this repository descends. The label-alignment correction was added to that line afterwards. The other 6 summaries (four FastV runs, one PyramidDrop run and the Qwen LF evaluation) record commits of a sibling line. That line lacks four changes made on the first line: an empty `tasks` package for lmms-eval, the stale-path handling of the checkpoint loader, an explicit `logits_to_keep` argument of the LoRA model, and multi-image handling of the vision-side token reduction (PruMerge and VisionZip). Reading the differences showed no change to the computation path of these six runs: the FastV and PyramidDrop runs use neither the vision-side code nor a trained checkpoint, and in the Qwen run the loader change rewrites stored paths only when they do not exist. The differences were read, not executed, and the six runs were not repeated. For nine sources the commit at job launch differs from the commit at the time the summary was written; the changed source files are listed per source in `code_files_changed_between_status_and_summary`.

## What is not published

| Item | Reason |
|---|---|
| Raw lmms-eval outputs and per-sample predictions | Not archived. The summary files are the finest-grained record of each accuracy run. |
| Scheduler records, job logs and progress output | They contain host names, process ids, command lines and absolute paths. Four facts of the paper's implementation appendix were read from the training logs and are kept in `training_records.json`: the trainer-reported run times of the E9 seed 1 and 2 and E6 trainings, the 156,153 optimizer steps, the 40,688 excluded and 624,610 retained records, and the 202,383,360 trainable parameters of the default 7B branch. |
| Environment dumps, benchmark sample-count checks, weight-lineage check, plots and the table ledger of the original archive | Not cited by the paper. The sample counts are in the paper. |
| `E12/fullft7b` | Invalid: the transferred projector has all-zero weights (POPE accuracy 0.0). No table uses it. |
| `E12/lf13b_s24_cache_True` | Cache-enabled evaluation of the 13B LF checkpoint, kept as a consistency check. Its metric values are identical to those of the cache-disabled run that Table 3 uses. |
| `E6/smoke_eval` | Smoke run with a limit of 20 samples and an incomplete benchmark set. |
| `E0/reeval_vanilla7b` | Check of the evaluation chain on an H100. All comparisons use the H20-3e vanilla run. |
| `E0/latency_*` and `E3/lat7b_*` (4 files) | Used by no table or sentence. Two were measured on an H100, two are compression baselines. |
| Interrupted duplicate run directories | Not results. |

The manifest key `excluded` repeats this list.

## Caveats

- `E3/vtw13b_s24/summary.json` was copied into the original archive by hand. The scheduler record stored with the run reads "running", while the job table of the original archive lists the run as finished with return code 0. The file has the normal layout, and each accuracy value is an exact integer ratio over the benchmark's sample count, but its raw lmms-eval output was not archived. It feeds one column (VTW `s = 24`) of Table 3. The manifest repeats this in `provenance_note`.
- The `tables` entries keep the binding of the paper's source package. `tab:controls` lists the VTW `s = 12` and `s = 16` files, which feed Table 13 and are not columns of Table 2.
- Accuracy numbers are single evaluations except where the paper reports the three-seed mean and sample SD (Tables 1 and 2).
- Some of the original runs used a small runtime patch kept outside the repository. Its details are not recorded here, and the runs were not repeated in a clean environment built from `requirements-lock.txt`.
- Absolute times in the latency and generation files depend on the GPU. The paper used one NVIDIA H20-3e.

## Figures

The figure files belong to the paper and are not part of this repository, and no script here draws them. For Figures 3 to 7 the plotted geometry of the figure file was decoded once and compared with the result files listed under `figures` in the manifest, with these outcomes:

| Figure | What was compared |
|---|---|
| 3 `benchmark_changes` | all 24 markers (3 backbones, 8 metrics) and the eight 7B error bars |
| 4 `split_sensitivity` | both panels: the VTW and freeze-image lines, the vanilla reference and the LF mean marker |
| 5 `probe_trajectories` | all 12 median curves and 12 interquartile bands |
| 6 `token_budget` | the image-KL transition indices of the left panel |
| 7 `efficiency_breakdown` | the twelve printed total-time and TTFT labels |

All compared values were equal to the plotted precision. Figures 1 and 2 are drawings without data. This comparison is not repeated by a script in this repository.
