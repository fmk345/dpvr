# Results index

Generated from `results/manifest.json` by `scripts/revision/build_results_index.py`. Do not edit by hand.

Table and figure numbers are those of the paper. Experiment ids (E0 to E12) name the job files under `jobs/`; the job column gives the job name inside that file. `sha256` is the first 12 hex digits of the published file hash.

| file | paper tables | paper figures | experiment | job file | job | training scope | sha256 |
|---|---|---|---|---|---|---|---|
| `E3/vanilla7b/summary.json` | Table 1, Table 2 | Fig. 3, Fig. 4 | E3 | `jobs/E3_vtw.yaml` | `vanilla7b` | not_trained | `33bfa3cc5803` |
| `E12/lora7b/summary.json` | Table 1 | - | E12 | `jobs/E12.yaml` | `lora7b` | undetermined | `e305b8128a2d` |
| `E12/pc7b_s18/summary.json` | Table 1 | - | E12 | `jobs/E12.yaml` | `pc7b_s18` | undetermined | `e2f65c0cede3` |
| `E9/eval_seed1/summary.json` | Table 1, Table 2, Table 6, Table 10 | Fig. 3, Fig. 4 | E9 | `jobs/E9.yaml` | `eval_seed1` | pre_correction | `1b137ea5a874` |
| `E9/eval_seed2/summary.json` | Table 1, Table 2, Table 10 | Fig. 3, Fig. 4 | E9 | `jobs/E9.yaml` | `eval_seed2` | pre_correction | `729e1c1e9fc4` |
| `E9/eval_seed3/summary.json` | Table 1, Table 2, Table 10 | Fig. 3, Fig. 4 | E9 | `jobs/E9.yaml` | `eval_seed3` | pre_correction | `5454967c1908` |
| `E3/vtw7b_s12/summary.json` | Table 2, Table 13 | Fig. 4 | E3 | `jobs/E3_vtw.yaml` | `vtw7b_s12` | not_trained | `97826e1d5ce4` |
| `E3/vtw7b_s16/summary.json` | Table 2, Table 13 | Fig. 4 | E3 | `jobs/E3_vtw.yaml` | `vtw7b_s16` | not_trained | `48bd382230dd` |
| `E3/vtw7b_s18/summary.json` | Table 2, Table 13 | Fig. 4 | E3 | `jobs/E3_vtw.yaml` | `vtw7b_s18` | not_trained | `80185d2d943b` |
| `E4/freeze7b_s18/summary.json` | Table 2, Table 13 | Fig. 4 | E4 | `jobs/E4.yaml` | `freeze7b_s18` | not_trained | `30d3488fcc8c` |
| `E4/nobranch7b_s18_k1/summary.json` | Table 2, Table 13 | - | E4 | `jobs/E4.yaml` | `nobranch7b_s18_k1` | not_trained | `7f90ffefe7b1` |
| `E3/vanilla13b/summary.json` | Table 3 | Fig. 3 | E3 | `jobs/E3_vtw.yaml` | `vanilla13b` | not_trained | `99d9486b295b` |
| `E12/pc13b_s28/summary.json` | Table 3 | - | E12 | `jobs/E12.yaml` | `pc13b_s28` | undetermined | `671a37205d92` |
| `E12/lf13b_s24_cache_False/summary.json` | Table 3 | Fig. 3 | E12 | `jobs/E12.yaml` | `lf13b_s24_cache_False` | undetermined | `562be43b3b81` |
| `E3/vtw13b_s28/summary.json` | Table 3 | - | E3 | `jobs/E3_vtw.yaml` | `vtw13b_s28` | not_trained | `820ea723d624` |
| `E3/vtw13b_s34/summary.json` | Table 3 | - | E3 | `jobs/E3_vtw.yaml` | `vtw13b_s34` | not_trained | `d30619cf90b6` |
| `E6/vanilla_eval/summary.json` | Table 4 | Fig. 3 | E6 | `jobs/E6.yaml` | `vanilla_eval` | not_trained | `9318bdc7c8e3` |
| `E6/eval/summary.json` | Table 4 | Fig. 3 | E6 | `jobs/E6.yaml` | `eval` | qwen_collator | `5eab0494f820` |
| `E10/eval_ref_f1.0/summary.json` | Table 5 | - | E10 | `jobs/E10.yaml` | `eval_ref_f1.0` | pre_correction | `df280c2f202c` |
| `E10/eval_mlp_f1.0/summary.json` | Table 5 | - | E10 | `jobs/E10.yaml` | `eval_mlp_f1.0` | pre_correction | `76cbf89763ab` |
| `E10/eval_mlp_layerinit_f1.0/summary.json` | Table 5 | - | E10 | `jobs/E10.yaml` | `eval_mlp_layerinit_f1.0` | pre_correction | `8ca9b4833bfa` |
| `E10/eval_layerinit_f1.0/summary.json` | Table 5 | - | E10 | `jobs/E10.yaml` | `eval_layerinit_f1.0` | pre_correction | `57baa552ef43` |
| `E10/eval_lora16_f1.0/summary.json` | Table 5 | - | E10 | `jobs/E10.yaml` | `eval_lora16_f1.0` | pre_correction | `b1143b58d942` |
| `E10/eval_depth2_f1.0_A/summary.json` | Table 5 | - | E10 | `jobs/E10.yaml` | `eval_depth2_f1.0` | pre_correction | `6e5bc3128a20` |
| `E3/fastv7b_k2_r0.5_last/summary.json` | Table 6, Table 11 | - | E3 | `jobs/E3_baselines.yaml` | `fastv7b_k2_r0.5_last` | not_trained | `d98daaf21c7b` |
| `E7/lf7b_fastv_k2_r0.5/summary.json` | Table 6 | - | E7 | `jobs/E7.yaml` | `lf7b_fastv_k2_r0.5` | pre_correction | `f2772a119cc4` |
| `E3/fastv7b_k2_r0.25_last/summary.json` | Table 6, Table 11 | - | E3 | `jobs/E3_baselines.yaml` | `fastv7b_k2_r0.25_last` | not_trained | `11ff83fb15d1` |
| `E7/lf7b_fastv_k2_r0.25/summary.json` | Table 6 | - | E7 | `jobs/E7.yaml` | `lf7b_fastv_k2_r0.25` | pre_correction | `c3820c728c15` |
| `E3/pdrop7b/summary.json` | Table 6 | - | E3 | `jobs/E3_baselines.yaml` | `pdrop7b` | not_trained | `81b175511c33` |
| `E3/prumerge7b/summary.json` | Table 6 | - | E3 | `jobs/E3_baselines.yaml` | `prumerge7b` | not_trained | `7e10a8250ba3` |
| `E7/lf7b_prumerge/summary.json` | Table 6 | - | E7 | `jobs/E7.yaml` | `lf7b_prumerge` | pre_correction | `5db34d27af0a` |
| `E3/visionzip7b_64/summary.json` | Table 6 | - | E3 | `jobs/E3_baselines.yaml` | `visionzip7b_64` | not_trained | `7d00975a93d5` |
| `E7/lf7b_visionzip_64/summary.json` | Table 6 | - | E7 | `jobs/E7.yaml` | `lf7b_visionzip_64` | pre_correction | `17787aad0070` |
| `E3/visionzip7b_128/summary.json` | Table 6 | - | E3 | `jobs/E3_baselines.yaml` | `visionzip7b_128` | not_trained | `b2188c1e44aa` |
| `E3/visionzip7b_192/summary.json` | Table 6 | - | E3 | `jobs/E3_baselines.yaml` | `visionzip7b_192` | not_trained | `b74240ef3aca` |
| `E2/llava15_7b/summary.json` | Table 7 | Fig. 5 | E2 | `jobs/E2.yaml` | `llava15_7b` | not_trained | `5486c7092487` |
| `E2/llava15_13b/summary.json` | Table 7 | - | E2 | `jobs/E2.yaml` | `llava15_13b` | not_trained | `7e89e9842add` |
| `E2/llava16_mistral_7b/summary.json` | Table 7 | - | E2 | `jobs/E2.yaml` | `llava16_mistral_7b` | not_trained | `5d7a5dc8134f` |
| `E2/qwen25vl_7b/summary.json` | Table 7 | Fig. 5 | E2 | `jobs/E2.yaml` | `qwen25vl_7b` | not_trained | `d9f4fd3ea9b0` |
| `E2/internvl3_8b/summary.json` | Table 7 | - | E2 | `jobs/E2.yaml` | `internvl3_8b` | not_trained | `b1382148255e` |
| `E5/analytic_flops/analytic_flops.json` | Table 2, Table 8 | - | E5 | `jobs/E5.yaml` | `analytic_flops` | not_trained | `95c1714a1a62` |
| `E5/lat7b_vanilla_b1/latency.json` | Table 8 | - | E5 | `jobs/E5.yaml` | `lat7b_vanilla_b1` | not_trained | `bfb83436b09c` |
| `E5/lat7b_lf_s18_k1_b1/latency.json` | Table 8 | - | E5 | `jobs/E5.yaml` | `lat7b_lf_s18_k1_b1` | not_trained | `ccfa9b5b2b02` |
| `E5/lat7b_lf_s18_k2_b1/latency.json` | Table 8 | - | E5 | `jobs/E5.yaml` | `lat7b_lf_s18_k2_b1` | not_trained | `3be8f23f0c76` |
| `E5/lat7b_vanilla_b4/latency.json` | Table 8 | - | E5 | `jobs/E5.yaml` | `lat7b_vanilla_b4` | not_trained | `0de3fff3e528` |
| `E5/lat7b_lf_s18_k1_b4/latency.json` | Table 8 | - | E5 | `jobs/E5.yaml` | `lat7b_lf_s18_k1_b4` | not_trained | `0bcd5d17a446` |
| `E5/lat7b_lf_s18_k2_b4/latency.json` | Table 8 | - | E5 | `jobs/E5.yaml` | `lat7b_lf_s18_k2_b4` | not_trained | `3b986dfa4f45` |
| `E5/lat13b_vanilla_b1/latency.json` | Table 8 | - | E5 | `jobs/E5.yaml` | `lat13b_vanilla_b1` | not_trained | `f9b7487ff49e` |
| `E5/lat13b_lf_s24_b1/latency.json` | Table 8 | - | E5 | `jobs/E5.yaml` | `lat13b_lf_s24_b1` | not_trained | `2558472b6359` |
| `E5/lat13b_lf_s28_b1/latency.json` | Table 8 | - | E5 | `jobs/E5.yaml` | `lat13b_lf_s28_b1` | not_trained | `21ffad47e596` |
| `E5/lat13b_lf_s34_b1/latency.json` | Table 8 | - | E5 | `jobs/E5.yaml` | `lat13b_lf_s34_b1` | not_trained | `d3ece628558c` |
| `E1/gen7b_vanilla_cache_true/generate.json` | Table 9 | Fig. 7 | E1 | `jobs/E1.yaml` | `gen7b_vanilla_cache_true` | not_trained | `69f0a73de6f8` |
| `E1/gen7b_lf_s18_cache_true/generate.json` | Table 9 | Fig. 7 | E1 | `jobs/E1.yaml` | `gen7b_lf_s18_cache_true` | not_trained | `6ace1a5a3598` |
| `E1/gen13b_vanilla_cache_true/generate.json` | Table 9 | Fig. 7 | E1 | `jobs/E1.yaml` | `gen13b_vanilla_cache_true` | not_trained | `6b7d298ac09d` |
| `E1/gen13b_lf_s24_cache_true/generate.json` | Table 9 | Fig. 7 | E1 | `jobs/E1.yaml` | `gen13b_lf_s24_cache_true` | not_trained | `621a554a5bdc` |
| `E1/gen13b_lf_s28_cache_true/generate.json` | Table 9 | - | E1 | `jobs/E1.yaml` | `gen13b_lf_s28_cache_true` | not_trained | `a482b4ffd159` |
| `E1/gen7b_vanilla_cache_false/generate.json` | Table 9 | - | E1 | `jobs/E1.yaml` | `gen7b_vanilla_cache_false` | not_trained | `22b84d52d61f` |
| `E1/gen7b_lf_s18_cache_false/generate.json` | Table 9 | - | E1 | `jobs/E1.yaml` | `gen7b_lf_s18_cache_false` | not_trained | `61de9263fbe9` |
| `E1/gen13b_vanilla_cache_false/generate.json` | Table 9 | - | E1 | `jobs/E1.yaml` | `gen13b_vanilla_cache_false` | not_trained | `d730406ade66` |
| `E1/gen13b_lf_s24_cache_false/generate.json` | Table 9 | - | E1 | `jobs/E1.yaml` | `gen13b_lf_s24_cache_false` | not_trained | `49eef19061d3` |
| `E1/gen13b_lf_s28_cache_false/generate.json` | Table 9 | - | E1 | `jobs/E1.yaml` | `gen13b_lf_s28_cache_false` | not_trained | `b23b59c56b06` |
| `E3/vtw7b_s8/summary.json` | Table 13 | Fig. 4 | E3 | `jobs/E3_vtw.yaml` | `vtw7b_s8` | not_trained | `b50bd3db9e5d` |
| `E3/vtw7b_s20/summary.json` | Table 2, Table 13 | Fig. 4 | E3 | `jobs/E3_vtw.yaml` | `vtw7b_s20` | not_trained | `cbe53bf9a03d` |
| `E3/vtw7b_s24/summary.json` | Table 13 | Fig. 4 | E3 | `jobs/E3_vtw.yaml` | `vtw7b_s24` | not_trained | `fc8c6cb6272b` |
| `E4/freeze7b_s8/summary.json` | Table 13 | Fig. 4 | E4 | `jobs/E4.yaml` | `freeze7b_s8` | not_trained | `78e0264e315d` |
| `E4/freeze7b_s12/summary.json` | Table 13 | Fig. 4 | E4 | `jobs/E4.yaml` | `freeze7b_s12` | not_trained | `312133a0d9c9` |
| `E4/freeze7b_s16/summary.json` | Table 13 | Fig. 4 | E4 | `jobs/E4.yaml` | `freeze7b_s16` | not_trained | `9c0392e1534f` |
| `E4/freeze7b_s20/summary.json` | Table 13 | Fig. 4 | E4 | `jobs/E4.yaml` | `freeze7b_s20` | not_trained | `1bfffb81ede1` |
| `E4/freeze7b_s24/summary.json` | Table 13 | Fig. 4 | E4 | `jobs/E4.yaml` | `freeze7b_s24` | not_trained | `10d218b44437` |
| `E4/freeze7b_s28/summary.json` | Table 13 | Fig. 4 | E4 | `jobs/E4.yaml` | `freeze7b_s28` | not_trained | `1b127663830f` |
| `E4/nobranch7b_s18_k2/summary.json` | Table 13 | - | E4 | `jobs/E4.yaml` | `nobranch7b_s18_k2` | not_trained | `dcbdcfd0e08b` |
| `E4/nobranch7b_s18_k3/summary.json` | Table 13 | - | E4 | `jobs/E4.yaml` | `nobranch7b_s18_k3` | not_trained | `37d12f22c7ab` |
| `E4/nobranch7b_s18_k4/summary.json` | Table 13 | - | E4 | `jobs/E4.yaml` | `nobranch7b_s18_k4` | not_trained | `ec92c5b9d4e0` |
| `E3/fastv7b_k2_r0.5_mean/summary.json` | Table 11 | - | E3 | `jobs/E3_baselines.yaml` | `fastv7b_k2_r0.5_mean` | not_trained | `6de0256b179d` |
| `E3/fastv7b_k2_r0.25_mean/summary.json` | Table 11 | - | E3 | `jobs/E3_baselines.yaml` | `fastv7b_k2_r0.25_mean` | not_trained | `7f5a8efd4974` |
| `E8/7b_g24x24/summary.json` | Table 12 | Fig. 6 | E8 | `jobs/E8.yaml` | `7b_g24x24` | not_trained | `61e7f1e64746` |
| `E8/7b_g12x24/summary.json` | Table 12 | Fig. 6 | E8 | `jobs/E8.yaml` | `7b_g12x24` | not_trained | `f1441e6938c6` |
| `E8/7b_g12x12/summary.json` | Table 12 | Fig. 6 | E8 | `jobs/E8.yaml` | `7b_g12x12` | not_trained | `f80f0fdfba98` |
| `E8/7b_g6x6/summary.json` | Table 12 | Fig. 6 | E8 | `jobs/E8.yaml` | `7b_g6x6` | not_trained | `74ed072b61ab` |
| `E8/13b_g24x24/summary.json` | Table 12 | Fig. 6 | E8 | `jobs/E8.yaml` | `13b_g24x24` | not_trained | `301853b7ce53` |
| `E8/13b_g12x24/summary.json` | Table 12 | Fig. 6 | E8 | `jobs/E8.yaml` | `13b_g12x24` | not_trained | `f77608743306` |
| `E8/13b_g12x12/summary.json` | Table 12 | Fig. 6 | E8 | `jobs/E8.yaml` | `13b_g12x12` | not_trained | `eb7129a5dbe3` |
| `E8/13b_g6x6/summary.json` | Table 12 | Fig. 6 | E8 | `jobs/E8.yaml` | `13b_g6x6` | not_trained | `901434ce7f3a` |
| `E10/eval_lora64_f1.0/summary.json` | Table 5 | - | E10 | `jobs/E10.yaml` | `eval_lora64_f1.0` | pre_correction | `731ef1e7e0b3` |
| `E10/eval_depth2_f1.0_B/summary.json` | Table 5 | - | E10 | `jobs/E10.yaml` | `eval_depth2_f1.0` | pre_correction | `458cc99020b7` |
| `E3/vtw13b_s24/summary.json` | Table 3 | - | E3 | `jobs/E3_vtw.yaml` | `vtw13b_s24` | not_trained | `9cff3674a41b` |

## Training scope

| value | meaning | files |
|---|---|---|
| `pre_correction` | LLaVA checkpoint trained with this code base before the training-label alignment correction (E9 seeds, E10 branch runs); the E7 compositions evaluate the E9 seed-1 checkpoint. | 15 |
| `undetermined` | Legacy checkpoint trained before this code base existed; whether the uncorrected label placement was used is not documented. | 4 |
| `qwen_collator` | Qwen2.5-VL checkpoint trained with its own collator, which is not affected by the label placement issue. | 1 |
| `not_trained` | No training is involved: training-free control, vanilla evaluation, probe, FLOPs or timing measurement. | 66 |

## Tables

| paper table | name | label | files |
|---|---|---|---|
| Table 1 | main7b | `tab:main7b` | 6 |
| Table 2 | controls | `tab:controls` | 11 |
| Table 3 | main13b | `tab:main13b` | 6 |
| Table 4 | qwen | `tab:qwen` | 2 |
| Table 5 | branches | `tab:branches` | 8 |
| Table 6 | composition | `tab:composition` | 12 |
| Table 7 | saturation | `tab:saturation-summary` | 5 |
| Table 8 | compute | `tab:compute` | 11 |
| Table 9 | generation | `tab:prefill-decode` | 10 |
| Table 10 | seed_details | `tab:seed-revision` | 3 |
| Table 11 | fastv_sensitivity | `tab:fastv-sensitivity` | 4 |
| Table 12 | token_transitions | `tab:token-transitions` | 8 |
| Table 13 | control_sweeps | `tab:control-sweeps` | 17 |

## Figures with a data source

| paper figure | name | label | files | decoded from the figure file and compared |
|---|---|---|---|---|
| Fig. 3 | benchmark_changes | `fig:benchmark-changes` | 8 | all 24 markers (3 backbones x 8 metrics) equal LF minus vanilla (7B: three-seed mean), and the eight 7B error bars equal the sample SD over the three seeds |
| Fig. 4 | split_sensitivity | `fig:split-sensitivity` | 17 | both panels: VTW and freeze-image lines, vanilla reference and LF mean marker equal the POPE and SEED-image values |
| Fig. 5 | probe_trajectories | `fig:probe-trajectories` | 2 | all 12 median curves and 12 interquartile bands equal per_layer medians and q25/q75 |
| Fig. 6 | token_budget | `fig:token-budget` | 8 | image-KL transition indices of the left panel equal transitions.kl_img.median_curve |
| Fig. 7 | efficiency_breakdown | `fig:efficiency-breakdown` | 4 | the twelve printed total-time and TTFT labels equal the generate.json means |

The figures belong to the paper's source package. For each figure listed here the plotted geometry of the figure file was decoded once and compared with the files listed; decoded_comparison states what was compared. No script of this repository repeats that comparison, and the scripts that drew the figures are not included. Figures 1 and 2 are drawings without data.

## Notes

- **depth2_runs**: The two-layer side-branch configuration was run twice with the same nominal seed. Run A (results/E10/eval_depth2_f1.0_A) is the first run, run B (results/E10/eval_depth2_f1.0_B) is the rerun. They are columns D2-A and D2-B of the branch table. The original archive held both under one path, with the rerun overwriting the first run; the file of run A was recovered from the commit that stored it.
- **vtw13b_s24**: The summary file of this run was copied into the archive by hand. The scheduler record stored with the run reads 'running', while the job table of the original archive lists the run as finished with return code 0. The file has the normal layout (meta, tasks, metrics, returncode 0), and every accuracy value is an exact integer ratio over the benchmark's sample count. The values were compared with a rounded results row only. The raw lmms-eval output of this run was not archived, so the export chain of this one file cannot be verified further. It feeds one column (VTW s=24) of the 13B table.
- **commit_pairs**: For nine sources the commit recorded at job launch differs from the commit recorded when the summary was written, because the working copy advanced while the job ran. The source files that changed between the two commits are listed per source in code_files_changed_between_status_and_summary. Reading those changes did not identify a change to the active computation path of the affected runs; the changes were read, not executed, and the runs were not repeated.
- **table_bindings**: The tables entries keep the binding published with the paper's source package. tab:controls lists the VTW s=12 and s=16 files, but Table 2 shows only the VTW s=18 and s=20 columns; the s=12 and s=16 files feed Table 13 (tab:control-sweeps).
- **raw_outputs**: Raw lmms-eval outputs and per-sample predictions were not archived. The summary files are the finest-grained record of each accuracy run.

## Other published files

- `E*/<run>/method_config.json`: 33 resolved method configurations, one next to each run whose summary points to it (`meta.checkpoint` starting with `config:`).
- `training_records.json`: Values quoted in the paper's implementation appendix that were read from training logs; the logs are not published.
- `paper_tables.json`: Printed cells of the paper's 13 result tables, used by scripts/revision/recompute_tables.py.
