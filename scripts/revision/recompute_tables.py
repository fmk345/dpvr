#!/usr/bin/env python3
"""Recompute the numeric cells of the paper's result tables from results/ (standard library only).

Run from the repository root:

    python scripts/revision/recompute_tables.py

Inputs are results/manifest.json, results/paper_tables.json (the printed cells of the 13
result tables) and the result files listed in the manifest. Every cell is recomputed
from the raw values, formatted as in the paper, and compared as text. One line per table
shows PASS or FAIL; the exit status is 1 if any cell differs.

Conventions of the paper
  accuracy tables      value * display_multiplier from metric_definitions, two decimals
  Table 1 and 2        DPVR-LF column = mean (Table 1: and sample SD, ddof=1) over the three E9 seeds
  Table 8              latency mean and SD as stored in latency.json;
                       delta t against the vanilla row of the same batch size; delta F from analytic FLOPs
  Table 9              TTFT, total time mean and population SD as stored; D = (T - TTFT) / (N - 1)
  Table 7 and 12       transition indices as stored (zero-based)
"""
import argparse
import json
import os
import statistics
import sys


class Ctx:
    def __init__(self, root):
        self.root = root
        with open(os.path.join(root, "results", "manifest.json"), encoding="utf-8") as f:
            self.manifest = json.load(f)
        with open(os.path.join(root, "results", "paper_tables.json"), encoding="utf-8") as f:
            by_label = json.load(f)["tables"]
        self.paper = {v["name"]: v for v in by_label.values()}
        with open(os.path.join(root, "results", "training_records.json"), encoding="utf-8") as f:
            self.records = json.load(f)
        self.defs = self.manifest["metric_definitions"]
        self.labels = [d["label"] for d in self.defs]
        self._cache = {}
        self.extra = 0

    def doc(self, run):
        """Load results/<run>/<file>.json for a run such as E3/vanilla7b."""
        if run not in self._cache:
            base = os.path.join(self.root, "results", run)
            name = [n for n in ("summary.json", "latency.json", "generate.json", "analytic_flops.json")
                    if os.path.isfile(os.path.join(base, n))][0]
            with open(os.path.join(base, name), encoding="utf-8") as f:
                self._cache[run] = json.load(f)
        return self._cache[run]

    def accuracy(self, run):
        m = self.doc(run)["metrics"]
        return [m[d["task_key"]][d["metric_key"]] * d["display_multiplier"] for d in self.defs]

    def seed_stats(self):
        runs = [self.accuracy("E9/eval_seed%d" % i) for i in (1, 2, 3)]
        mean = [sum(r[i] for r in runs) / 3 for i in range(len(self.defs))]
        sd = [statistics.stdev([r[i] for r in runs]) for i in range(len(self.defs))]
        return mean, sd


def f2(x):
    return "%.2f" % x


def compare(cells, expected, where, bad):
    n = 0
    for got, exp in zip(cells, expected):
        n += 1
        if got != exp:
            bad.append("%s: paper %r, recomputed %r" % (where, got, exp))
    if len(cells) != len(expected):
        bad.append("%s: %d cells printed, %d recomputed" % (where, len(cells), len(expected)))
    return n


def acc_table(ctx, table, columns, seg=0, rows=None):
    """Metric-by-column table; columns is a list of callables or run names."""
    bad, n = [], 0
    rows_ = ctx.paper[table]["segments"][seg]["rows"]
    rows_ = [r for r in rows_ if r[0] in ctx.labels]
    assert [r[0] for r in rows_] == ctx.labels, table
    for ri, r in enumerate(rows_):
        exp = [c(ri) if callable(c) else f2(ctx.accuracy(c)[ri]) for c in columns]
        n += compare(r[1:], exp, "%s %s" % (table, r[0]), bad)
    return n, bad


def split_table(ctx, table, run_by_row_key, halves=4):
    """Two stacked 4-metric halves; one row per configuration in each half."""
    bad, n = [], 0
    for seg, offset in ((0, 0), (1, halves)):
        for r in ctx.paper[table]["segments"][seg]["rows"]:
            run = run_by_row_key[r[0]]
            exp = [f2(v) for v in ctx.accuracy(run)[offset:offset + halves]]
            n += compare(r[1:], exp, "%s %s" % (table, r[0]), bad)
    return n, bad


def t1(ctx):
    mean, sd = ctx.seed_stats()
    lf = lambda i: "%.2f+-%.2f" % (mean[i], sd[i])
    return acc_table(ctx, "main7b", ["E3/vanilla7b", "E12/lora7b", "E12/pc7b_s18", lf])


def t2(ctx):
    mean, _ = ctx.seed_stats()
    n, bad = acc_table(ctx, "controls", ["E3/vanilla7b", "E3/vtw7b_s18", "E3/vtw7b_s20", "E4/freeze7b_s18",
                                          "E4/nobranch7b_s18_k1", lambda i: f2(mean[i])])
    rows = {r[0]: r[1:] for r in ctx.paper["controls"]["segments"][0]["rows"]}
    fl = ctx.doc("E5/analytic_flops")["models"]["llava-1.5-7b"]["rows"]

    def saving(method, split, k=None):
        hit = [x for x in fl if x["method"] == method and x["split_layer"] == split
               and (k is None or x.get("fusion_count", 1) == k)]
        assert len(hit) == 1
        return hit[0]["saving_total"] * 100
    exp_df = ["0.0%", "%.1f%%" % saving("vtw", 18), "%.1f%%" % saving("vtw", 20), "0.0%",
              "%.1f%%" % saving("lf_no_branch", 18), "%.1f%%" % saving("dpvr_lf", 18, 1)]
    n += compare(rows["Delta F"], exp_df, "controls Delta F", bad)
    params = ctx.records["trainable_params_default_7b_branch"]
    n += compare(rows["Trainable (M)"][5:], ["%.2f" % (params / 1e6)], "controls Trainable (M), LF", bad)
    return n, bad


def t3(ctx):
    return acc_table(ctx, "main13b", ["E3/vanilla13b", "E12/pc13b_s28", "E12/lf13b_s24_cache_False",
                                       "E3/vtw13b_s24", "E3/vtw13b_s28", "E3/vtw13b_s34"])


def t4(ctx):
    return split_table(ctx, "qwen", {"Vanilla": "E6/vanilla_eval", "DPVR-LF s=22,K=1": "E6/eval"})


def t5(ctx):
    runs = ["E10/eval_ref_f1.0", "E10/eval_mlp_f1.0", "E10/eval_mlp_layerinit_f1.0", "E10/eval_layerinit_f1.0",
            "E10/eval_lora16_f1.0", "E10/eval_lora64_f1.0", "E10/eval_depth2_f1.0_A", "E10/eval_depth2_f1.0_B"]
    return acc_table(ctx, "branches", runs)


def t6(ctx):
    a = ["E9/eval_seed1", "E3/fastv7b_k2_r0.5_last", "E7/lf7b_fastv_k2_r0.5", "E3/fastv7b_k2_r0.25_last",
         "E7/lf7b_fastv_k2_r0.25", "E3/pdrop7b"]
    b = ["E3/prumerge7b", "E7/lf7b_prumerge", "E3/visionzip7b_64", "E7/lf7b_visionzip_64",
         "E3/visionzip7b_128", "E3/visionzip7b_192"]
    n1, b1 = acc_table(ctx, "composition", a, 0)
    n2, b2 = acc_table(ctx, "composition", b, 1)
    return n1 + n2, b1 + b2


def t7(ctx):
    names = [("LLaVA-1.5-7B", "E2/llava15_7b"), ("LLaVA-1.5-13B", "E2/llava15_13b"),
             ("LLaVA-1.6-Mistral-7B", "E2/llava16_mistral_7b"), ("Qwen2.5-VL-7B", "E2/qwen25vl_7b"),
             ("InternVL3-8B", "E2/internvl3_8b")]
    bad, n = [], 0
    for r, (name, run) in zip(ctx.paper["saturation"]["segments"][0]["rows"], names):
        assert r[0] == name
        d = ctx.doc(run)
        tr, nm = d["transitions"], d["normalized"]
        exp = [str(d["n_layers"]), "%.1f" % d["meta"]["image_tokens_mean"],
               "%d (%.2f)" % (tr["kl_img"]["median_curve"], nm["kl_img"]),
               "%d (%.2f)" % (tr["kl_txt"]["median_curve"], nm["kl_txt"]),
               str(tr["resid_img"]["median_curve"]), str(tr["resid_txt"]["median_curve"])]
        n += compare(r[1:], exp, "saturation " + name, bad)
    return n, bad


def t8(ctx):
    plan = [("7B", "lat7b_vanilla_b1", None), ("7B", "lat7b_lf_s18_k1_b1", ("llava-1.5-7b", 18, 1)),
            ("7B", "lat7b_lf_s18_k2_b1", ("llava-1.5-7b", 18, 2)), ("7B", "lat7b_vanilla_b4", None),
            ("7B", "lat7b_lf_s18_k1_b4", ("llava-1.5-7b", 18, 1)), ("7B", "lat7b_lf_s18_k2_b4", ("llava-1.5-7b", 18, 2)),
            ("13B", "lat13b_vanilla_b1", None), ("13B", "lat13b_lf_s24_b1", ("llava-1.5-13b", 24, 1)),
            ("13B", "lat13b_lf_s28_b1", ("llava-1.5-13b", 28, 1)), ("13B", "lat13b_lf_s34_b1", ("llava-1.5-13b", 34, 1))]
    flops = ctx.doc("E5/analytic_flops")["models"]
    bad, n, base = [], 0, {}
    for r, (scale, run, fx) in zip(ctx.paper["compute"]["segments"][0]["rows"], plan):
        d = ctx.doc("E5/" + run)
        lat, b = d["latency_ms"], d["protocol"]["batch"]
        if fx is None:
            base[(scale, b)] = lat["mean"]
        dt = (lat["mean"] / base[(scale, b)] - 1) * 100
        if fx:
            hit = [x for x in flops[fx[0]]["rows"] if x["method"] == "dpvr_lf" and x["split_layer"] == fx[1]
                   and x.get("fusion_count", 1) == fx[2]]
            assert len(hit) == 1
            df = "%.1f%%" % (hit[0]["saving_total"] * 100)
        else:
            df = "0.0%"
        exp = [str(b), "%.2f+-%.2f" % (lat["mean"], lat["std"]), ("%+.1f%%" % dt) if fx else "+0.0%", df,
               "%.2f" % d["peak_mem_gb"]]
        n += compare(r[2:], exp, "compute %s %s" % (scale, run), bad)
    return n, bad


def t9(ctx):
    plan = ["gen7b_vanilla", "gen7b_lf_s18", "gen13b_vanilla", "gen13b_lf_s24", "gen13b_lf_s28"]
    rows = ctx.paper["generation"]["segments"][0]["rows"]
    bad, n = [], 0
    for k, r in enumerate(rows):
        run = "E1/%s_cache_%s" % (plan[k % 5], "true" if k < 5 else "false")
        d = ctx.doc(run)
        t, b = d["ttft_ms"], d["by_length"]
        exp = ["%.2f+-%.2f" % (t["mean"], t["std"]), "%.2f" % b["64"]["decode_ms_per_token"],
               "%.2f" % b["256"]["decode_ms_per_token"],
               "%.3f+-%.3f" % (b["64"]["total_ms"]["mean"] / 1000, b["64"]["total_ms"]["std"] / 1000),
               "%.3f+-%.3f" % (b["256"]["total_ms"]["mean"] / 1000, b["256"]["total_ms"]["std"] / 1000)]
        n += compare(r[2:], exp, "generation " + run, bad)
        for length in ("64", "256"):                       # D = (T - TTFT) / (N - 1)
            calc = (b[length]["total_ms"]["mean"] - t["mean"]) / (int(length) - 1)
            ctx.extra += 1
            if abs(calc - b[length]["decode_ms_per_token"]) > 1e-6:
                bad.append("generation %s: D(%s) is not (T-TTFT)/(N-1)" % (run, length))
    return n, bad


def t10(ctx):
    return split_table(ctx, "seed_details", {"Seed 1": "E9/eval_seed1", "Seed 2": "E9/eval_seed2",
                                              "Seed 3": "E9/eval_seed3"})


def t11(ctx):
    return split_table(ctx, "fastv_sensitivity", {
        "r=0.5, last query": "E3/fastv7b_k2_r0.5_last", "r=0.5, mean query": "E3/fastv7b_k2_r0.5_mean",
        "r=0.25, last query": "E3/fastv7b_k2_r0.25_last", "r=0.25, mean query": "E3/fastv7b_k2_r0.25_mean"})


def t12(ctx):
    runs = [("7b", "24x24"), ("7b", "12x24"), ("7b", "12x12"), ("7b", "6x6"),
            ("13b", "24x24"), ("13b", "12x24"), ("13b", "12x12"), ("13b", "6x6")]
    bad, n = [], 0
    for r, (size, grid) in zip(ctx.paper["token_transitions"]["segments"][0]["rows"], runs):
        d = ctx.doc("E8/%s_g%s" % (size, grid))
        tr = d["transitions"]
        exp = [str(int(d["meta"]["image_tokens_mean"])), str(tr["kl_img"]["median_curve"]),
               str(tr["kl_txt"]["median_curve"]), str(tr["resid_img"]["median_curve"]),
               str(tr["resid_txt"]["median_curve"])]
        n += compare(r[1:], exp, "token_transitions %s %s" % (size, grid), bad)
    return n, bad


def t13(ctx):
    cols = [[("E3/vtw7b_s%d" % s) for s in (8, 12, 16, 18, 20, 24)],
            [("E4/freeze7b_s%d" % s) for s in (8, 12, 16, 18, 20, 24, 28)],
            [("E4/nobranch7b_s18_k%d" % k) for k in (1, 2, 3, 4)]]
    bad, n = [], 0
    for seg, runs in enumerate(cols):
        n1, b1 = acc_table(ctx, "control_sweeps", runs, seg)
        n, bad = n + n1, bad + b1
    return n, bad


# Printed cells that are not recomputed, with the reason. Everything else must be compared.
NOT_COVERED = {
    "controls": (5, "Trainable (M) = 0 of the training-free columns (a definition, not a measurement)"),
    "branches": (8, "Trainable (M) row: analytic parameter counts that no result file contains"),
}
LABEL_COLUMNS = {"compute": 2, "generation": 2}


def printed_cells(ctx, name):
    k = LABEL_COLUMNS.get(name, 1)
    return sum(len(r) - k for seg in ctx.paper[name]["segments"] for r in seg["rows"])


TABLES = [(1, "main7b", t1), (2, "controls", t2), (3, "main13b", t3), (4, "qwen", t4), (5, "branches", t5),
          (6, "composition", t6), (7, "saturation", t7), (8, "compute", t8), (9, "generation", t9),
          (10, "seed_details", t10), (11, "fastv_sensitivity", t11), (12, "token_transitions", t12),
          (13, "control_sweeps", t13)]


def main():
    ap = argparse.ArgumentParser(description="Recompute the paper's result-table cells from results/.")
    ap.add_argument("--root", default=".", help="repository root (default: current directory)")
    ap.add_argument("--verbose", action="store_true", help="print every mismatch")
    a = ap.parse_args()
    ctx = Ctx(a.root)
    total = mismatches = failed = printed_total = uncovered_total = 0
    for number, name, fn in TABLES:
        try:
            n, bad = fn(ctx)
        except Exception as exc:                                  # a missing file or key is a failure
            n, bad = 0, ["%s: %s: %s" % (name, type(exc).__name__, exc)]
        printed = printed_cells(ctx, name)
        unc = NOT_COVERED.get(name, (0, ""))[0]
        if not bad and n + unc != printed:                        # no cell may be skipped silently
            bad.append("%s: %d cells printed, %d compared, %d declared uncovered" % (name, printed, n, unc))
        printed_total += printed
        uncovered_total += unc
        total += n
        mismatches += len(bad)
        failed += bool(bad)
        print("%-4s Table %-2d %-20s %4d cells  %s" % ("PASS" if not bad else "FAIL", number, name, n,
                                                       "ok" if not bad else "%d mismatches" % len(bad)))
        for m in bad[:50 if a.verbose else 3]:
            print("       " + m)
    print("\nNot recomputed (%d cells):" % uncovered_total)
    for name, (cnt, why) in NOT_COVERED.items():
        print("  %s: %d cells, %s" % (name, cnt, why))
    print("Also checked: %d identities D = (T - TTFT) / (N - 1) of Table 9" % ctx.extra)
    print("\nSUMMARY: %d tables, %d passed, %d failed; %d of %d printed cells compared, %d mismatches"
          % (len(TABLES), len(TABLES) - failed, failed, total, printed_total, mismatches))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
