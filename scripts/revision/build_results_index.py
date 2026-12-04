#!/usr/bin/env python3
"""Generate results/INDEX.md from results/manifest.json (standard library only).

The index lists, for every published result file, the paper tables and figures that use
it, the experiment id, and the job file that defines the run.

    python scripts/revision/build_results_index.py            # writes results/INDEX.md
    python scripts/revision/build_results_index.py --check    # exit 1 if INDEX.md is out of date
"""
import argparse
import json
import os
import sys


def table_ref(manifest, label):
    n = manifest["tables"][label].get("number")
    return "Table %s" % n if n else label


def build(manifest):
    figs_of = {}
    for label, fv in manifest.get("figures", {}).items():
        for p in fv["sources"]:
            figs_of.setdefault(p, []).append("Fig. %s" % fv["number"] if fv.get("number") else label)

    rows = ["# Results index", "",
            "Generated from `results/manifest.json` by `scripts/revision/build_results_index.py`. "
            "Do not edit by hand.", "",
            "Table and figure numbers are those of the paper. Experiment ids (E0 to E12) name the "
            "job files under `jobs/`; the job column gives the job name inside that file. "
            "`sha256` is the first 12 hex digits of the published file hash.", "",
            "| file | paper tables | paper figures | experiment | job file | job | training scope | sha256 |",
            "|---|---|---|---|---|---|---|---|"]
    for p, e in manifest["sources"].items():
        tabs = ", ".join(table_ref(manifest, t) for t in sorted(e.get("tables", []),
                                                                 key=lambda t: manifest["tables"][t].get("number", 0)))
        figs = ", ".join(sorted(figs_of.get(p, []), key=lambda s: int(s.split()[-1]))) or "-"
        rows.append("| `%s` | %s | %s | %s | `%s` | `%s` | %s | `%s` |"
                    % (p[len("results/"):], tabs or "-", figs, e["experiment"], e["job_file"], e["job"],
                       e["training_scope"], e["sha256_published"][:12]))

    rows += ["", "## Training scope", "", "| value | meaning | files |", "|---|---|---|"]
    count = {}
    for e in manifest["sources"].values():
        count[e["training_scope"]] = count.get(e["training_scope"], 0) + 1
    for key, text in manifest["training_scope_values"].items():
        rows.append("| `%s` | %s | %d |" % (key, text, count.get(key, 0)))
    rows += ["", "## Tables", "", "| paper table | name | label | files |", "|---|---|---|---|"]
    for label, tv in sorted(manifest["tables"].items(), key=lambda kv: kv[1].get("number", 0)):
        rows.append("| Table %s | %s | `%s` | %d |" % (tv["number"], tv["name"], label, len(tv["sources"])))
    rows += ["", "## Figures with a data source", "",
             "| paper figure | name | label | files | decoded from the figure file and compared |", "|---|---|---|---|---|"]
    for label, fv in sorted(manifest.get("figures", {}).items(), key=lambda kv: kv[1].get("number", 0)):
        rows.append("| Fig. %s | %s | `%s` | %d | %s |" % (fv["number"], fv["name"], label, len(fv["sources"]), fv["decoded_comparison"]))
    rows += ["", manifest.get("figures_note", "Figures 1 and 2 are drawings without data."), "",
             "## Notes", ""]
    for key, text in manifest.get("notes", {}).items():
        rows.append("- **%s**: %s" % (key, text))
    rows += ["", "## Other published files", ""]
    n_cfg = len(manifest.get("aux_files", []))
    rows.append("- `%s`: %d resolved method configurations, one next to each run whose summary points to it "
                "(`meta.checkpoint` starting with `config:`)." % ("E*/<run>/method_config.json", n_cfg))
    for r in manifest.get("records", []):
        rows.append("- `%s`: %s" % (r["path"][len("results/"):], r["note"]))
    return "\n".join(rows) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Generate results/INDEX.md from results/manifest.json.")
    ap.add_argument("--root", default=".", help="repository root (default: current directory)")
    ap.add_argument("--check", action="store_true", help="do not write; exit 1 if INDEX.md differs")
    a = ap.parse_args()
    mpath = os.path.join(a.root, "results", "manifest.json")
    with open(mpath, encoding="utf-8") as f:
        manifest = json.load(f)
    text = build(manifest)
    out = os.path.join(a.root, "results", "INDEX.md")
    if a.check:
        cur = open(out, encoding="utf-8").read() if os.path.isfile(out) else None
        if cur != text:
            print("results/INDEX.md is out of date")
            return 1
        print("results/INDEX.md is up to date")
        return 0
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("wrote results/INDEX.md (%d files listed)" % len(manifest["sources"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
