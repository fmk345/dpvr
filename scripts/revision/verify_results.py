#!/usr/bin/env python3
"""Verify the published result files against results/manifest.json (standard library only).

Run from the repository root; no other repository, git history or network is needed.

    python scripts/revision/verify_results.py
    python scripts/revision/verify_results.py --verbose

Checks, in order:
  1. every file listed in the manifest (sources, aux_files, records) exists and its sha256,
     computed over the stored bytes, equals sha256_published;
  2. payload_sha256 of every source equals the hash recomputed from the parsed file;
  3. every reported_metrics value equals the value read from the file with the recorded
     task key and metric key (raw value exactly; display value = raw value times the
     display multiplier, within 1e-12 relative), and metric keys agree with metric_definitions;
  4. safe_meta entries equal the corresponding meta entries of the file;
  5. table and figure bindings are symmetric and every bound file is listed;
  6. e9_aggregate (mean and sample SD over the three E9 seeds) equals the recomputed values;
  7. every meta.checkpoint of the form config:<path> points to a published, listed method_config.json;
  8. the results tree holds no file that the manifest does not list, and no listed file is absent
     (results/collected/, where scripts/revision/collect_results.py writes by default, is ignored).

The exit status is 0 only if every check passes.
"""
import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys

PATH_ONLY_KEYS = {"dims_source", "host", "pid", "gpus", "cmd", "bench_root"}
UNLISTED_OK = {"results/README.md", "results/INDEX.md", "results/manifest.json"}
USER_OUTPUT_PREFIX = "results/collected/"  # default output of collect_results.py


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def drop_keys(o, keys):
    if isinstance(o, dict):
        return {k: drop_keys(v, keys) for k, v in o.items() if k not in keys}
    if isinstance(o, list):
        return [drop_keys(v, keys) for v in o]
    return o


def payload(doc):
    """The part of a result file that scrubbing must not change."""
    if isinstance(doc, dict) and "metrics" in doc:
        return {k: doc[k] for k in ("tasks", "metrics", "returncode") if k in doc}
    if isinstance(doc, dict) and "per_layer" in doc:
        return {k: v for k, v in doc.items() if k != "meta"}
    return drop_keys(doc, PATH_ONLY_KEYS)


def payload_sha256(doc):
    text = json.dumps(payload(doc), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256(text.encode())


class Report:
    """Counts every individual check once; prints passes only with --verbose."""

    def __init__(self, verbose):
        self.n_ok = 0
        self.n_fail = 0
        self.verbose = verbose

    def ok(self, msg):
        self.n_ok += 1
        if self.verbose:
            print("OK    " + msg)

    def fail(self, msg):
        self.n_fail += 1
        print("FAIL  " + msg)

    def line(self, msg):
        print("OK    " + msg)


def check_file_hash(rep, root, path, expected):
    """Return the file bytes if the stored bytes hash to the expected value."""
    fp = os.path.join(root, path)
    if not os.path.isfile(fp):
        rep.fail("%s: file missing" % path)
        return None
    data = open(fp, "rb").read()
    if sha256(data) == expected:
        rep.ok("%s: sha256" % path)
        return data
    if sha256(data.replace(b"\r\n", b"\n")) == expected:
        rep.fail("%s: line endings were converted to CRLF (check .gitattributes and core.autocrlf)" % path)
    else:
        rep.fail("%s: sha256 differs from sha256_published" % path)
    return None


def main():
    ap = argparse.ArgumentParser(
        description="Verify results/ against results/manifest.json (hashes, payloads, metric values).")
    ap.add_argument("--root", default=".", help="repository root (default: current directory)")
    ap.add_argument("--manifest", default="results/manifest.json",
                    help="manifest path relative to --root (default: results/manifest.json)")
    ap.add_argument("--verbose", action="store_true", help="also print one line per passed check")
    a = ap.parse_args()
    rep = Report(a.verbose)

    mpath = os.path.join(a.root, a.manifest)
    if not os.path.isfile(mpath):
        print("FAIL  manifest not found: %s (run from the repository root)" % a.manifest)
        return 1
    with open(mpath, encoding="utf-8") as f:
        man = json.load(f)
    entries = list(man["sources"].items())
    defs = {d["label"]: d for d in man.get("metric_definitions", [])}
    others = list(man.get("aux_files", [])) + list(man.get("records", []))
    print("manifest: schema_version=%s, %d sources, %d tables, %d figures, %d configs, %d records"
          % (man.get("schema_version"), len(entries), len(man.get("tables", {})), len(man.get("figures", {})),
             len(man.get("aux_files", [])), len(man.get("records", []))))

    listed = set()
    docs = {}

    # 1 + 2: file hashes and payload hashes
    before = rep.n_fail
    for path, e in entries:
        listed.add(path)
        data = check_file_hash(rep, a.root, path, e["sha256_published"])
        if data is None:
            continue
        try:
            doc = json.loads(data)
        except ValueError:
            rep.fail("%s: not valid JSON" % path)
            continue
        docs[path] = doc
        if payload_sha256(doc) != e["payload_sha256"]:
            rep.fail("%s: payload_sha256 differs" % path)
        else:
            rep.ok("%s: payload hash" % path)
    for ent in others:
        listed.add(ent["path"])
        check_file_hash(rep, a.root, ent["path"], ent["sha256_published"])
    if rep.n_fail == before:
        rep.line("hashes: sha256 of %d files and payload hash of %d sources match the manifest"
                 % (len(entries) + len(others), len(entries)))

    # 3 + 4: metric values and safe_meta
    n_cells = n_meta = n_src = 0
    before = rep.n_fail
    for path, e in entries:
        rm = e.get("reported_metrics")
        doc = docs.get(path)
        if not rm or doc is None:
            continue
        n_src += 1
        for m in rm:
            n_cells += 1
            try:
                raw = doc["metrics"][m["task_key"]][m["metric_key"]]
            except KeyError:
                rep.fail("%s: %s: metric key not found in file" % (path, m["label"]))
                continue
            mult = m.get("display_multiplier", defs.get(m["label"], {}).get("display_multiplier", 1))
            if raw != m["raw_value"]:
                rep.fail("%s: %s: raw_value %r differs from file value %r" % (path, m["label"], m["raw_value"], raw))
            elif not math.isclose(m["display_value"], raw * mult, rel_tol=1e-12, abs_tol=0.0):
                rep.fail("%s: %s: display_value %r differs from raw * %s" % (path, m["label"], m["display_value"], mult))
            else:
                rep.ok("%s: %s" % (path, m["label"]))
            d = defs.get(m["label"])
            if d and (d["task_key"], d["metric_key"]) != (m["task_key"], m["metric_key"]):
                rep.fail("%s: %s: keys differ from metric_definitions" % (path, m["label"]))
        meta = doc.get("meta", {})
        flat = dict(meta)
        if isinstance(meta.get("method"), dict):
            flat.update(meta["method"])
        for k, val in (e.get("safe_meta") or {}).items():
            n_meta += 1
            if flat.get(k) != val:
                rep.fail("%s: safe_meta[%s]=%r differs from file meta %r" % (path, k, val, flat.get(k)))
            else:
                rep.ok("%s: safe_meta %s" % (path, k))
    if rep.n_fail == before:
        rep.line("metrics: %d reported values in %d files equal the file values; %d safe_meta entries equal file meta"
                 % (n_cells, n_src, n_meta))

    # 5: bindings
    table_sources = {t: tv["sources"] for t, tv in man.get("tables", {}).items()}
    figure_sources = {f: fv["sources"] for f, fv in man.get("figures", {}).items()}
    before = rep.n_fail
    tagged = {p: set(e.get("tables", [])) for p, e in entries}
    for t, srcs in table_sources.items():
        for s in srcs:
            if s not in tagged or t not in tagged[s]:
                rep.fail("table %s lists %s, which does not list the table back" % (t, s))
            else:
                rep.ok("%s <-> %s" % (t, s))
    for p, ts in tagged.items():
        for t in ts:
            if p not in table_sources.get(t, []):
                rep.fail("%s is tagged %s but %s does not list it" % (p, t, t))
    for f, srcs in figure_sources.items():
        for s in srcs:
            if s not in tagged:
                rep.fail("figure %s lists unknown file %s" % (f, s))
            else:
                rep.ok("%s -> %s" % (f, s))
    if rep.n_fail == before:
        rep.line("bindings: %d tables and %d figures are consistent with %d source entries"
                 % (len(table_sources), len(figure_sources), len(entries)))

    # 6: e9 aggregate
    ag = man.get("e9_aggregate")
    if ag:
        runs = []
        for sid in ag["seed_ids"]:
            hit = [p for p in docs if re.search(r"/E9/eval_seed%d/summary\.json$" % sid, p)]
            if len(hit) != 1:
                rep.fail("e9_aggregate: summary of seed %d is missing or failed verification" % sid)
                runs = None
                break
            runs.append(docs[hit[0]])
        if runs:
            worst = 0.0
            for lab, d in defs.items():
                xs = [r["metrics"][d["task_key"]][d["metric_key"]] * d["display_multiplier"] for r in runs]
                worst = max(worst, abs(sum(xs) / len(xs) - ag["mean_display_units"][lab]),
                            abs(statistics.stdev(xs) - ag["sample_sd_display_units"][lab]))
            if worst < 1e-9:
                rep.ok("e9_aggregate")
                rep.line("e9_aggregate: mean and sample SD (ddof=1, n=%d) recomputed, max abs diff %.1e" % (len(runs), worst))
            else:
                rep.fail("e9_aggregate: differs from recomputation by %.3e" % worst)

    # 7: config pointers
    before = rep.n_fail
    n_ptr = 0
    for path, doc in docs.items():
        ck = (doc.get("meta") or {}).get("checkpoint")
        if isinstance(ck, str) and ck.startswith("config:"):
            n_ptr += 1
            target = ck[len("config:"):]
            if target not in listed:
                rep.fail("%s: meta.checkpoint points to %s, which is not a listed file" % (path, target))
            else:
                rep.ok("%s: config pointer" % path)
    cfg_paths = {e["path"] for e in man.get("aux_files", [])}
    for e in man.get("aux_files", []):
        if e["belongs_to"] not in docs:
            rep.fail("%s: belongs_to %s is not a verified source" % (e["path"], e["belongs_to"]))
    if rep.n_fail == before:
        rep.line("config pointers: %d summaries point to a listed method_config.json; %d configs, none orphaned"
                 % (n_ptr, len(cfg_paths)))

    # 8: tree completeness
    on_disk = set()
    for dp, _, fs in os.walk(os.path.join(a.root, "results")):
        for fn in fs:
            on_disk.add(os.path.relpath(os.path.join(dp, fn), a.root).replace(os.sep, "/"))
    extra = sorted(x for x in on_disk - listed - UNLISTED_OK if not x.startswith(USER_OUTPUT_PREFIX))
    for x in extra:
        rep.fail("%s: file under results/ is not listed in the manifest" % x)
    if not extra:
        rep.ok("tree")
        rep.line("tree: %d files under results/, all listed in the manifest or documentation files" % len(on_disk))

    print("\nSUMMARY: %d checks passed, %d failed" % (rep.n_ok, rep.n_fail))
    return 1 if rep.n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
