#!/usr/bin/env python
"""Gather the outputs of queue runs into small result files.

Reads the run directories written by scripts/revision/run_queue.py
(``${CKPT_ROOT}/revision_runs/<exp>/<job>/``) and writes, under ``--out``
(default ``results/collected``, which git ignores):

    summary/eval_table.md|csv   one row per accuracy run, the paper's eight columns
    summary/jobs.md|csv         state of every job (done / failed / blocked / running)
    <exp>/<job>/...             copies of the small outputs of each job
                                (summary.json, latency/flops json, saturation
                                summary.json, compare.md, provenance.json, ...)

Checkpoints, lmms-eval sample logs and anything over ``--max_kb`` are not copied.
The copies are cleaned: the keys ``host``, ``pid``, ``gpus`` and ``cmd`` are dropped
from JSON files, the DATA_ROOT / MODEL_ROOT / CKPT_ROOT prefixes are replaced by
``${DATA_ROOT}`` / ``${MODEL_ROOT}`` / ``${CKPT_ROOT}``, and credential-like strings
are masked. Re-running overwrites the copies.

    python scripts/revision/collect_results.py
    python scripts/revision/collect_results.py --run_root /path/to/checkpoints/revision_runs
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

# Paper column -> (lmms-eval task, metric key). Scale: MME scores as is, the rest x100.
COLUMNS = [
    ("POPE", "pope_local", "pope_accuracy,none"),
    ("MME-P", "mme_local", "mme_perception_score,none"),
    ("MME-C", "mme_local", "mme_cognition_score,none"),
    ("MMB-EN", "mmbench_en_local", "accuracy,none"),
    ("MMB-CN", "mmbench_cn_local", "accuracy,none"),
    ("SQA", "scienceqa_local", "mc_accuracy,none"),
    ("SEED", "seedbench_local", "seed_image,none"),
    ("BLINK", "blink_local", "accuracy,none"),
]
SMALL_SUFFIXES = {".json", ".md", ".csv", ".txt", ".pdf", ".png", ".yaml"}
SKIP_DIRS = {"lmms", "tasks", "checkpoint"}

# JSON keys that describe the machine or the process, not the result.
DROP_KEYS = {"host", "pid", "gpus", "cmd"}

# Credential redaction: lmms-eval logs the Hugging Face token verbatim, so copied files
# are masked before they are written.
_SECRET_PATTERNS = [
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "hf_**REDACTED**"),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "ghp_**REDACTED**"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "github_pat_**REDACTED**"),
    (re.compile(r"sk-[A-Za-z0-9_-]{20,}"), "sk-**REDACTED**"),
]
_TEXT_SUFFIXES = {".json", ".md", ".csv", ".txt", ".yaml"}

# (placeholder, absolute prefix) pairs, longest prefix first.
Roots = list[tuple[str, str]]


def redact(text: str) -> str:
    for pat, repl in _SECRET_PATTERNS:
        text = pat.sub(repl, text)
    return text


def path_roots(data_root, model_root, ckpt_root) -> Roots:
    """Placeholders for the machine-specific path roots, longest prefix first."""
    pairs = [("${CKPT_ROOT}", ckpt_root), ("${MODEL_ROOT}", model_root), ("${DATA_ROOT}", data_root)]
    out = [(tok, str(p).rstrip("/")) for tok, p in pairs if p and str(p).rstrip("/")]
    return sorted(out, key=lambda t: -len(t[1]))


def clean_text(text: str, roots: Roots | None = None) -> str:
    """Mask credentials and replace the machine-specific path roots by placeholders."""
    text = redact(text)
    for token, root in roots or []:
        # (?![\w.-]) keeps "/data" from matching inside "/database".
        text = re.sub(re.escape(root) + r"(?![\w.-])", lambda _m, t=token: t, text)
    return text


def _clean_json(obj, roots: Roots | None):
    if isinstance(obj, dict):
        return {k: _clean_json(v, roots) for k, v in obj.items() if k not in DROP_KEYS}
    if isinstance(obj, list):
        return [_clean_json(v, roots) for v in obj]
    if isinstance(obj, str):
        return clean_text(obj, roots)
    return obj


def clean_file_text(path: Path, roots: Roots | None) -> str:
    raw = path.read_text(errors="replace")
    if path.suffix == ".json":
        try:
            return json.dumps(_clean_json(json.loads(raw), roots), indent=2)
        except json.JSONDecodeError:
            pass
    return clean_text(raw, roots)


def eval_row(exp: str, job: str, summary: dict) -> dict:
    metrics = summary.get("metrics", {})
    meta = summary.get("meta", {})
    row = {"experiment": exp, "job": job,
           "checkpoint": meta.get("checkpoint", ""), "base_model": meta.get("base_model", ""),
           "limit": meta.get("limit"), "gpu": meta.get("gpu", ""), "git_sha": meta.get("git_sha", "")}
    for col, task, key in COLUMNS:
        v = metrics.get(task, {}).get(key)
        row[col] = None if v is None else (round(v, 2) if col.startswith("MME") else round(100 * v, 2))
    return row


def copy_small(src_dir: Path, dst_dir: Path, max_kb: int, roots: Roots | None = None) -> int:
    # A log.txt left by an earlier copy may belong to a run that has since been
    # superseded: a source log larger than --max_kb is not copied over it. Remove it
    # first so that the output does not keep a misleading old log.
    stale_log = dst_dir / "log.txt"
    if stale_log.exists():
        stale_log.unlink()
    n = 0
    for f in src_dir.rglob("*"):
        rel = f.relative_to(src_dir)
        if not f.is_file() or any(p in SKIP_DIRS or p.startswith("checkpoint-") for p in rel.parts[:-1]):
            continue
        if f.suffix not in SMALL_SUFFIXES or f.stat().st_size > max_kb * 1024:
            continue
        if f.name == "cmd.sh":
            continue
        out = dst_dir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix in _TEXT_SUFFIXES:
            out.write_text(clean_file_text(f, roots), encoding="utf-8")
        else:
            shutil.copy2(f, out)
        n += 1
    log = src_dir / "log.txt"
    if log.exists():  # keep the tail of the log: enough to see how a job ended
        lines = clean_text(log.read_text(errors="replace"), roots).splitlines()[-200:]
        (dst_dir / "log_tail.txt").parent.mkdir(parents=True, exist_ok=True)
        (dst_dir / "log_tail.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n


def _md_table(rows: list[dict], cols: list[str]) -> str:
    def fmt(v):
        return "" if v is None else str(v)
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    out += ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(out) + "\n"


def _csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def collect(run_root: Path, out_root: Path, max_kb: int = 512, roots: Roots | None = None) -> dict:
    eval_rows, job_rows = [], []
    for status_file in sorted(run_root.glob("*/*/status.json")):
        job_dir = status_file.parent
        exp, job = job_dir.parent.name, job_dir.name
        st = _clean_json(json.loads(status_file.read_text()), roots)
        job_rows.append({"experiment": exp, "job": job, "state": st.get("state", ""),
                         "started": st.get("started", ""), "finished": st.get("finished", st.get("at", "")),
                         "returncode": st.get("returncode", ""), "error": st.get("error", "")})
        copy_small(job_dir, out_root / exp / job, max_kb, roots)
        summ = job_dir / "summary.json"
        if summ.exists():
            try:
                s = _clean_json(json.loads(summ.read_text()), roots)
            except json.JSONDecodeError:
                continue
            if "metrics" in s:
                eval_rows.append(eval_row(exp, job, s))

    summary_dir = out_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    ecols = ["experiment", "job"] + [c for c, _, _ in COLUMNS] + ["limit", "checkpoint", "gpu", "git_sha"]
    jcols = ["experiment", "job", "state", "started", "finished", "returncode", "error"]
    _csv(summary_dir / "eval_table.csv", eval_rows, ecols)
    _csv(summary_dir / "jobs.csv", job_rows, jcols)
    (summary_dir / "eval_table.md").write_text(
        "# Accuracy runs (lmms-eval 0.5.0, use_cache=False)\n\n"
        "POPE/MMB/SQA/SEED/BLINK in %, MME as scores. `limit` set = smoke run, not a result.\n\n"
        + _md_table(eval_rows, ecols[:-2]))
    counts: dict[str, int] = {}
    for r in job_rows:
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    (summary_dir / "jobs.md").write_text(
        "# Job states\n\n" + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())) + "\n\n"
        + _md_table(job_rows, jcols))
    return {"evals": len(eval_rows), "jobs": len(job_rows), "states": counts}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_root", default=None, help="default: ${CKPT_ROOT}/revision_runs")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "collected"))
    ap.add_argument("--max_kb", type=int, default=512, help="largest file copied")
    args = ap.parse_args()

    roots: Roots = []
    run_root = Path(args.run_root) if args.run_root else None
    try:
        from dpvr.utils import load_paths

        paths = load_paths()
        roots = path_roots(paths.data_root, paths.model_root, paths.ckpt_root)
        if run_root is None:
            run_root = paths.ckpt_root / "revision_runs"
    except RuntimeError:
        if run_root is None:
            raise
        print("warning: DATA_ROOT / MODEL_ROOT / CKPT_ROOT are not set, so absolute paths are kept "
              "in the copied files", file=sys.stderr)
    if not run_root.exists():
        sys.exit(f"run root not found: {run_root}")
    print(json.dumps(collect(run_root, Path(args.out), args.max_kb, roots), indent=2))


if __name__ == "__main__":
    main()
