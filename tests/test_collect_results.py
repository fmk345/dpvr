"""scripts/revision/collect_results.py: result tables, small-file copies, redaction."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "revision" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


collect_results = _load("collect_results")


def _job(root: Path, exp: str, job: str, state: str, summary: dict | None = None, extra: dict | None = None):
    d = root / exp / job
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"state": state, "started": "t0", "finished": "t1", "returncode": 0}))
    (d / "log.txt").write_text("\n".join(f"line {i}" for i in range(500)))
    (d / "cmd.sh").write_text("python some_cmd\n")
    if summary is not None:
        (d / "summary.json").write_text(json.dumps(summary))
    for rel, data in (extra or {}).items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return d


@pytest.fixture
def run_root(tmp_path):
    root = tmp_path / "runs"
    metrics = {
        "pope_local": {"pope_accuracy,none": 0.8567},
        "mme_local": {"mme_perception_score,none": 1500.123, "mme_cognition_score,none": 300.0},
        "scienceqa_local": {"mc_accuracy,none": 0.6465},
    }
    _job(root, "expA", "eval_one", "done",
         {"meta": {"checkpoint": "/ckpt/x", "gpu": "Example GPU", "git_sha": "abc", "limit": None},
          "metrics": metrics},
         {"lmms/samples.jsonl": b"x" * 10, "checkpoint-50/model.json": b"{}",
          "big.json": b"0" * (600 * 1024), "latency.json": b"{\"ms\": 1}"})
    _job(root, "expB", "train", "failed")
    _job(root, "expB", "eval", "blocked")
    return root


def test_collect_tables_and_copies(run_root, tmp_path):
    out = tmp_path / "results"
    stats = collect_results.collect(run_root, out, max_kb=512)
    assert stats["evals"] == 1 and stats["jobs"] == 3
    assert stats["states"] == {"done": 1, "failed": 1, "blocked": 1}

    rows = (out / "summary" / "eval_table.csv").read_text().splitlines()
    header, row = rows[0].split(","), rows[1].split(",")
    rec = dict(zip(header, row))
    assert rec["POPE"] == "85.67" and rec["SQA"] == "64.65"
    assert rec["MME-P"] == "1500.12" and rec["MME-C"] == "300.0"
    assert rec["SEED"] == "" and rec["gpu"] == "Example GPU"
    assert "| expB | train | failed |" in (out / "summary" / "jobs.md").read_text()

    job = out / "expA" / "eval_one"
    assert (job / "summary.json").exists() and (job / "latency.json").exists()
    assert not (job / "big.json").exists()            # over max_kb
    assert not (job / "lmms").exists()                # sample logs are not copied
    assert not (job / "checkpoint-50").exists()
    assert not (job / "cmd.sh").exists()
    tail = (job / "log_tail.txt").read_text().splitlines()
    assert len(tail) == 200 and tail[-1] == "line 499"


def test_collect_is_rerunnable(run_root, tmp_path):
    out = tmp_path / "results"
    collect_results.collect(run_root, out)
    assert collect_results.collect(run_root, out)["jobs"] == 3


def test_collect_redacts_secrets(tmp_path):
    root = tmp_path / "runs"
    token = "hf_" + "A" * 30
    _job(root, "expA", "r", "done",
         extra={"note.txt": f"using {token}\n".encode(),
                "log.txt": f"start\n{token}\n".encode()})
    out = tmp_path / "results"
    collect_results.collect(root, out)
    dst = out / "expA" / "r"
    assert token not in (dst / "note.txt").read_text()
    assert "hf_**REDACTED**" in (dst / "note.txt").read_text()
    assert token not in (dst / "log_tail.txt").read_text()
    assert "hf_**REDACTED**" in (dst / "log_tail.txt").read_text()


def test_collect_drops_stale_log_copy(tmp_path):
    """A source log.txt larger than max_kb is not copied; a copy from an earlier run must be deleted."""
    root = tmp_path / "runs"
    job = _job(root, "expA", "r", "done")
    out = tmp_path / "results"
    collect_results.collect(root, out)
    assert (out / "expA" / "r" / "log.txt").exists()

    (job / "log.txt").write_text("y" * 2000)
    collect_results.collect(root, out, max_kb=1)
    assert not (out / "expA" / "r" / "log.txt").exists()   # the earlier copy has been deleted
    assert (out / "expA" / "r" / "log_tail.txt").exists()  # the tail of the new log is still there
