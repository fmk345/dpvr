"""scripts/revision/download_assets.py: BLINK combination, asset listing and dry run."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "revision" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


download_assets = _load("download_assets")


def test_combine_blink(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    raw = tmp_path / "raw"
    for sub, n in (("Art_Style", 3), ("Counting", 2)):
        (raw / sub).mkdir(parents=True)
        pd.DataFrame({"idx": range(n)}).to_parquet(raw / sub / "val-00000-of-00001.parquet")
        pd.DataFrame({"idx": range(9)}).to_parquet(raw / sub / "test-00000-of-00001.parquet")
    (raw / ".cache").mkdir()
    out = tmp_path / "blink_val_combined.parquet"
    assert download_assets.combine_blink(raw, out) == 5
    df = pd.read_parquet(out)
    assert sorted(set(df["sub_task"])) == ["Art_Style", "Counting"]


def test_download_list_and_dry_run(tmp_path):
    env = {"DATA_ROOT": str(tmp_path / "d"), "MODEL_ROOT": str(tmp_path / "m"),
           "CKPT_ROOT": str(tmp_path / "c"), "PATH": "/usr/bin:/bin", "HF_ENDPOINT": ""}
    script = str(REPO_ROOT / "scripts" / "revision" / "download_assets.py")
    out = subprocess.run([sys.executable, script, "--list"], capture_output=True, text=True, check=True).stdout
    assert "Qwen2.5-VL-7B-Instruct" in out and "BLINK-Benchmark/BLINK" in out
    out = subprocess.run([sys.executable, script, "models", "benchmarks", "llava665k", "--dry-run"],
                         capture_output=True, text=True, check=True, env=env).stdout
    assert f"{tmp_path / 'm'}/reference/vicuna-7b-v1.5" in out
    assert f"{tmp_path / 'd'}/benchmarks/blink/raw" in out
    assert "llava_v1_5_mix665k.json" in out
    assert not (tmp_path / "m").exists()


def test_expected_counts_cover_benchmarks():
    assert set(download_assets.EXPECTED) == set(download_assets.BENCHMARKS)
