"""
test_ipt_extractor.py
====================================================================
Unit tests for the IPT batch feature extractor.
"""

import json
from pathlib import Path
import pytest

from cadgen.extractors.ipt_batch_extractor import extract_headless, extract_ipt, BatchExtractor


def test_extract_headless(tmp_path):
    ipt_file = Path("source_files/inventor_files/Jimothy.ipt")
    if not ipt_file.exists():
        pytest.skip("Jimothy.ipt not present in test environment")

    out_dir = tmp_path / "jimothy_extracted"
    res = extract_headless(ipt_file, out_dir)

    assert res["status"] == "success"
    assert res["mode"] == "headless_ole_stream"
    assert (out_dir / "part.json").is_file()
    assert (out_dir / "feature_tree.json").is_file()
    assert (out_dir / "sketches.json").is_file()
    assert (out_dir / "parameters.json").is_file()
    assert (out_dir / "geometry_signatures.json").is_file()

    meta = json.loads((out_dir / "part.json").read_text(encoding="utf-8"))
    assert meta["part_id"] == "Jimothy"


def test_batch_extractor_directory(tmp_path):
    ipt_dir = Path("source_files/inventor_files")
    if not ipt_dir.exists():
        pytest.skip("inventor_files dir not present")

    batch = BatchExtractor(output_root=tmp_path / "batch_out", mode="headless")
    index_data = batch.process_directory(ipt_dir)

    assert index_data["total_models"] >= 1
    assert index_data["successful"] >= 1
    assert (tmp_path / "batch_out" / "dataset_index.json").is_file()
