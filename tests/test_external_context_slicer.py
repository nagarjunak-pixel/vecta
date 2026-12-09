"""Tests for ExternalContextVariableSlicer (v1.3.0)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from vecta.api import create_app
from vecta.external_context_slicer import ExternalContextVariableSlicer


def test_external_context_slicer_windows_search_and_compaction_savings() -> None:
    with pytest.raises(ValueError, match="max_lines_per_slice"):
        ExternalContextVariableSlicer(max_lines_per_slice=2)
    with pytest.raises(ValueError, match="overlap_lines"):
        ExternalContextVariableSlicer(max_lines_per_slice=10, overlap_lines=10)

    slicer = ExternalContextVariableSlicer(max_lines_per_slice=10, overlap_lines=2)
    with pytest.raises(ValueError, match="var_id"):
        slicer.register_corpus("   ", "valid")
    with pytest.raises(ValueError, match="raw_text"):
        slicer.register_corpus("bom", "   ")
    with pytest.raises(KeyError):
        slicer.list_slices("missing")

    corpus = "\n".join(
        f"Line {i:03d}: SKU-VALVE-{i:03d} pressure_rating=450bar lead_time=14d" for i in range(1, 121)
    )
    handle = slicer.register_corpus("erp-bom-catalog", corpus)
    assert handle.total_lines == 120
    assert len(handle.sha256) == 64

    slices = slicer.list_slices("erp-bom-catalog")
    assert len(slices) >= 14
    assert slices[0].start_line == 1
    assert slices[0].end_line == 10
    assert slices[1].start_line == 9  # 2-line overlap preserved

    with pytest.raises(ValueError, match="top_k"):
        slicer.search_slices("erp-bom-catalog", ["SKU"], top_k=0)
    with pytest.raises(ValueError, match="query_terms"):
        slicer.search_slices("erp-bom-catalog", ["  "])

    hits = slicer.search_slices("erp-bom-catalog", ["SKU-VALVE-055"], top_k=2)
    assert len(hits) >= 1
    assert "SKU-VALVE-055" in hits[0].content

    with pytest.raises(ValueError, match="selected_slice_indices"):
        slicer.evaluate_compaction_savings("erp-bom-catalog", selected_slice_indices=[])
    with pytest.raises(ValueError, match="compaction_overhead_factor"):
        slicer.evaluate_compaction_savings(
            "erp-bom-catalog", selected_slice_indices=[0], compaction_overhead_factor=-0.1
        )
    with pytest.raises(KeyError):
        slicer.evaluate_compaction_savings("missing", selected_slice_indices=[0])
    with pytest.raises(ValueError, match="out of range"):
        slicer.evaluate_compaction_savings("erp-bom-catalog", selected_slice_indices=[999])

    sav = slicer.evaluate_compaction_savings(
        "erp-bom-catalog", selected_slice_indices=[0, hits[0].slice_index]
    )
    assert sav.savings_ratio > 0.75
    assert sav.tokens_saved > 1000


def test_fastapi_external_slice_endpoint() -> None:
    client = TestClient(create_app())
    raw = "\n".join(f"item-{i} flange-spec-{i}" for i in range(60))
    resp = client.post(
        "/v1/context/external-slice",
        json={
            "var_id": "cat-1",
            "raw_text": raw,
            "query_terms": ["flange-spec-42"],
            "max_lines_per_slice": 10,
            "overlap_lines": 2,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["savings_ratio"] > 0.5
    assert len(body["matched_slices"]) == 1

    bad = client.post(
        "/v1/context/external-slice",
        json={
            "var_id": "cat-1",
            "raw_text": raw,
            "query_terms": ["flange"],
            "max_lines_per_slice": 8,
            "overlap_lines": 8,
        },
    )
    assert bad.status_code == 422
