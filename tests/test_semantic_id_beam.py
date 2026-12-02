"""Tests for prefix-shared Semantic-ID trie beam search and subword fertility audit."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from vecta.api import create_app
from vecta.semantic_id_beam import (
    CatalogItemSemanticID,
    SemanticTrieBeamIndex,
    audit_subword_fertility,
)


def test_semantic_trie_beam_search_masks_out_of_catalog_paths() -> None:
    catalog = [
        CatalogItemSemanticID("SKU-101", (1, 0, 2), "Hydraulic Valve Assembly"),
        CatalogItemSemanticID("SKU-102", (1, 0, 3), "Hydraulic Seal Kit"),
        CatalogItemSemanticID("SKU-201", (2, 1, 0), "SAP Adapter Module"),
    ]
    idx = SemanticTrieBeamIndex(catalog)
    assert idx.depth == 3
    assert idx.size == 3
    assert idx.allowed_next_tokens(()) == (1, 2)
    assert idx.allowed_next_tokens((1, 0)) == (2, 3)
    assert idx.allowed_next_tokens((9,)) == ()

    # Token path (0, 0, 0) has highest unconstrained score (-0.03) but is NOT in the catalog!
    step_lps = [
        [-0.01, -0.20, -0.50, -2.0],
        [-0.01, -0.30, -1.50, -2.0],
        [-0.01, -0.40, -0.10, -0.25],
    ]
    beams = idx.constrained_beam_search(step_lps, beam_width=4, top_k=3)
    assert [b.item_id for b in beams] == ["SKU-101", "SKU-102", "SKU-201"]
    assert beams[0].cumulative_log_prob == pytest.approx(-0.31)
    assert all(b.item_id.startswith("SKU-") for b in beams)

    # Non-finite or short vocab handled gracefully
    nan_lps = [
        [-0.1, float("-inf")],
        [-0.1, -0.2],
        [-0.1, -0.2],
    ]
    assert idx.constrained_beam_search(nan_lps, beam_width=2, top_k=2) == ()

    short_vocab_lps = [
        [-0.1, -0.2],  # token 2 out of vocab range -> skipped cleanly
        [-0.1],
        [-0.1, -0.2, -0.3],
    ]
    short_beams = idx.constrained_beam_search(short_vocab_lps, beam_width=2, top_k=2)
    assert [b.item_id for b in short_beams] == ["SKU-101"]


def test_semantic_trie_and_fertility_validation() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        SemanticTrieBeamIndex([])
    with pytest.raises(ValueError, match="depth >= 1"):
        SemanticTrieBeamIndex([CatalogItemSemanticID("A", ())])
    with pytest.raises(ValueError, match="non-empty"):
        SemanticTrieBeamIndex([CatalogItemSemanticID("  ", (1,))])
    with pytest.raises(ValueError, match="Duplicate"):
        SemanticTrieBeamIndex([CatalogItemSemanticID("A", (1,)), CatalogItemSemanticID("A", (2,))])
    with pytest.raises(ValueError, match="depth 2"):
        SemanticTrieBeamIndex([CatalogItemSemanticID("A", (1, 2)), CatalogItemSemanticID("B", (1,))])
    with pytest.raises(ValueError, match="non-negative"):
        SemanticTrieBeamIndex([CatalogItemSemanticID("A", (-1,))])

    idx = SemanticTrieBeamIndex([CatalogItemSemanticID("A", (0, 1))])
    with pytest.raises(ValueError, match="match depth"):
        idx.constrained_beam_search([[-0.1]])
    with pytest.raises(ValueError, match=">= 1"):
        idx.constrained_beam_search([[-0.1], [-0.1, -0.2]], beam_width=0)
    with pytest.raises(ValueError, match="Empty log-prob"):
        idx.constrained_beam_search([[], [-0.1, -0.2]])

    rep = audit_subword_fertility(
        ["hydraulic pump", "MAT-S4H-9940-REV12B", "Art.42(3)(b)-GDPR"],
        max_safe_fertility=2.5,
    )
    assert rep.total_identifiers == 3
    assert rep.recommend_hybrid_lexical_guard is True
    assert "MAT-S4H-9940-REV12B" in rep.high_fertility_identifiers
    assert math.isfinite(rep.mean_fertility)

    clean_rep = audit_subword_fertility(["pump valve", "motor seal"], max_safe_fertility=2.5)
    assert clean_rep.recommend_hybrid_lexical_guard is False

    with pytest.raises(ValueError, match="non-empty"):
        audit_subword_fertility(["   "])
    with pytest.raises(ValueError, match="> 1.0"):
        audit_subword_fertility(["SKU-1"], max_safe_fertility=1.0)


def test_api_catalog_semantic_beam_endpoint() -> None:
    client = TestClient(create_app())
    r = client.post(
        "/v1/catalog/semantic-beam",
        json={
            "items": [
                {"item_id": "MAT-01", "semantic_tokens": [0, 1], "title": "Bearing"},
                {"item_id": "MAT-02", "semantic_tokens": [1, 0], "title": "Gasket"},
            ],
            "step_log_probs": [[-0.2, -0.5], [-0.4, -0.1]],
            "beam_width": 4,
            "top_k": 2,
            "audit_identifiers": ["MAT-S4H-9940-REV12B", "bearing"],
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["beams"][0]["item_id"] == "MAT-01"
    assert data["fertility_audit"]["recommend_hybrid_lexical_guard"] is True

    r_err = client.post(
        "/v1/catalog/semantic-beam",
        json={
            "items": [{"item_id": "MAT-01", "semantic_tokens": [0, 1]}],
            "step_log_probs": [[-0.2]],
        },
    )
    assert r_err.status_code == 422
