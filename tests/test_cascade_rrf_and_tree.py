"""Tests for 3-stage quantile-pruned RRF cascades and knowledge-tree rubric coverage."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest
from fastapi.testclient import TestClient

from vecta.api import create_app
from vecta.cascade_rrf import (
    KnowledgeTreeNode,
    compute_knowledge_tree_coverage,
    quantile_pruned_rrf_cascade,
)


def test_quantile_pruned_rrf_cascade_prunes_stage2_and_preserves_top_hits() -> None:
    lexical = list(range(0, 40))
    dense = [5, 2, 0, 8, 12, *range(40, 75)]
    evaluated_seen: list[int] = []

    def reranker(cands: Sequence[int]) -> list[float]:
        ids = list(cands)
        evaluated_seen.extend(ids)
        # Promote doc 5 and doc 2 strongly
        return [100.0 if doc_id in {2, 5} else 1.0 / (1.0 + doc_id) for doc_id in ids]

    res = quantile_pruned_rrf_cascade(
        lexical, dense, reranker, k=5, rrf_c=60.0, keep_quantile=0.35, min_stage2_budget=8
    )
    assert res.stage1_union_candidates == len(set(lexical) | set(dense))
    assert res.stage2_evaluated_candidates < res.stage1_union_candidates
    assert res.pruning_speedup_factor > 1.5
    top_ids = [doc_id for doc_id, _ in res.hits]
    assert 5 in top_ids and 2 in top_ids

    empty = quantile_pruned_rrf_cascade([], [-1], lambda xs: [0.0 for _ in xs], k=3)
    assert empty.hits == ()
    assert empty.stage1_union_candidates == 0

    with pytest.raises(ValueError):
        quantile_pruned_rrf_cascade([1], [1], lambda xs: [1.0], k=0)
    with pytest.raises(ValueError):
        quantile_pruned_rrf_cascade([1], [1], lambda xs: [1.0], rrf_c=0.0)
    with pytest.raises(ValueError):
        quantile_pruned_rrf_cascade([1], [1], lambda xs: [1.0], keep_quantile=0.0)
    with pytest.raises(ValueError, match="one score"):
        quantile_pruned_rrf_cascade([1, 2], [2, 3], lambda xs: [1.0])


def test_knowledge_tree_coverage_enforces_ancestral_gating_and_detects_cycles() -> None:
    nodes = [
        KnowledgeTreeNode("r1", None, covered=True),
        KnowledgeTreeNode("c1", "r1", covered=True),
        KnowledgeTreeNode("g1", "c1", covered=True),
        KnowledgeTreeNode("r2", None, covered=False),
        # Leaf under uncovered root r2 should NOT count as covered!
        KnowledgeTreeNode("c2_orphan_claim", "r2", covered=True),
    ]
    rep = compute_knowledge_tree_coverage(nodes)
    assert rep.total_nodes == 5
    assert rep.covered_nodes == 3
    assert math.isclose(rep.root_breadth_coverage, 0.5)
    assert rep.max_depth == 3
    assert 0.4 < rep.geometric_breadth_depth_score < 0.7

    with pytest.raises(ValueError, match="non-empty"):
        compute_knowledge_tree_coverage([])
    with pytest.raises(ValueError, match="Duplicate"):
        compute_knowledge_tree_coverage(
            [KnowledgeTreeNode("dup", None, True), KnowledgeTreeNode("dup", None, False)]
        )
    with pytest.raises(ValueError, match="weight"):
        compute_knowledge_tree_coverage([KnowledgeTreeNode("w", None, True, weight=0.0)])
    with pytest.raises(ValueError, match="Unknown parent_id"):
        compute_knowledge_tree_coverage([KnowledgeTreeNode("n1", "missing", True)])
    with pytest.raises(ValueError, match="Cycle"):
        compute_knowledge_tree_coverage(
            [
                KnowledgeTreeNode("a", "b", True),
                KnowledgeTreeNode("b", "a", True),
            ]
        )


def test_api_v110_cascade_hybrid_and_knowledge_tree_endpoints() -> None:
    client = TestClient(create_app())
    client.post("/v1/collections", json={"name": "docs", "dim": 4, "index": "flat"})
    client.post(
        "/v1/collections/docs/points",
        json={
            "vectors": [
                [1.0, 0.0, 0.0, 0.0],
                [0.9, 0.1, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            "texts": [
                "sap odata clean core counterfactual verification",
                "sap hana financial journal entry",
                "unrelated compiler token mask",
            ],
        },
    )
    r = client.post(
        "/v1/collections/docs/cascade-hybrid",
        json={"vector": [1.0, 0.0, 0.0, 0.0], "text": "sap odata counterfactual", "k": 2},
    )
    assert r.status_code == 200
    assert len(r.json()["hits"]) == 2

    client.post("/v1/collections", json={"name": "notext", "dim": 2, "index": "flat"})
    client.post("/v1/collections/notext/points", json={"vectors": [[1.0, 0.0]]})
    r_notext = client.post(
        "/v1/collections/notext/cascade-hybrid",
        json={"vector": [1.0, 0.0], "text": "query", "k": 1},
    )
    assert r_notext.status_code == 422

    kt = client.post(
        "/v1/eval/knowledge-tree",
        json={
            "nodes": [
                {"node_id": "root", "parent_id": None, "covered": True},
                {"node_id": "child", "parent_id": "root", "covered": True},
            ]
        },
    )
    assert kt.status_code == 200
    assert kt.json()["geometric_breadth_depth_score"] == 1.0

    kt_err = client.post(
        "/v1/eval/knowledge-tree",
        json={"nodes": [{"node_id": "n", "parent_id": "missing", "covered": True}]},
    )
    assert kt_err.status_code == 422
