"""Heterogeneous quantile-pruned RRF cascades & DRBench-style knowledge-tree coverage.

Implements a 3-stage BM25 + dense ANN + quantile-pruned late-interaction/cross-encoder
Reciprocal Rank Fusion cascade (arXiv:2611.33844) alongside hierarchical breadth-by-depth
knowledge-tree rubric evaluation (arXiv:2611.34852).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PrunedCascadeResult:
    """Output of a 3-stage quantile-pruned Reciprocal Rank Fusion cascade."""

    hits: tuple[tuple[int, float], ...]
    stage1_union_candidates: int
    stage2_evaluated_candidates: int
    pruning_speedup_factor: float
    quantile_cutoff_score: float


@dataclass(frozen=True)
class KnowledgeTreeNode:
    """Single node in a hierarchical deep-research evaluation rubric tree."""

    node_id: str
    parent_id: str | None
    covered: bool
    weight: float = 1.0


@dataclass(frozen=True)
class KnowledgeTreeCoverageReport:
    """Breadth, depth, and geometric coverage summary over a rubric tree."""

    total_nodes: int
    covered_nodes: int
    root_breadth_coverage: float
    max_depth: int
    depth_weighted_coverage: float
    geometric_breadth_depth_score: float


def quantile_pruned_rrf_cascade(
    lexical_ranking: Sequence[int],
    dense_ranking: Sequence[int],
    reranker_fn: Callable[[Sequence[int]], Sequence[float]],
    *,
    k: int = 10,
    rrf_c: float = 60.0,
    keep_quantile: float = 0.50,
    min_stage2_budget: int = 8,
) -> PrunedCascadeResult:
    """Fuse Stage-1 BM25 + dense rankings via RRF, prune below ``keep_quantile``, and re-fuse Stage-2.

    Instead of scoring the full Stage-1 union through an expensive cross-encoder, only candidates
    whose Stage-1 RRF score meets or exceeds the ``1 - keep_quantile`` percentile (subject to
    ``min_stage2_budget``) invoke ``reranker_fn``. Stage-1 and Stage-2 ranks are then combined via
    a final RRF pass (arXiv:2611.33844).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if rrf_c <= 0.0:
        raise ValueError("rrf_c must be > 0")
    if not 0.0 < keep_quantile <= 1.0:
        raise ValueError("keep_quantile must be in (0.0, 1.0]")

    stage1_scores: dict[int, float] = {}
    for ranking in (lexical_ranking, dense_ranking):
        for rank_idx, doc_id in enumerate(ranking, start=1):
            if doc_id < 0:
                continue
            stage1_scores[doc_id] = stage1_scores.get(doc_id, 0.0) + 1.0 / (rrf_c + rank_idx)

    if not stage1_scores:
        return PrunedCascadeResult(
            hits=(),
            stage1_union_candidates=0,
            stage2_evaluated_candidates=0,
            pruning_speedup_factor=1.0,
            quantile_cutoff_score=0.0,
        )

    ordered_s1 = sorted(stage1_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    n_union = len(ordered_s1)
    s1_vals = np.array([v for _, v in ordered_s1], dtype=np.float64)
    cutoff = float(np.quantile(s1_vals, 1.0 - keep_quantile))

    target_keep = max(min(n_union, max(k, min_stage2_budget)), int(math.ceil(n_union * keep_quantile)))
    shortlist_ids: list[int] = []
    for doc_id, sc in ordered_s1:
        if sc >= cutoff or len(shortlist_ids) < target_keep:
            shortlist_ids.append(doc_id)
        if len(shortlist_ids) >= target_keep and sc < cutoff:
            break
    shortlist_ids = shortlist_ids[: max(target_keep, sum(1 for _, s in ordered_s1 if s >= cutoff))]
    shortlist_ids = shortlist_ids[:n_union]

    rerank_scores = list(reranker_fn(shortlist_ids))
    if len(rerank_scores) != len(shortlist_ids):
        raise ValueError("reranker_fn must return one score per shortlisted candidate")

    stage2_ranked = [
        shortlist_ids[i]
        for i in sorted(range(len(shortlist_ids)), key=lambda idx: (-rerank_scores[idx], shortlist_ids[idx]))
    ]

    final_scores: dict[int, float] = {}
    s1_rank_only = [doc_id for doc_id, _ in ordered_s1]
    for rank_idx, doc_id in enumerate(s1_rank_only, start=1):
        final_scores[doc_id] = final_scores.get(doc_id, 0.0) + 1.0 / (rrf_c + rank_idx)
    for rank_idx, doc_id in enumerate(stage2_ranked, start=1):
        final_scores[doc_id] = final_scores.get(doc_id, 0.0) + 1.0 / (rrf_c + rank_idx)

    top_hits = tuple(sorted(final_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k])
    evaluated = len(shortlist_ids)
    speedup = n_union / evaluated if evaluated > 0 else 1.0

    return PrunedCascadeResult(
        hits=top_hits,
        stage1_union_candidates=n_union,
        stage2_evaluated_candidates=evaluated,
        pruning_speedup_factor=round(speedup, 6),
        quantile_cutoff_score=round(cutoff, 8),
    )


def compute_knowledge_tree_coverage(
    nodes: Sequence[KnowledgeTreeNode],
) -> KnowledgeTreeCoverageReport:
    """Compute root breadth, ancestral-gated depth coverage, and geometric score (arXiv:2611.34852).

    A child rubric node counts as effectively covered only when its ancestor chain is also covered,
    preventing ungrounded leaf mentions from inflating synthesis scores.
    """
    if not nodes:
        raise ValueError("nodes must be non-empty")

    by_id: dict[str, KnowledgeTreeNode] = {}
    for n in nodes:
        if n.node_id in by_id:
            raise ValueError(f"Duplicate node_id: {n.node_id!r}")
        if n.weight <= 0.0:
            raise ValueError("node weight must be > 0")
        by_id[n.node_id] = n

    for n in nodes:
        if n.parent_id is not None and n.parent_id not in by_id:
            raise ValueError(f"Unknown parent_id {n.parent_id!r} on node {n.node_id!r}")

    depth_cache: dict[str, int] = {}
    eff_cov_cache: dict[str, bool] = {}

    def _resolve(nid: str, visiting: set[str]) -> tuple[int, bool]:
        if nid in depth_cache:
            return depth_cache[nid], eff_cov_cache[nid]
        if nid in visiting:
            raise ValueError(f"Cycle detected in knowledge tree at {nid!r}")
        visiting.add(nid)
        node = by_id[nid]
        if node.parent_id is None:
            d = 1
            c = bool(node.covered)
        else:
            pd, pc = _resolve(node.parent_id, visiting)
            d = pd + 1
            c = pc and bool(node.covered)
        visiting.remove(nid)
        depth_cache[nid] = d
        eff_cov_cache[nid] = c
        return d, c

    for nid in by_id:
        _resolve(nid, set())

    roots = [n for n in nodes if n.parent_id is None]
    root_w_total = sum(r.weight for r in roots)
    root_w_cov = sum(r.weight for r in roots if eff_cov_cache[r.node_id])
    breadth = root_w_cov / root_w_total if root_w_total > 0 else 0.0

    # Weight deeper verified synthesis nodes linearly by depth level d
    depth_num = 0.0
    depth_den = 0.0
    for n in nodes:
        d = depth_cache[n.node_id]
        w = n.weight * d
        depth_den += w
        if eff_cov_cache[n.node_id]:
            depth_num += w

    depth_cov = depth_num / depth_den if depth_den > 0 else 0.0
    geom = math.sqrt(breadth * depth_cov)
    max_d = max(depth_cache.values())
    cov_cnt = sum(1 for v in eff_cov_cache.values() if v)

    return KnowledgeTreeCoverageReport(
        total_nodes=len(nodes),
        covered_nodes=cov_cnt,
        root_breadth_coverage=round(breadth, 6),
        max_depth=max_d,
        depth_weighted_coverage=round(depth_cov, 6),
        geometric_breadth_depth_score=round(geom, 6),
    )
