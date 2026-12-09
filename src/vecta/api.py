"""FastAPI service: named in-memory collections with filtered vector search and hybrid BM25 + RRF."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from vecta import __version__
from vecta.cascade_rrf import (
    KnowledgeTreeNode,
    compute_knowledge_tree_coverage,
    quantile_pruned_rrf_cascade,
)
from vecta.external_context_slicer import ExternalContextVariableSlicer
from vecta.graph import HNSWIndex
from vecta.hybrid import BM25, reciprocal_rank_fusion
from vecta.quantize import FlatIndex
from vecta.semantic_id_beam import (
    CatalogItemSemanticID,
    SemanticTrieBeamIndex,
    audit_subword_fertility,
)


class CreateCollection(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    dim: int = Field(ge=1, le=4096)
    index: Literal["hnsw", "flat"] = "hnsw"
    metric: Literal["l2", "cosine"] = "cosine"
    m: int = Field(default=16, ge=2, le=128)
    ef_construction: int = Field(default=100, ge=4, le=2000)


class AddPoints(BaseModel):
    vectors: list[list[float]] = Field(min_length=1)
    texts: list[str] | None = None
    metadata: list[dict[str, Any]] | None = None


class SearchRequest(BaseModel):
    vector: list[float]
    k: int = Field(default=10, ge=1, le=1000)
    ef: int = Field(default=64, ge=1, le=4096)
    filter: dict[str, Any] | None = None


class HybridRequest(SearchRequest):
    text: str = Field(min_length=1)
    rrf_c: float = Field(default=60.0, gt=0)


class CascadeHybridRequest(HybridRequest):
    keep_quantile: float = Field(default=0.50, gt=0.0, le=1.0)


class TreeNodeInput(BaseModel):
    node_id: str = Field(min_length=1)
    parent_id: str | None = None
    covered: bool
    weight: float = Field(default=1.0, gt=0.0)


class TreeCoverageRequest(BaseModel):
    nodes: list[TreeNodeInput] = Field(min_length=1)


class CatalogSemanticItemInput(BaseModel):
    item_id: str = Field(min_length=1)
    semantic_tokens: list[int] = Field(min_length=1)
    title: str = ""


class SemanticBeamRequest(BaseModel):
    items: list[CatalogSemanticItemInput] = Field(min_length=1)
    step_log_probs: list[list[float]] = Field(min_length=1)
    beam_width: int = Field(default=4, ge=1, le=64)
    top_k: int = Field(default=3, ge=1, le=64)
    audit_identifiers: list[str] | None = None


class ExternalSliceRequest(BaseModel):
    var_id: str = Field(min_length=1)
    raw_text: str = Field(min_length=1)
    query_terms: list[str] = Field(min_length=1)
    max_lines_per_slice: int = Field(default=40, ge=4, le=2000)
    overlap_lines: int = Field(default=4, ge=0, le=500)
    top_k: int = Field(default=3, ge=1, le=50)


class Hit(BaseModel):
    id: int
    score: float
    text: str | None
    metadata: dict[str, Any]


@dataclass
class Collection:
    spec: CreateCollection
    index: HNSWIndex | FlatIndex
    texts: list[str] = field(default_factory=list)
    metadata: list[dict[str, Any]] = field(default_factory=list)
    deleted: set[int] = field(default_factory=set)

    def matches(self, i: int, flt: dict[str, Any] | None) -> bool:
        if i in self.deleted:
            return False
        return flt is None or all(self.metadata[i].get(k) == v for k, v in flt.items())

    def vector_search(self, req: SearchRequest) -> list[tuple[int, float]]:
        if len(req.vector) != self.spec.dim:
            raise HTTPException(status_code=422, detail=f"vector must have dim {self.spec.dim}")
        q = np.asarray([req.vector], dtype=np.float32)
        if isinstance(self.index, HNSWIndex):
            flt = req.filter
            ids, d = self.index.search(q, req.k, ef=req.ef, filter_fn=lambda i: self.matches(i, flt))
        else:
            n = self.index.vectors.shape[0]
            ids, d = self.index.search(q, n)
            keep = [j for j in range(n) if ids[0, j] >= 0 and self.matches(int(ids[0, j]), req.filter)]
            ids, d = ids[:, keep[: req.k]], d[:, keep[: req.k]]
        return [(int(i), float(x)) for i, x in zip(ids[0], d[0], strict=True) if i >= 0]

    def hit(self, i: int, score: float) -> Hit:
        return Hit(id=i, score=score, text=self.texts[i] or None, metadata=self.metadata[i])


def create_app() -> FastAPI:
    app = FastAPI(title="Vecta", version=__version__)
    collections: dict[str, Collection] = {}

    def get(name: str) -> Collection:
        if name not in collections:
            raise HTTPException(status_code=404, detail=f"collection {name!r} not found")
        return collections[name]

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/v1/collections", status_code=201)
    def create(spec: CreateCollection) -> dict[str, Any]:
        if spec.name in collections:
            raise HTTPException(status_code=409, detail="collection already exists")
        index: HNSWIndex | FlatIndex
        if spec.index == "hnsw":
            index = HNSWIndex(spec.dim, m=spec.m, ef_construction=spec.ef_construction, metric=spec.metric)
        else:
            index = FlatIndex(spec.dim, metric=spec.metric)
        collections[spec.name] = Collection(spec=spec, index=index)
        return spec.model_dump()

    @app.get("/v1/collections")
    def list_collections() -> list[dict[str, Any]]:
        return [
            {"name": n, "size": len(c.index) - len(c.deleted), "index": c.spec.index}
            for n, c in collections.items()
        ]

    @app.post("/v1/collections/{name}/points")
    def add(name: str, body: AddPoints) -> dict[str, list[int]]:
        col = get(name)
        n = len(body.vectors)
        if any(len(v) != col.spec.dim for v in body.vectors):
            raise HTTPException(status_code=422, detail=f"all vectors must have dim {col.spec.dim}")
        for extra, label in ((body.texts, "texts"), (body.metadata, "metadata")):
            if extra is not None and len(extra) != n:
                raise HTTPException(status_code=422, detail=f"{label} must match the number of vectors")
        ids = col.index.add(np.asarray(body.vectors, dtype=np.float32))
        col.texts.extend(body.texts or [""] * n)
        col.metadata.extend(body.metadata or [{} for _ in range(n)])
        return {"ids": ids.tolist()}

    @app.delete("/v1/collections/{name}/points/{point_id}")
    def delete(name: str, point_id: int) -> dict[str, int]:
        col = get(name)
        if not 0 <= point_id < len(col.metadata):
            raise HTTPException(status_code=404, detail="point not found")
        col.deleted.add(point_id)
        return {"deleted": point_id}

    @app.post("/v1/collections/{name}/search", response_model=list[Hit])
    def search(name: str, req: SearchRequest) -> list[Hit]:
        col = get(name)
        return [col.hit(i, d) for i, d in col.vector_search(req)]

    @app.post("/v1/collections/{name}/hybrid", response_model=list[Hit])
    def hybrid(name: str, req: HybridRequest) -> list[Hit]:
        col = get(name)
        if not any(col.texts):
            raise HTTPException(status_code=422, detail="collection has no texts for BM25")
        dense = [i for i, _ in col.vector_search(req.model_copy(update={"k": max(req.k, 50)}))]
        lexical = [i for i in BM25(col.texts).search(req.text, max(req.k, 50)) if col.matches(i, req.filter)]
        fused = reciprocal_rank_fusion([dense, lexical], k=req.k, c=req.rrf_c)
        return [col.hit(i, s) for i, s in fused]

    @app.post("/v1/collections/{name}/cascade-hybrid")
    def cascade_hybrid(name: str, req: CascadeHybridRequest) -> dict[str, Any]:
        col = get(name)
        if not any(col.texts):
            raise HTTPException(status_code=422, detail="collection has no texts for BM25")
        bm = BM25(col.texts)
        dense_pairs = col.vector_search(req.model_copy(update={"k": max(req.k, 50)}))
        dense_ids = [i for i, _ in dense_pairs]
        dense_map = dict(dense_pairs)
        lex_scores = bm.scores(req.text)
        lexical_ids = [i for i in bm.search(req.text, max(req.k, 50)) if col.matches(i, req.filter)]

        def _rerank(cand_ids: Any) -> list[float]:
            out: list[float] = []
            for cid in cand_ids:
                # Late-interaction combination of normalized lexical score and inverse vector distance
                d_val = dense_map.get(int(cid), 10.0)
                vec_sim = 1.0 / (1.0 + max(0.0, d_val))
                out.append(float(lex_scores[int(cid)]) + vec_sim)
            return out

        res = quantile_pruned_rrf_cascade(
            lexical_ids,
            dense_ids,
            _rerank,
            k=req.k,
            rrf_c=req.rrf_c,
            keep_quantile=req.keep_quantile,
        )
        return {
            "hits": [col.hit(i, s).model_dump() for i, s in res.hits],
            "stage1_union_candidates": res.stage1_union_candidates,
            "stage2_evaluated_candidates": res.stage2_evaluated_candidates,
            "pruning_speedup_factor": res.pruning_speedup_factor,
            "quantile_cutoff_score": res.quantile_cutoff_score,
        }

    @app.post("/v1/eval/knowledge-tree")
    def eval_knowledge_tree(req: TreeCoverageRequest) -> dict[str, float | int]:
        try:
            rep = compute_knowledge_tree_coverage(
                [
                    KnowledgeTreeNode(
                        node_id=n.node_id,
                        parent_id=n.parent_id,
                        covered=n.covered,
                        weight=n.weight,
                    )
                    for n in req.nodes
                ]
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "total_nodes": rep.total_nodes,
            "covered_nodes": rep.covered_nodes,
            "root_breadth_coverage": rep.root_breadth_coverage,
            "max_depth": rep.max_depth,
            "depth_weighted_coverage": rep.depth_weighted_coverage,
            "geometric_breadth_depth_score": rep.geometric_breadth_depth_score,
        }

    @app.post("/v1/catalog/semantic-beam")
    def catalog_semantic_beam(req: SemanticBeamRequest) -> dict[str, Any]:
        try:
            idx = SemanticTrieBeamIndex(
                [
                    CatalogItemSemanticID(
                        item_id=it.item_id,
                        semantic_tokens=tuple(it.semantic_tokens),
                        title=it.title,
                    )
                    for it in req.items
                ]
            )
            beams = idx.constrained_beam_search(
                req.step_log_probs,
                beam_width=req.beam_width,
                top_k=req.top_k,
            )
            fertility_payload: dict[str, Any] | None = None
            if req.audit_identifiers:
                f_rep = audit_subword_fertility(req.audit_identifiers)
                fertility_payload = {
                    "total_identifiers": f_rep.total_identifiers,
                    "mean_fertility": f_rep.mean_fertility,
                    "max_fertility": f_rep.max_fertility,
                    "high_fertility_identifiers": list(f_rep.high_fertility_identifiers),
                    "recommend_hybrid_lexical_guard": f_rep.recommend_hybrid_lexical_guard,
                }
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return {
            "catalog_size": idx.size,
            "depth": idx.depth,
            "beams": [
                {
                    "item_id": b.item_id,
                    "semantic_tokens": list(b.semantic_tokens),
                    "cumulative_log_prob": b.cumulative_log_prob,
                    "title": b.title,
                }
                for b in beams
            ],
            "fertility_audit": fertility_payload,
        }

    @app.post("/v1/context/external-slice")
    def external_context_slice(req: ExternalSliceRequest) -> dict[str, Any]:
        try:
            slicer = ExternalContextVariableSlicer(
                max_lines_per_slice=req.max_lines_per_slice,
                overlap_lines=req.overlap_lines,
            )
            handle = slicer.register_corpus(req.var_id, req.raw_text)
            matched = slicer.search_slices(req.var_id, req.query_terms, top_k=req.top_k)
            chosen_indices = [m.slice_index for m in matched] or [0]
            savings = slicer.evaluate_compaction_savings(req.var_id, selected_slice_indices=chosen_indices)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return {
            "var_id": handle.var_id,
            "total_lines": handle.total_lines,
            "estimated_tokens": handle.estimated_tokens,
            "matched_slices": [
                {
                    "slice_index": m.slice_index,
                    "start_line": m.start_line,
                    "end_line": m.end_line,
                    "slice_tokens": m.slice_tokens,
                }
                for m in matched
            ],
            "savings_ratio": savings.savings_ratio,
            "tokens_saved": savings.tokens_saved,
        }

    return app
