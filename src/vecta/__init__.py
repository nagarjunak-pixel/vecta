"""Vecta: vector search engine with HNSW, IVF-PQ, RaBitQ-style binary codes and hybrid retrieval."""

from vecta.cascade_rrf import (
    KnowledgeTreeCoverageReport,
    KnowledgeTreeNode,
    PrunedCascadeResult,
    compute_knowledge_tree_coverage,
    quantile_pruned_rrf_cascade,
)
from vecta.datasets import Dataset, clustered_gaussians, recall_at_k
from vecta.external_context_slicer import (
    CompactionSavingsReport,
    ContextSliceView,
    ContextVariableHandle,
    ExternalContextVariableSlicer,
)
from vecta.graph import BinaryIndex, HNSWIndex
from vecta.hybrid import BM25, reciprocal_rank_fusion
from vecta.kernels import KernelBridge, get_bridge
from vecta.quantize import FlatIndex, IVFPQIndex, ProductQuantizer, kmeans
from vecta.semantic_id_beam import (
    CatalogItemSemanticID,
    DecodedCatalogBeam,
    SemanticTrieBeamIndex,
    SubwordFertilityReport,
    audit_subword_fertility,
)

__version__ = "1.3.0"

__all__ = [
    "BM25",
    "BinaryIndex",
    "CatalogItemSemanticID",
    "CompactionSavingsReport",
    "ContextSliceView",
    "ContextVariableHandle",
    "Dataset",
    "DecodedCatalogBeam",
    "ExternalContextVariableSlicer",
    "FlatIndex",
    "HNSWIndex",
    "IVFPQIndex",
    "KernelBridge",
    "KnowledgeTreeCoverageReport",
    "KnowledgeTreeNode",
    "ProductQuantizer",
    "PrunedCascadeResult",
    "SemanticTrieBeamIndex",
    "SubwordFertilityReport",
    "__version__",
    "audit_subword_fertility",
    "clustered_gaussians",
    "compute_knowledge_tree_coverage",
    "get_bridge",
    "kmeans",
    "quantile_pruned_rrf_cascade",
    "recall_at_k",
    "reciprocal_rank_fusion",
]
