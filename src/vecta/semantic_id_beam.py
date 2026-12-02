"""Prefix-shared Semantic-ID trie constrained beam search & subword fertility audit.

Implements two catalog/identifier retrieval primitives:
1. ``SemanticTrieBeamIndex``: builds a prefix-shared trie over hierarchical Semantic-ID
   tuples (e.g. RQ-VAE / PQ codebook ids) and executes constrained beam search so 100%
   of decoded top-k beams map to valid in-catalog items (zero out-of-catalog hallucinations,
   following the vLLM-GR generative recommendation pattern).
2. ``audit_subword_fertility``: detects high subword/chunk fragmentation on enterprise SKUs,
   SAP material numbers, and legal clause codes (arXiv:2611.34938), flagging queries where
   dense subword embeddings lose exact token identity and hybrid BM25 + Semantic-ID routing
   is required.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

_FRAGMENT_RE = re.compile(r"[A-Za-z]+|\d+|[^A-Za-z0-9\s]")


@dataclass(frozen=True, slots=True)
class CatalogItemSemanticID:
    """Catalog entity bound to a fixed-depth tuple of discrete Semantic-ID codebook tokens."""

    item_id: str
    semantic_tokens: tuple[int, ...]
    title: str = ""


@dataclass(frozen=True, slots=True)
class DecodedCatalogBeam:
    """Valid catalog item recovered by prefix-constrained Semantic-ID beam search."""

    item_id: str
    semantic_tokens: tuple[int, ...]
    cumulative_log_prob: float
    title: str


@dataclass(frozen=True, slots=True)
class SubwordFertilityReport:
    """Token fragmentation audit across domain identifiers (arXiv:2611.34938)."""

    total_identifiers: int
    mean_fertility: float
    max_fertility: float
    high_fertility_identifiers: tuple[str, ...]
    recommend_hybrid_lexical_guard: bool


class _TrieNode:
    __slots__ = ("children", "items")

    def __init__(self) -> None:
        self.children: dict[int, _TrieNode] = {}
        self.items: list[CatalogItemSemanticID] = []


class SemanticTrieBeamIndex:
    """Prefix-shared trie enforcing zero out-of-catalog Semantic-ID generation."""

    def __init__(self, items: Sequence[CatalogItemSemanticID]) -> None:
        if not items:
            raise ValueError("items must be non-empty")
        depth = len(items[0].semantic_tokens)
        if depth < 1:
            raise ValueError("semantic_tokens must have depth >= 1")

        self._depth = depth
        self._root = _TrieNode()
        self._item_count = 0

        seen_ids: set[str] = set()
        for item in items:
            if not item.item_id.strip():
                raise ValueError("item_id must be non-empty")
            if item.item_id in seen_ids:
                raise ValueError(f"Duplicate item_id: {item.item_id!r}")
            if len(item.semantic_tokens) != depth:
                raise ValueError(
                    f"All items must have semantic_tokens depth {depth}; got {len(item.semantic_tokens)}"
                )
            if any(tok < 0 for tok in item.semantic_tokens):
                raise ValueError("semantic_tokens must be non-negative integers")

            seen_ids.add(item.item_id)
            node = self._root
            for tok in item.semantic_tokens:
                nxt = node.children.get(tok)
                if nxt is None:
                    nxt = _TrieNode()
                    node.children[tok] = nxt
                node = nxt
            node.items.append(item)
            self._item_count += 1

    @property
    def depth(self) -> int:
        return self._depth

    @property
    def size(self) -> int:
        return self._item_count

    def allowed_next_tokens(self, prefix: Sequence[int]) -> tuple[int, ...]:
        """Return sorted valid next codebook tokens reachable from ``prefix``."""
        node = self._root
        for tok in prefix:
            nxt = node.children.get(tok)
            if nxt is None:
                return ()
            node = nxt
        return tuple(sorted(node.children.keys()))

    def constrained_beam_search(
        self,
        step_log_probs: Sequence[Sequence[float]],
        *,
        beam_width: int = 4,
        top_k: int = 3,
    ) -> tuple[DecodedCatalogBeam, ...]:
        """Decode top-k valid catalog items under prefix-trie masking."""
        if len(step_log_probs) != self._depth:
            raise ValueError(
                f"step_log_probs length ({len(step_log_probs)}) must match depth ({self._depth})"
            )
        if beam_width < 1 or top_k < 1:
            raise ValueError("beam_width and top_k must be >= 1")

        # Each beam entry: (cumulative_log_prob, prefix_tuple, trie_node)
        beams: list[tuple[float, tuple[int, ...], _TrieNode]] = [(0.0, (), self._root)]

        for step_idx, row in enumerate(step_log_probs):
            vocab_size = len(row)
            if vocab_size == 0:
                raise ValueError(f"Empty log-prob vocabulary at step {step_idx}")
            candidates: list[tuple[float, tuple[int, ...], _TrieNode]] = []
            for cum_lp, prefix, node in beams:
                for tok, child_node in node.children.items():
                    if tok >= vocab_size:
                        continue
                    lp = float(row[tok])
                    if not math.isfinite(lp):
                        continue
                    candidates.append((cum_lp + lp, (*prefix, tok), child_node))

            if not candidates:
                return ()
            candidates.sort(key=lambda b: (-b[0], b[1]))
            beams = candidates[:beam_width]

        decoded: list[DecodedCatalogBeam] = []
        for cum_lp, prefix, leaf in beams:
            for item in leaf.items:
                decoded.append(
                    DecodedCatalogBeam(
                        item_id=item.item_id,
                        semantic_tokens=prefix,
                        cumulative_log_prob=cum_lp,
                        title=item.title,
                    )
                )
        decoded.sort(key=lambda d: (-d.cumulative_log_prob, d.item_id))
        return tuple(decoded[:top_k])


def _estimate_subword_pieces(token: str) -> int:
    """Deterministic subword fragmentation proxy for BPE-style tokenizers on technical codes."""
    pieces = 0
    for frag in _FRAGMENT_RE.findall(token):
        # Long runs of digits or mixed-case identifiers split roughly every 3-4 chars in BPE
        pieces += max(1, math.ceil(len(frag) / 4))
    return max(1, pieces)


def audit_subword_fertility(
    identifiers: Sequence[str],
    *,
    max_safe_fertility: float = 2.5,
) -> SubwordFertilityReport:
    """Measure subword fragmentation per whitespace token across SKUs/clauses (arXiv:2611.34938)."""
    cleaned = [s.strip() for s in identifiers if s.strip()]
    if not cleaned:
        raise ValueError("identifiers must contain at least one non-empty string")
    if max_safe_fertility <= 1.0:
        raise ValueError("max_safe_fertility must be > 1.0")

    fertilities: list[float] = []
    flagged: list[str] = []
    for raw in cleaned:
        words = raw.split()
        subwords = sum(_estimate_subword_pieces(w) for w in words)
        fert = subwords / len(words)
        fertilities.append(fert)
        if fert > max_safe_fertility:
            flagged.append(raw)

    mean_f = sum(fertilities) / len(fertilities)
    max_f = max(fertilities)
    return SubwordFertilityReport(
        total_identifiers=len(cleaned),
        mean_fertility=mean_f,
        max_fertility=max_f,
        high_fertility_identifiers=tuple(flagged),
        recommend_hybrid_lexical_guard=bool(flagged),
    )
