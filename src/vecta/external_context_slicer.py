"""Externalized RLM Context Variable Slicer for Long-Horizon Corpora (v1.3.0).

Long-horizon enterprise workflows (e.g., industrial ERP quoting across 8x-32x larger product
catalogs, supplier BOMs, and terms sheets) suffer accuracy degradation and quadratic compaction
costs when raw corpora are stuffed into the root agent context window.

``ExternalContextVariableSlicer`` keeps large corpora externalized in an indexed variable store
and projects bounded, overlap-guarded token/line slices into stateless worker sub-calls so each
sub-call remains locally in-distribution while reducing repeated context-compaction tokens.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class ContextVariableHandle:
    """Immutable pointer to an externalized corpus stored outside the root prompt."""

    var_id: str
    total_chars: int
    total_lines: int
    estimated_tokens: int
    sha256: str


@dataclass(frozen=True)
class ContextSliceView:
    """Bounded in-distribution slice materialized for a single worker sub-call."""

    var_id: str
    slice_index: int
    start_line: int
    end_line: int
    content: str
    slice_tokens: int


@dataclass(frozen=True)
class CompactionSavingsReport:
    """Token economics comparing externalized variable slicing vs repeated full-window compaction."""

    var_id: str
    subcall_count: int
    naive_compacted_tokens: int
    externalized_sliced_tokens: int
    tokens_saved: int
    savings_ratio: float


class ExternalContextVariableSlicer:
    """Stores large documents as external handles and serves bounded line/token windows."""

    def __init__(self, *, max_lines_per_slice: int = 80, overlap_lines: int = 8) -> None:
        if max_lines_per_slice < 4:
            raise ValueError("max_lines_per_slice must be >= 4")
        if overlap_lines < 0 or overlap_lines >= max_lines_per_slice:
            raise ValueError("overlap_lines must satisfy 0 <= overlap_lines < max_lines_per_slice")
        self.max_lines_per_slice = max_lines_per_slice
        self.overlap_lines = overlap_lines
        self._store: dict[str, tuple[str, list[str], ContextVariableHandle]] = {}

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        # Conservative ~4 chars/token approximation with minimum 1 for non-empty text
        stripped = text.strip()
        return max(1, (len(stripped) + 3) // 4) if stripped else 0

    def register_corpus(self, var_id: str, raw_text: str) -> ContextVariableHandle:
        clean_id = var_id.strip()
        if not clean_id:
            raise ValueError("var_id must be non-empty")
        if not raw_text.strip():
            raise ValueError("raw_text must be non-empty")

        lines = raw_text.splitlines()
        handle = ContextVariableHandle(
            var_id=clean_id,
            total_chars=len(raw_text),
            total_lines=len(lines),
            estimated_tokens=self._estimate_tokens(raw_text),
            sha256=hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
        )
        self._store[clean_id] = (raw_text, lines, handle)
        return handle

    def list_slices(self, var_id: str) -> list[ContextSliceView]:
        clean_id = var_id.strip()
        if clean_id not in self._store:
            raise KeyError(f"Unknown external context variable: {clean_id!r}")

        _, lines, _ = self._store[clean_id]
        step = self.max_lines_per_slice - self.overlap_lines
        out: list[ContextSliceView] = []
        start = 0
        idx = 0

        while start < len(lines):
            end = min(len(lines), start + self.max_lines_per_slice)
            chunk = "\n".join(lines[start:end])
            out.append(
                ContextSliceView(
                    var_id=clean_id,
                    slice_index=idx,
                    start_line=start + 1,
                    end_line=end,
                    content=chunk,
                    slice_tokens=self._estimate_tokens(chunk),
                )
            )
            if end >= len(lines):
                break
            start += step
            idx += 1

        return out

    def search_slices(self, var_id: str, query_terms: list[str], *, top_k: int = 3) -> list[ContextSliceView]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        terms = [t.strip().lower() for t in query_terms if t.strip()]
        if not terms:
            raise ValueError("query_terms must contain at least one non-empty term")

        all_slices = self.list_slices(var_id)
        scored: list[tuple[int, int, ContextSliceView]] = []
        for sl in all_slices:
            low = sl.content.lower()
            hits = sum(low.count(t) for t in terms)
            if hits > 0:
                scored.append((hits, -sl.slice_index, sl))

        scored.sort(reverse=True)
        return [item[2] for item in scored[:top_k]]

    def evaluate_compaction_savings(
        self,
        var_id: str,
        *,
        selected_slice_indices: list[int],
        compaction_overhead_factor: float = 0.35,
    ) -> CompactionSavingsReport:
        if not selected_slice_indices:
            raise ValueError("selected_slice_indices must be non-empty")
        if compaction_overhead_factor < 0.0:
            raise ValueError("compaction_overhead_factor must be >= 0")

        clean_id = var_id.strip()
        if clean_id not in self._store:
            raise KeyError(f"Unknown external context variable: {clean_id!r}")

        _, _, handle = self._store[clean_id]
        slices = self.list_slices(clean_id)
        chosen: list[ContextSliceView] = []
        for sidx in selected_slice_indices:
            if not (0 <= sidx < len(slices)):
                raise ValueError(f"slice index {sidx} out of range 0..{len(slices) - 1}")
            chosen.append(slices[sidx])

        # Naive root-window strategy carries full corpus + repeated compaction summaries across turns
        subcalls = len(chosen)
        naive_tokens = round(
            handle.estimated_tokens * (1.0 + compaction_overhead_factor * max(1, subcalls - 1))
        )
        # Externalized pointer strategy passes a compact 32-token handle + only requested slice tokens
        sliced_tokens = sum(s.slice_tokens + 32 for s in chosen)
        saved = max(0, naive_tokens - sliced_tokens)
        ratio = round(saved / naive_tokens, 6) if naive_tokens > 0 else 0.0

        return CompactionSavingsReport(
            var_id=clean_id,
            subcall_count=subcalls,
            naive_compacted_tokens=naive_tokens,
            externalized_sliced_tokens=sliced_tokens,
            tokens_saved=saved,
            savings_ratio=ratio,
        )
