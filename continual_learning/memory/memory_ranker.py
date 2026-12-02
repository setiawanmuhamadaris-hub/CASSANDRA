"""Multi-factor memory candidate ranker for CASSANDRA (M4.2).

Ranks retrieved personal memory candidates using five explicit factors:
- Relevance (lexical/FTS5/category match against the current user query)
- Recency (time decay from ``updated_at``)
- Importance (stored importance weight in [0, 1])
- Confidence (extraction confidence in [0, 1])
- Expiration status (strictly rejects expired/non-active items and applies a
  slight urgency/validity adjustment for active expiring commitments)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Sequence

from continual_learning.memory.memory_manager import MemoryItem, parse_iso_utc
from continual_learning.memory.memory_policy import MemoryStatus


@dataclass(frozen=True)
class RankedMemory:
    """Memory item paired with transparent multi-factor ranking breakdown."""

    item: MemoryItem
    final_score: float
    relevance_score: float
    recency_score: float
    importance_score: float
    confidence_score: float
    expiration_factor: float


class MemoryRanker:
    """Deterministic multi-factor ranker for personal memory retrieval."""

    def __init__(
        self,
        *,
        weight_relevance: float = 0.45,
        weight_recency: float = 0.15,
        weight_importance: float = 0.22,
        weight_confidence: float = 0.18,
        recency_half_life_days: float = 30.0,
        min_relevance_threshold: float = 0.15,
    ) -> None:
        total_w = weight_relevance + weight_recency + weight_importance + weight_confidence
        if total_w <= 0:
            raise ValueError("Ranking weights must sum to a positive value.")
        self._w_rel = weight_relevance / total_w
        self._w_rec = weight_recency / total_w
        self._w_imp = weight_importance / total_w
        self._w_conf = weight_confidence / total_w
        self._half_life_days = max(1.0, float(recency_half_life_days))
        self._min_relevance = max(0.0, min(1.0, float(min_relevance_threshold)))

    def score_recency(self, updated_at: str, now_dt: datetime) -> float:
        """Exponential decay recency score in (0, 1]."""
        dt = parse_iso_utc(updated_at)
        if dt is None:
            return 0.5
        age_days = max(0.0, (now_dt - dt).total_seconds() / 86400.0)
        return round(math.exp(-math.log(2.0) * age_days / self._half_life_days), 4)

    @staticmethod
    def score_expiration(item: MemoryItem, now_dt: datetime) -> float:
        """Return 0.0 if expired/inactive, otherwise a validity factor in (0, 1.1]."""
        if item.status != MemoryStatus.ACTIVE.value:
            return 0.0
        if not item.expires_at:
            return 1.0
        exp_dt = parse_iso_utc(item.expires_at)
        if exp_dt is None:
            return 1.0
        remaining_hours = (exp_dt - now_dt).total_seconds() / 3600.0
        if remaining_hours <= 0:
            return 0.0
        # Active upcoming temporary commitment within 48h gets a slight freshness boost
        if remaining_hours <= 48.0:
            return 1.08
        return 1.0

    def rank(
        self,
        candidates: Sequence[tuple[MemoryItem, float]],
        *,
        top_k: int = 5,
        now_utc: Optional[datetime] = None,
    ) -> list[RankedMemory]:
        """Filter invalid/irrelevant items and return top-K ranked memories."""
        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        ranked: list[RankedMemory] = []

        for item, raw_rel in candidates:
            rel = max(0.0, min(1.0, float(raw_rel)))
            if rel < self._min_relevance:
                continue

            exp_factor = self.score_expiration(item, now_dt)
            if exp_factor <= 0.0:
                continue

            rec = self.score_recency(item.updated_at, now_dt)
            imp = max(0.0, min(1.0, float(item.importance)))
            conf = max(0.0, min(1.0, float(item.confidence)))

            combined = (
                self._w_rel * rel
                + self._w_rec * rec
                + self._w_imp * imp
                + self._w_conf * conf
            ) * exp_factor

            ranked.append(
                RankedMemory(
                    item=item,
                    final_score=round(combined, 4),
                    relevance_score=round(rel, 4),
                    recency_score=rec,
                    importance_score=round(imp, 4),
                    confidence_score=round(conf, 4),
                    expiration_factor=round(exp_factor, 4),
                )
            )

        ranked.sort(
            key=lambda r: (r.final_score, r.relevance_score, r.item.updated_at),
            reverse=True,
        )
        return ranked[: max(1, int(top_k))]
