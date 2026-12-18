"""Optional, dependency-free candidate reranking for ModernBookNLP.

The candidate list contains entity mention indices and softmax probabilities.
This module aggregates probability by first-pass COREF identity, optionally
adds a local dialogue-neighbour prior, and optionally abstains on a small
identity-score margin. COREF 0 is the narrator identity, not unknown.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Mapping, Optional, Sequence

Candidate = tuple[int, float]


def _valid_coref_id(value: Any) -> bool:
    return value is not None and not (
        isinstance(value, str) and value.strip().lower() in {"", "none", "null"}
    )


def _coref_for_mention(mention: Optional[int], entity_coref_ids: Sequence[Any]) -> Any:
    if mention is None or mention < 0 or mention >= len(entity_coref_ids):
        return None
    value = entity_coref_ids[mention]
    return value if _valid_coref_id(value) else None


def _aggregate(candidates, entity_coref_ids, method):
    groups = {}
    for rank, (entity_index, probability) in enumerate(candidates, start=1):
        if entity_index < 0 or entity_index >= len(entity_coref_ids):
            continue
        coref_id = entity_coref_ids[entity_index]
        if not _valid_coref_id(coref_id):
            continue
        probability = float(probability)
        if not math.isfinite(probability) or probability < 0:
            continue
        item = groups.setdefault(coref_id, {
            "sum": 0.0, "max": -1.0, "best_probability": -1.0,
            "best_mention": entity_index, "best_rank": rank,
        })
        item["sum"] += probability
        item["max"] = max(item["max"], probability)
        if probability > item["best_probability"]:
            item["best_probability"] = probability
            item["best_mention"] = entity_index
            item["best_rank"] = rank
    for item in groups.values():
        item["score"] = item[method]
    return groups


def chapter_groups_from_tokens(quotes, tokens, marker="NEWCHAPTERABC"):
    """Return a chapter ID per quote using a token marker in prepared text."""
    chapter = 0
    chapter_at_token = []
    for token in tokens:
        text = str(getattr(token, "text", token))
        if marker and marker in text:
            chapter += 1
        chapter_at_token.append(chapter)
    result = []
    for start, _end in quotes:
        result.append(chapter_at_token[start] if 0 <= start < len(chapter_at_token) else None)
    return result


def rerank_quote_mentions(
    quotes: Sequence[tuple[int, int]],
    candidate_scores_by_quote: Mapping[int, Sequence[Candidate]],
    baseline_mentions: Mapping[int, Optional[int]] | Sequence[Optional[int]],
    entity_coref_ids: Sequence[Any],
    *,
    identity_aggregation: str = "sum",
    dialogue_weight: float = 0.0,
    dialogue_max_gap_tokens: int = 100,
    dialogue_groups: Optional[Sequence[Any]] = None,
    abstain_margin: Optional[float] = None,
) -> list[Optional[int]]:
    """Return selected entity indices aligned to quotes; None means abstain.

    Sum aggregation is the tested identity-level method. Dialogue weight adds
    to the log identity score for each adjacent original prediction of that
    identity. Neighbours are restricted to the same supplied chapter group.
    The abstention margin is a book-specific experimental threshold, not a
    calibrated confidence estimate.
    """
    if identity_aggregation not in {"sum", "max"}:
        raise ValueError("identity_aggregation must be 'sum' or 'max'")
    if dialogue_weight < 0 or dialogue_max_gap_tokens < 0:
        raise ValueError("dialogue_weight and dialogue_max_gap_tokens must be non-negative")
    if abstain_margin is not None and abstain_margin < 0:
        raise ValueError("abstain_margin cannot be negative")
    if dialogue_groups is not None and len(dialogue_groups) != len(quotes):
        raise ValueError("dialogue_groups must contain one item per quote")

    def baseline_at(index):
        if isinstance(baseline_mentions, Mapping):
            value = baseline_mentions.get(index)
        else:
            value = baseline_mentions[index] if index < len(baseline_mentions) else None
        return None if value is None else int(value)

    baseline_speaker = {
        qi: _coref_for_mention(baseline_at(qi), entity_coref_ids)
        for qi in range(len(quotes))
    }
    groups_by_quote = {}
    chosen = [None] * len(quotes)

    for qi in range(len(quotes)):
        candidates = candidate_scores_by_quote.get(qi)
        if not candidates:
            chosen[qi] = baseline_at(qi)
            continue
        groups = _aggregate(candidates, entity_coref_ids, identity_aggregation)
        groups_by_quote[qi] = groups
        if not groups:
            chosen[qi] = None
            continue
        ranked = sorted(
            groups.items(),
            key=lambda pair: (-pair[1]["score"], pair[1]["best_rank"], str(pair[0])),
        )
        top_id, top = ranked[0]
        second = ranked[1][1]["score"] if len(ranked) > 1 else 0.0
        margin = top["score"] - second
        if abstain_margin is not None and margin < abstain_margin:
            chosen[qi] = None
        else:
            chosen[qi] = int(top["best_mention"])

    if dialogue_weight == 0:
        return chosen

    order = sorted(range(len(quotes)), key=lambda qi: (quotes[qi][0], quotes[qi][1], qi))
    votes = defaultdict(Counter)
    for pos, qi in enumerate(order):
        current_group = dialogue_groups[qi] if dialogue_groups is not None else None
        for neighbour_pos in (pos - 1, pos + 1):
            if neighbour_pos < 0 or neighbour_pos >= len(order):
                continue
            neighbour = order[neighbour_pos]
            neighbour_group = dialogue_groups[neighbour] if dialogue_groups is not None else None
            gap = (quotes[qi][0] - quotes[neighbour][1] - 1) if neighbour_pos < pos else (
                quotes[neighbour][0] - quotes[qi][1] - 1
            )
            same_group = dialogue_groups is None or current_group == neighbour_group
            if same_group and 0 <= gap <= dialogue_max_gap_tokens:
                cid = baseline_speaker[neighbour]
                if cid is not None:
                    votes[qi][cid] += 1

    for qi, groups in groups_by_quote.items():
        if chosen[qi] is None:
            continue
        ranked = sorted(
            groups.items(),
            key=lambda pair: (
                -(math.log(max(pair[1]["score"], 1e-12)) + dialogue_weight * votes[qi][pair[0]]),
                pair[1]["best_rank"], str(pair[0]),
            ),
        )
        chosen[qi] = int(ranked[0][1]["best_mention"])
    return chosen
