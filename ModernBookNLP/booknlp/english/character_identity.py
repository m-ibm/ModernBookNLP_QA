"""Book-level character identities for quote-speaker experiments.

This module deliberately separates mention detection, identity resolution,
speaker eligibility, and quote-level scoring.  It does not invent aliases:
mentions share an identity only when the caller supplies a non-null coreference
assignment.  Unassigned mentions remain separate anonymous identities.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence


@dataclass
class CharacterIdentity:
    identity_id: str
    coref_id: Any
    member_mention_indices: list[int] = field(default_factory=list)
    label: str | None = None
    label_kind: str | None = None
    canonical_mention_index: int | None = None
    canonical_is_quoted: bool = False
    is_narrator: bool = False
    is_established: bool = False
    canonical_is_pronominal: bool = False
    aliases: list[str] = field(default_factory=list)
    label_evidence_count: int = 0


@dataclass
class CharacterIdentityRegistry:
    identities: dict[str, CharacterIdentity]
    identity_by_mention: dict[int, str]

    def identity_for_mention(self, mention_index: int) -> CharacterIdentity | None:
        identity_id = self.identity_by_mention.get(int(mention_index))
        return self.identities.get(identity_id) if identity_id is not None else None

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "identity_count": len(self.identities),
            "identities": [
                {
                    "identity_id": item.identity_id,
                    "coref_id": item.coref_id,
                    "label": item.label,
                    "label_kind": item.label_kind,
                    "is_narrator": item.is_narrator,
                    "is_established": item.is_established,
                    "member_mention_indices": list(item.member_mention_indices),
                    "canonical_mention_index": item.canonical_mention_index,
                    "canonical_is_quoted": item.canonical_is_quoted,
                    "canonical_is_pronominal": item.canonical_is_pronominal,
                    "aliases": list(item.aliases),
                    "label_evidence_count": item.label_evidence_count,
                }
                for item in self.identities.values()
            ],
        }


def _parts(category: Any) -> tuple[str, str]:
    bits = str(category).split("_", 1)
    return (bits[0], bits[-1]) if len(bits) == 2 else ("", str(category))


def _token_attr(token: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if hasattr(token, name):
            return getattr(token, name)
    return default


def _is_quoted(start: int, end: int, tokens: Sequence[Any],
               quotes: Sequence[tuple[int, int]]) -> bool:
    if start < 0 or end < start or end >= len(tokens):
        return True
    for index in {start, end}:
        value = _token_attr(tokens[index], "inQuote", "in_quote", default=False)
        if isinstance(value, str):
            if value.strip().casefold() in {"true", "1", "yes"}:
                return True
        elif bool(value):
            return True
    return any(start <= int(q_end) and end >= int(q_start)
               for q_start, q_end in quotes)


def _is_pronominal_mention(entity: Sequence[Any], tokens: Sequence[Any]) -> bool:
    start, end, category, _text = entity
    prop, _ner = _parts(category)
    if prop == "PRON":
        return True
    if int(start) < 0 or int(end) >= len(tokens) or int(end) < int(start):
        return False
    # A nominal span such as "someone" can have a PRON syntactic head.
    heads = []
    for index in range(int(start), int(end) + 1):
        token = tokens[index]
        head = int(_token_attr(token, "dephead", "syntactic_head_ID",
                               default=index))
        if head < int(start) or head > int(end):
            heads.append(index)
    if not heads:
        # Single-token/root mentions commonly point to themselves.
        heads = [
            index for index in range(int(start), int(end) + 1)
            if int(_token_attr(tokens[index], "dephead", "syntactic_head_ID",
                               default=index)) == index
        ]
    if not heads:
        heads = [int(start)]
    return any(
        str(_token_attr(tokens[index], "pos", "POS_tag", default="")).upper()
        == "PRON"
        for index in heads
    )


def build_character_identity_registry(
    entities: Sequence[Sequence[Any]],
    coref_assignments: Sequence[Any],
    tokens: Sequence[Any],
    quotes: Sequence[tuple[int, int]],
) -> CharacterIdentityRegistry:
    """Build character IDs from an existing, independently produced coref pass.

    Non-negative coreference IDs are the only evidence used to merge mentions.
    Missing/-1 assignments become one anonymous identity per mention, never a
    single shared UNKNOWN cluster.  COREF 0 is kept separate and tagged as the
    narrator; it is not interpreted as an absent/unknown speaker.
    """
    if len(entities) != len(coref_assignments):
        raise ValueError(
            "entities and coref_assignments must have the same length "
            f"({len(entities)} != {len(coref_assignments)})"
        )

    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, assignment in enumerate(coref_assignments):
        if assignment is None or assignment == -1:
            key = ("mention", str(index))
        else:
            key = ("coref", str(assignment))
        groups[key].append(index)

    identities: dict[str, CharacterIdentity] = {}
    identity_by_mention: dict[int, str] = {}

    for (kind, value), members in groups.items():
        identity_id = f"coref:{value}" if kind == "coref" else f"anonymous:{value}"
        props: Counter[str] = Counter()
        noms: Counter[str] = Counter()
        properish_noms: Counter[str] = Counter()
        aliases: Counter[str] = Counter()
        canonical_candidates: list[tuple[int, int, int]] = []

        for mention_index in members:
            start, end, category, text = entities[mention_index]
            prop, ner_type = _parts(category)
            surface = str(text).strip()
            if not surface:
                continue
            aliases[surface] += 1
            if ner_type != "PER":
                continue
            quoted = _is_quoted(int(start), int(end), tokens, quotes)
            pronominal = _is_pronominal_mention(entities[mention_index], tokens)
            if prop == "PROP" and not pronominal:
                props[surface] += 1
            elif prop == "NOM" and not pronominal:
                noms[surface] += 1
                if any(
                    str(_token_attr(tokens[token_index], "pos", "POS_tag", default="")).upper()
                    == "PROPN"
                    for token_index in range(int(start), int(end) + 1)
                ):
                    properish_noms[surface] += 1
            if ner_type == "PER" and not quoted and not pronominal and prop in {"PROP", "NOM"}:
                # Prefer proper names, then descriptions; within class prefer
                # longer spans, then the first occurrence.
                priority = 0 if prop == "PROP" else 1
                span_length = int(end) - int(start) + 1
                canonical_candidates.append((priority, -span_length, mention_index))

        label = None
        label_kind = None
        if props:
            label = props.most_common(1)[0][0]
            label_kind = "proper"
        elif noms and (
            properish_noms or noms.most_common(1)[0][1] >= 2
        ):
            # A description can name a character when it is repeated within
            # its resolved cluster, or when its span contains a proper noun
            # (e.g. "The Beast"). A lone generic common-noun description
            # ("the woman", "the boss") remains anonymous even if the cluster
            # also contains several pronouns.
            if properish_noms:
                label, label_evidence_count = properish_noms.most_common(1)[0]
            else:
                label, label_evidence_count = noms.most_common(1)[0]
            label_kind = "descriptive"
        else:
            label_evidence_count = 0

        canonical = None
        canonical_is_quoted = False
        canonical_is_pronominal = False
        if canonical_candidates:
            canonical_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
            canonical = canonical_candidates[0][2]
        else:
            # Keep a pointer for auditing, but make its quoted status explicit.
            non_pron = [
                idx for idx in members
                if _parts(entities[idx][2])[1] == "PER"
                and not _is_pronominal_mention(entities[idx], tokens)
            ]
            if non_pron:
                canonical = non_pron[0]
            else:
                any_person = [
                    idx for idx in members
                    if _parts(entities[idx][2])[1] == "PER"
                ]
                if any_person:
                    canonical = any_person[0]
            if canonical is not None:
                canonical_is_quoted = _is_quoted(
                    int(entities[canonical][0]), int(entities[canonical][1]),
                    tokens, quotes
                )
                canonical_is_pronominal = _is_pronominal_mention(
                    entities[canonical], tokens
                )

        coref_id: Any = value if kind == "coref" else None
        item = CharacterIdentity(
            identity_id=identity_id,
            coref_id=coref_id,
            member_mention_indices=list(members),
            label=label or ("Narrator" if kind == "coref" and value == "0" else None),
            label_kind=label_kind or (
                "system" if kind == "coref" and value == "0" else None
            ),
            canonical_mention_index=canonical,
            canonical_is_quoted=canonical_is_quoted,
            is_narrator=(kind == "coref" and value == "0"),
            is_established=(
                sum(
                    1 for idx in members
                    if _parts(entities[idx][2])[1] == "PER"
                    and _parts(entities[idx][2])[0] != "PRON"
                    and not _is_pronominal_mention(entities[idx], tokens)
                ) >= 2
                or bool(label)
            ),
            canonical_is_pronominal=canonical_is_pronominal,
            aliases=[surface for surface, _count in aliases.most_common()],
            label_evidence_count=(
                props.most_common(1)[0][1] if props else label_evidence_count
            ),
        )
        identities[identity_id] = item
        for mention_index in members:
            identity_by_mention[mention_index] = identity_id

    return CharacterIdentityRegistry(identities, identity_by_mention)


def build_global_character_anchor_scores(
    registry: CharacterIdentityRegistry,
    embedding_audit: Sequence[Mapping[str, Any]],
    identity_scorer,
) -> dict[int, dict[int, dict[str, dict[str, Any]]]]:
    """Score each established identity's canonical anchor against each quote.

    Quote representations come from the quote's ModernBERT context. Canonical
    anchor representations are retrieved from whichever context contains that
    anchor mention, allowing Tier B to include remote/global character anchors.
    If the same anchor was encoded in multiple overlapping contexts, retain its
    highest pair score and record the winning representation context.
    """
    quote_vectors: dict[tuple[int, int], Any] = {}
    anchor_vectors: dict[int, list[tuple[int, Any]]] = defaultdict(list)

    for record in embedding_audit:
        context_index = record.get("context_graph_index")
        if context_index is None:
            continue
        context_index = int(context_index)
        for quote_index, vector in zip(
            record.get("quote_indices", []),
            record.get("quote_embeddings", []),
        ):
            if quote_index is not None:
                quote_vectors[(int(quote_index), context_index)] = vector
        for mention_index, vector in zip(
            record.get("mention_indices", []),
            record.get("mention_embeddings", []),
        ):
            if mention_index is not None:
                anchor_vectors[int(mention_index)].append((context_index, vector))

    established = [
        identity for identity in registry.identities.values()
        if identity.is_established
        and not identity.is_narrator
        and identity.canonical_mention_index is not None
    ]

    results: dict[int, dict[int, dict[str, dict[str, Any]]]] = defaultdict(dict)
    quote_contexts: dict[int, list[tuple[int, Any]]] = defaultdict(list)
    for (quote_index, context_index), vector in quote_vectors.items():
        quote_contexts[quote_index].append((context_index, vector))

    for quote_index, contexts in quote_contexts.items():
        for context_index, quote_vector in contexts:
            identity_ids: list[str] = []
            anchor_contexts: list[int] = []
            quote_batch: list[Any] = []
            anchor_batch: list[Any] = []
            for identity in established:
                mention_index = int(identity.canonical_mention_index)
                representations = anchor_vectors.get(mention_index, [])
                for anchor_context, anchor_vector in representations:
                    identity_ids.append(identity.identity_id)
                    anchor_contexts.append(int(anchor_context))
                    quote_batch.append(quote_vector)
                    anchor_batch.append(anchor_vector)

            scored = identity_scorer(quote_batch, anchor_batch) if quote_batch else []
            if len(scored) != len(identity_ids):
                raise ValueError(
                    "identity_scorer returned a different number of scores "
                    f"({len(scored)} != {len(identity_ids)})"
                )

            best: dict[str, dict[str, Any]] = {}
            for identity_id, anchor_context, score in zip(
                identity_ids, anchor_contexts, scored
            ):
                current = best.get(identity_id)
                if current is None or float(score) > current["raw_score"]:
                    identity = registry.identities[identity_id]
                    best[identity_id] = {
                        "identity_id": identity_id,
                        "identity_label": identity.label,
                        "canonical_mention_index": identity.canonical_mention_index,
                        "raw_score": float(score),
                        "anchor_embedding_context_index": anchor_context,
                        "anchor_embedding_representations_considered": sum(
                            1 for candidate in anchor_vectors.get(
                                int(identity.canonical_mention_index), []
                            )
                        ),
                        "score_source": "cross_context_canonical_anchor",
                    }
            results[quote_index][context_index] = best

    return dict(results)


def candidate_metadata(
    quote_index: int,
    mention_index: int,
    entities: Sequence[Sequence[Any]],
    tokens: Sequence[Any],
    quotes: Sequence[tuple[int, int]],
    registry: CharacterIdentityRegistry,
    local_radius: int = 200,
    has_reporting_link: bool = False,
) -> dict[str, Any]:
    """Describe one quote/mention pair without deciding its eligibility."""
    q_start, q_end = map(int, quotes[quote_index])
    start, end, category, text = entities[mention_index]
    start, end = int(start), int(end)
    prop, ner_type = _parts(category)
    quoted = _is_quoted(start, end, tokens, quotes)
    pronominal = _is_pronominal_mention(entities[mention_index], tokens)
    if end < q_start:
        position, distance = "before", q_start - end - 1
    elif start > q_end:
        position, distance = "after", start - q_end - 1
    else:
        position, distance = "overlap", 0
    identity = registry.identity_for_mention(mention_index)
    identity_has_name = bool(identity and identity.label)
    return {
        "quote_index": int(quote_index),
        "mention_index": int(mention_index),
        "mention_text": str(text),
        "category": str(category),
        "identity_id": identity.identity_id if identity else None,
        "identity_label": identity.label if identity else None,
        "identity_is_anonymous": bool(identity and not identity.label),
        "identity_is_established": bool(identity and identity.is_established),
        "identity_is_narrator": bool(identity and identity.is_narrator),
        "canonical_mention_index": (
            identity.canonical_mention_index if identity else None
        ),
        "position": position,
        "distance_tokens": int(distance),
        "is_local": bool(distance <= local_radius),
        "is_quoted": bool(quoted),
        "is_pronominal": bool(pronominal),
        "is_person": ner_type == "PER",
        "is_proper": prop == "PROP",
        "is_nominal": prop == "NOM",
        "identity_has_name": identity_has_name,
        "has_reporting_link": bool(has_reporting_link),
    }


def candidate_policy_decision(
    metadata: Mapping[str, Any],
    policy: str,
    tier: str,
) -> dict[str, Any]:
    """Return an auditable include/penalty decision for one mention candidate."""
    if policy not in {"strict_exclusion", "downweighted"}:
        raise ValueError("policy must be strict_exclusion or downweighted")
    if tier not in {"A", "A+B"}:
        raise ValueError("tier must be A or A+B")

    reasons: list[str] = []
    included = False
    penalty = 0.0

    if not metadata["is_person"]:
        reasons.append("not_person")
    elif metadata.get("identity_is_narrator", False):
        reasons.append("narrator_identity_not_speaker_candidate")
    elif tier == "A":
        if not metadata["is_local"]:
            reasons.append("outside_local_radius")
        if metadata["position"] == "after" and not metadata["has_reporting_link"]:
            reasons.append("unlinked_future_mention")
        quoted_penalty_applied = False
        if metadata["position"] == "overlap":
            if policy == "strict_exclusion":
                reasons.append("inside_target_quote")
            else:
                penalty -= 4.0
                quoted_penalty_applied = True
                reasons.append("inside_target_quote_lower_priority")
        if policy == "strict_exclusion":
            if metadata["is_quoted"]:
                reasons.append("quoted_mention_excluded")
            if metadata["is_pronominal"]:
                reasons.append("pronominal_mention_excluded")
        else:
            if metadata["is_pronominal"]:
                penalty -= 3.0
                reasons.append("pronominal_lower_priority")
            if metadata["is_quoted"] and not quoted_penalty_applied:
                penalty -= 4.0
                reasons.append("quoted_lower_priority")
        if metadata["is_nominal"] and not (
            metadata["has_reporting_link"] or metadata["identity_has_name"]
        ):
            reasons.append("unresolved_nominal_description")
        excluded_reasons = {
            "outside_local_radius", "unlinked_future_mention",
            "inside_target_quote", "quoted_mention_excluded",
            "pronominal_mention_excluded", "unresolved_nominal_description",
        }
        included = not any(reason in excluded_reasons for reason in reasons)
    else:
        if not metadata.get("identity_is_established", False):
            reasons.append("identity_not_established")
        elif metadata.get("identity_is_narrator", False):
            reasons.append("narrator_identity_not_speaker_candidate")
        elif metadata.get("mention_index") != metadata.get("canonical_mention_index"):
            reasons.append("not_canonical_identity_anchor")
        else:
            if policy == "strict_exclusion":
                if metadata["is_quoted"]:
                    reasons.append("quoted_anchor_excluded")
                if metadata["is_pronominal"]:
                    reasons.append("pronominal_anchor_excluded")
            else:
                if metadata["is_pronominal"]:
                    penalty -= 3.0
                    reasons.append("pronominal_anchor_lower_priority")
                if metadata["is_quoted"]:
                    penalty -= 4.0
                    reasons.append("quoted_anchor_lower_priority")
            included = not any(
                reason in {"quoted_anchor_excluded", "pronominal_anchor_excluded"}
                for reason in reasons
            )
            if included:
                reasons.append("canonical_character_anchor")

    return {
        "included": included,
        "priority_penalty": float(penalty),
        "decision_reasons": reasons,
        "policy": policy,
        "tier": tier,
    }


def aggregate_mention_scores_by_identity(
    mention_scores: Mapping[int, float],
    registry: CharacterIdentityRegistry,
    penalties: Mapping[int, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate mention logits by identity using max, not mention-count sum."""
    penalties = penalties or {}
    grouped: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for raw_index, raw_score in mention_scores.items():
        mention_index = int(raw_index)
        identity = registry.identity_for_mention(mention_index)
        if identity is None:
            continue
        adjusted = float(raw_score) + float(penalties.get(mention_index, 0.0))
        grouped[identity.identity_id].append((adjusted, mention_index))

    result = {}
    for identity_id, values in grouped.items():
        score, winning_mention = max(values, key=lambda pair: (pair[0], -pair[1]))
        identity = registry.identities[identity_id]
        result[identity_id] = {
            "identity_id": identity_id,
            "identity_label": identity.label,
            "identity_is_anonymous": identity.label is None,
            "score": float(score),
            "winning_member_mention_index": int(winning_mention),
            "canonical_mention_index": identity.canonical_mention_index,
            "member_candidate_count": len(values),
        }
    return result


def _softmax_identity_scores(candidates: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Stable softmax over one score per character identity."""
    if not candidates:
        return []
    values = [(key, float(value["score"])) for key, value in candidates.items()]
    maximum = max(score for _key, score in values)
    weights = [(key, score, math.exp(max(-80.0, min(0.0, score - maximum))))
               for key, score in values]
    denominator = sum(weight for _key, _score, weight in weights) or 1.0
    rows = [
        {"identity_id": key, "score": score, "probability": weight / denominator}
        for key, score, weight in weights
    ]
    rows.sort(key=lambda row: (-row["probability"], row["identity_id"]))
    return rows


def run_character_identity_variant(
    entities: Sequence[Sequence[Any]],
    identity_assignments: Sequence[Any],
    tokens: Sequence[Any],
    quotes: Sequence[tuple[int, int]],
    score_audit: Sequence[Mapping[str, Any]],
    policy: str,
    tier: str,
    local_radius: int = 200,
    global_anchor_scores: Mapping[int, Mapping[int, Mapping[str, Mapping[str, Any]]]] | None = None,
    ranking_mode: str = "model",
    reporting_verbs: set[str] | None = None,
) -> dict[str, Any]:
    """Select one canonical mention per quote by scoring character identities.

    Tier A scores eligible local mentions. Tier A+B scores one canonical anchor
    for every established character identity using a cross-context quote/anchor
    pair from the same trained scorer. The speaker pointer returned is always
    the identity's canonical mention, regardless of where its vector was built.
    """
    if policy not in {"strict_exclusion", "downweighted"}:
        raise ValueError("policy must be strict_exclusion or downweighted")
    if tier not in {"A", "A+B"}:
        raise ValueError("tier must be A or A+B")
    if ranking_mode not in {"model", "dialogue_context"}:
        raise ValueError("ranking_mode must be model or dialogue_context")

    from .dialogue_context_ranking import (
        build_quote_position_index,
        candidate_dialogue_features,
    )
    quote_position_index = build_quote_position_index(quotes)

    registry = build_character_identity_registry(
        entities, identity_assignments, tokens, quotes
    )
    by_quote: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for record in score_audit:
        q_index = int(record["quote_index"])
        if 0 <= q_index < len(quotes):
            by_quote[q_index].append(record)

    predictions: list[int | None] = [None] * len(quotes)
    quote_audits: list[dict[str, Any]] = []
    candidate_audits: list[dict[str, Any]] = []

    for quote_index in range(len(quotes)):
        context_options: list[dict[str, Any]] = []
        for record in by_quote.get(quote_index, []):
            member_indices = record.get("candidate_entity_indices", [])
            logits = record.get("candidate_logits", [])
            feature_rows = record.get("candidate_features", [])
            if not (len(member_indices) == len(logits)):
                continue

            per_identity: dict[str, dict[str, Any]] = {}
            mention_decisions: list[dict[str, Any]] = []
            tier_b_identity_decisions: list[dict[str, Any]] = []
            reporting_identity_evidence: dict[str, list[dict[str, Any]]] = defaultdict(list)

            for local_i, (raw_index, raw_logit) in enumerate(zip(member_indices, logits)):
                if raw_index is None:
                    continue
                mention_index = int(raw_index)
                if mention_index < 0 or mention_index >= len(entities):
                    continue
                identity = registry.identity_for_mention(mention_index)
                if identity is None:
                    continue
                feature = (
                    feature_rows[local_i]
                    if local_i < len(feature_rows) else {}
                )
                metadata = candidate_metadata(
                    quote_index, mention_index, entities, tokens, quotes,
                    registry, local_radius=local_radius,
                    has_reporting_link=bool(
                        feature.get("has_local_reporting_relation", False)
                    ),
                )
                decision = candidate_policy_decision(metadata, policy, "A")
                mention_row = {
                    **metadata,
                    **decision,
                    "raw_model_logit": float(
                        record.get("model_candidate_logits", logits)[local_i]
                    ),
                    "ranked_logit": float(raw_logit),
                    "context_graph_index": int(record.get("context_graph_index", -1)),
                    "reporting_verb": feature.get("reporting_verb"),
                    "reporting_verb_index": feature.get("reporting_verb_index"),
                }
                mention_decisions.append(mention_row)
                if not decision["included"]:
                    continue
                if feature.get("has_local_reporting_relation"):
                    reporting_identity_evidence[identity.identity_id].append(mention_row)

                adjusted_score = float(raw_logit) + float(decision["priority_penalty"])
                current = per_identity.get(identity.identity_id)
                reporting_link = bool(feature.get("has_local_reporting_relation", False))
                if current is None:
                    per_identity[identity.identity_id] = {
                        "identity_id": identity.identity_id,
                        "identity_label": identity.label,
                        "identity_is_anonymous": identity.label is None,
                        "score": adjusted_score,
                        "raw_logit": float(raw_logit),
                        "priority_penalty": float(decision["priority_penalty"]),
                        "winning_member_mention_index": mention_index,
                        "canonical_mention_index": (
                            identity.canonical_mention_index
                            if identity.canonical_mention_index is not None
                            else mention_index
                        ),
                        "member_candidate_count": 1,
                        "has_reporting_link": reporting_link,
                        "decision_reasons": list(decision["decision_reasons"]),
                        "candidate_tier": tier,
                    }
                else:
                    member_count = int(current["member_candidate_count"]) + 1
                    has_reporting_link = bool(
                        current["has_reporting_link"] or reporting_link
                    )
                    if adjusted_score > current["score"]:
                        per_identity[identity.identity_id] = {
                            "identity_id": identity.identity_id,
                            "identity_label": identity.label,
                            "identity_is_anonymous": identity.label is None,
                            "score": adjusted_score,
                            "raw_logit": float(raw_logit),
                            "priority_penalty": float(decision["priority_penalty"]),
                            "winning_member_mention_index": mention_index,
                            "canonical_mention_index": (
                                identity.canonical_mention_index
                                if identity.canonical_mention_index is not None
                                else mention_index
                            ),
                            "member_candidate_count": member_count,
                            "has_reporting_link": has_reporting_link,
                            "decision_reasons": list(decision["decision_reasons"]),
                            "candidate_tier": tier,
                        }
                    else:
                        current["member_candidate_count"] = member_count
                        current["has_reporting_link"] = has_reporting_link

            unrepresented_global_identity_ids: list[str] = []
            if tier == "A+B":
                context_index = int(record.get("context_graph_index", -1))
                anchor_scores_for_context = (
                    global_anchor_scores.get(quote_index, {}).get(context_index, {})
                    if global_anchor_scores is not None else {}
                )

                for identity in registry.identities.values():
                    if identity.is_narrator:
                        tier_b_identity_decisions.append({
                            "identity_id": identity.identity_id,
                            "identity_label": identity.label,
                            "canonical_mention_index": identity.canonical_mention_index,
                            "eligible": False,
                            "decision_reasons": [
                                "narrator_identity_not_speaker_candidate"
                            ],
                        })
                        continue
                    anchor_index = identity.canonical_mention_index
                    if anchor_index is None:
                        tier_b_identity_decisions.append({
                            "identity_id": identity.identity_id,
                            "identity_label": identity.label,
                            "canonical_mention_index": None,
                            "eligible": False,
                            "decision_reasons": ["identity_has_no_canonical_anchor"],
                        })
                        continue

                    anchor_feature = candidate_dialogue_features(
                        quote_index,
                        anchor_index,
                        quotes,
                        entities,
                        tokens,
                        quote_position_index=quote_position_index,
                        speech_verbs=reporting_verbs,
                    )
                    anchor_meta = candidate_metadata(
                        quote_index, anchor_index, entities, tokens, quotes,
                        registry, local_radius=local_radius,
                        has_reporting_link=bool(
                            anchor_feature.get("has_local_reporting_relation", False)
                        ),
                    )
                    anchor_decision = candidate_policy_decision(
                        anchor_meta, policy, "A+B"
                    )
                    score_row = anchor_scores_for_context.get(identity.identity_id)
                    if score_row is None and anchor_decision["included"]:
                        unrepresented_global_identity_ids.append(identity.identity_id)
                        decision_reasons = list(anchor_decision["decision_reasons"])
                        decision_reasons.append("canonical_anchor_embedding_unavailable")
                        anchor_decision = {
                            **anchor_decision,
                            "included": False,
                            "decision_reasons": decision_reasons,
                        }

                    dialogue_context_bias = (
                        float(anchor_feature.get("logit_bias", 0.0))
                        if ranking_mode == "dialogue_context" else 0.0
                    )
                    raw_anchor_score = (
                        float(score_row["raw_score"]) if score_row else None
                    )
                    ranked_anchor_score = (
                        raw_anchor_score + dialogue_context_bias
                        if raw_anchor_score is not None else None
                    )
                    identity_audit_row = {
                        "identity_id": identity.identity_id,
                        "identity_label": identity.label,
                        "identity_is_anonymous": identity.label is None,
                        "canonical_mention_index": anchor_index,
                        "canonical_mention_text": str(entities[anchor_index][3]),
                        "canonical_category": str(entities[anchor_index][2]),
                        "eligible": bool(anchor_decision["included"]),
                        "priority_penalty": anchor_decision["priority_penalty"],
                        "decision_reasons": list(anchor_decision["decision_reasons"]),
                        "raw_model_logit": raw_anchor_score,
                        "dialogue_context_bias": dialogue_context_bias,
                        "ranked_model_logit": ranked_anchor_score,
                        "adjusted_identity_score": (
                            ranked_anchor_score
                            + float(anchor_decision["priority_penalty"])
                            if ranked_anchor_score is not None else None
                        ),
                        "reporting_verb": anchor_feature.get("reporting_verb"),
                        "reporting_verb_index": anchor_feature.get("reporting_verb_index"),
                        "has_local_reporting_relation": bool(
                            anchor_feature.get("has_local_reporting_relation", False)
                        ),
                        "anchor_embedding_context_index": (
                            score_row.get("anchor_embedding_context_index")
                            if score_row else None
                        ),
                        "anchor_embedding_representations_considered": (
                            score_row.get("anchor_embedding_representations_considered")
                            if score_row else 0
                        ),
                        "score_source": (
                            score_row.get("score_source") if score_row else None
                        ),
                    }
                    tier_b_identity_decisions.append(identity_audit_row)
                    if not anchor_decision["included"] or score_row is None:
                        continue

                    adjusted_score = (
                        float(ranked_anchor_score)
                        + float(anchor_decision["priority_penalty"])
                    )
                    if anchor_feature.get("has_local_reporting_relation"):
                        reporting_identity_evidence[identity.identity_id].append({
                            **anchor_meta,
                            **anchor_decision,
                            "reporting_verb": anchor_feature.get("reporting_verb"),
                            "reporting_verb_index": anchor_feature.get("reporting_verb_index"),
                            "raw_model_logit": raw_anchor_score,
                            "ranked_logit": ranked_anchor_score,
                            "candidate_tier": "B",
                        })
                    existing = per_identity.get(identity.identity_id)
                    if existing is None or adjusted_score > existing["score"]:
                        per_identity[identity.identity_id] = {
                            "identity_id": identity.identity_id,
                            "identity_label": identity.label,
                            "identity_is_anonymous": identity.label is None,
                            "score": adjusted_score,
                            "raw_logit": float(ranked_anchor_score),
                            "model_logit": raw_anchor_score,
                            "dialogue_context_bias": dialogue_context_bias,
                            "priority_penalty": float(anchor_decision["priority_penalty"]),
                            "winning_member_mention_index": int(anchor_index),
                            "canonical_mention_index": int(anchor_index),
                            "member_candidate_count": 1,
                            "has_reporting_link": bool(
                                existing and existing.get("has_reporting_link")
                            ),
                            "decision_reasons": list(anchor_decision["decision_reasons"]),
                            "candidate_tier": "B",
                            "score_source": "cross_context_canonical_anchor",
                            "reporting_verb": anchor_feature.get("reporting_verb"),
                            "reporting_verb_index": anchor_feature.get("reporting_verb_index"),
                            "anchor_embedding_context_index": score_row.get(
                                "anchor_embedding_context_index"
                            ),
                            "anchor_embedding_representations_considered": score_row.get(
                                "anchor_embedding_representations_considered", 0
                            ),
                        }
                    elif existing is not None:
                        existing["candidate_tier"] = "A+B"
                        existing["canonical_mention_index"] = int(anchor_index)
                        existing["score_source"] = "max_of_local_and_global_anchor"

            probability_rows = _softmax_identity_scores(per_identity)
            if not probability_rows:
                context_options.append({
                    "context_graph_index": int(record.get("context_graph_index", -1)),
                    "candidate_count": 0,
                    "candidate_rows": [],
                    "mention_decisions": mention_decisions,
                    "top_probability": 0.0,
                    "selected_probability": 0.0,
                    "selected_identity_id": None,
                    "selected_entity_index": None,
                    "selection_reason": "no_eligible_identity_candidates",
                    "reporting_override": False,
                    "tier_b_identity_decisions": tier_b_identity_decisions,
                    "unrepresented_global_identity_count": len(
                        unrepresented_global_identity_ids
                    ),
                    "unrepresented_global_identity_ids": sorted(
                        unrepresented_global_identity_ids
                    ),
                })
                continue

            reporter_ids = sorted({
                identity_id for identity_id, rows in reporting_identity_evidence.items()
                if rows and identity_id in per_identity
            })
            reporting_override = len(reporter_ids) == 1
            if reporting_override:
                selected_identity_id = reporter_ids[0]
                selection_reason = "unique_syntactic_reporting_subject"
            else:
                selected_identity_id = probability_rows[0]["identity_id"]
                selection_reason = "highest_identity_softmax"
            selected_row = per_identity[selected_identity_id]
            selected_probability = next(
                row["probability"] for row in probability_rows
                if row["identity_id"] == selected_identity_id
            )
            selected_entity_index = selected_row["canonical_mention_index"]
            if selected_entity_index is None:
                selected_entity_index = selected_row["winning_member_mention_index"]

            top_probability = probability_rows[0]["probability"]
            probability_margin = (
                probability_rows[0]["probability"] - probability_rows[1]["probability"]
                if len(probability_rows) > 1 else 0.0
            )
            context_options.append({
                "context_graph_index": int(record.get("context_graph_index", -1)),
                "candidate_count": len(per_identity),
                "candidate_rows": [
                    {
                        **per_identity[row["identity_id"]],
                        "probability": row["probability"],
                    }
                    for row in probability_rows
                ],
                "mention_decisions": mention_decisions,
                "top_probability": float(top_probability),
                "selected_probability": float(selected_probability),
                "probability_margin": float(probability_margin),
                "selected_identity_id": selected_identity_id,
                "selected_entity_index": int(selected_entity_index),
                "selection_reason": selection_reason,
                "reporting_override": reporting_override,
                "reporting_identity_evidence": [
                    row for identity_id in reporter_ids
                    for row in reporting_identity_evidence[identity_id]
                ],
                "tier_b_identity_decisions": tier_b_identity_decisions,
                "unrepresented_global_identity_count": len(
                    unrepresented_global_identity_ids
                ),
                "unrepresented_global_identity_ids": sorted(
                    unrepresented_global_identity_ids
                ),
            })

        if context_options:
            chosen = max(
                context_options,
                key=lambda item: (
                    item["reporting_override"],
                    item["selected_probability"],
                    item["top_probability"],
                ),
            )
        else:
            chosen = {
                "context_graph_index": None,
                "candidate_count": 0,
                "candidate_rows": [],
                "mention_decisions": [],
                "tier_b_identity_decisions": [],
                "selected_probability": 0.0,
                "top_probability": 0.0,
                "probability_margin": 0.0,
                "selected_identity_id": None,
                "selected_entity_index": None,
                "selection_reason": "no_scored_context",
                "reporting_override": False,
                "unrepresented_global_identity_count": 0,
                "unrepresented_global_identity_ids": [],
            }

        predictions[quote_index] = chosen["selected_entity_index"]
        quote_row = {
            "quote_index": quote_index,
            "policy": policy,
            "tier": tier,
            "selected_identity_id": chosen["selected_identity_id"],
            "selected_entity_index": chosen["selected_entity_index"],
            "selected_identity_label": (
                registry.identities[chosen["selected_identity_id"]].label
                if chosen["selected_identity_id"] in registry.identities else None
            ),
            "candidate_count": chosen["candidate_count"],
            "top_probability": chosen["top_probability"],
            "selected_probability": chosen["selected_probability"],
            "probability_margin": chosen.get("probability_margin", 0.0),
            "context_graph_index": chosen["context_graph_index"],
            "selection_reason": chosen["selection_reason"],
            "reporting_override": chosen["reporting_override"],
            "unrepresented_global_identity_count": chosen[
                "unrepresented_global_identity_count"
            ],
            "abstained": chosen["selected_entity_index"] is None,
        }
        quote_audits.append(quote_row)
        candidate_audits.append({
            "quote_index": quote_index,
            "policy": policy,
            "tier": tier,
            "contexts": context_options,
        })

    return {
        "policy": policy,
        "tier": tier,
        "predictions": predictions,
        "registry": registry,
        "quote_audits": quote_audits,
        "candidate_audits": candidate_audits,
    }


def apply_conservative_vocative_turn_state(
    predictions: Sequence[int | None],
    entities: Sequence[Sequence[Any]],
    tokens: Sequence[Any],
    quotes: Sequence[tuple[int, int]],
    registry: CharacterIdentityRegistry,
    quote_audits: Sequence[Mapping[str, Any]] | None = None,
    max_gap_tokens: int = 40,
) -> tuple[list[int | None], list[dict[str, Any]]]:
    """Fill unresolved replies only when an explicit vocative identifies them.

    Conditions are deliberately strict: the previous quote must be attributed,
    end in a question mark, contain exactly one linked PERSON vocative naming a
    different established identity, and the current quote must immediately
    follow within a short token gap. Existing speaker predictions are never
    replaced. Every unresolved quote considered is logged, including reasons
    for abstaining. A vocative is an addressee, not the speaker of its own quote.
    """
    result = list(predictions)
    audit: list[dict[str, Any]] = []
    for quote_index in range(1, min(len(result), len(quotes))):
        if result[quote_index] is not None:
            continue

        event: dict[str, Any] = {
            "quote_index": quote_index,
            "previous_quote_index": quote_index - 1,
            "applied": False,
        }

        previous_mention = result[quote_index - 1]
        previous_speaker = (
            registry.identity_for_mention(previous_mention)
            if previous_mention is not None else None
        )
        if previous_speaker is None:
            event["reason"] = "previous_quote_speaker_unresolved"
            audit.append(event)
            continue
        if previous_speaker.is_narrator:
            event["previous_speaker_identity_id"] = previous_speaker.identity_id
            event["reason"] = "previous_quote_speaker_is_narrator"
            audit.append(event)
            continue

        prev_start, prev_end = map(int, quotes[quote_index - 1])
        cur_start, _cur_end = map(int, quotes[quote_index])
        gap = cur_start - prev_end - 1
        event.update({
            "previous_speaker_identity_id": previous_speaker.identity_id,
            "inter_quote_gap_tokens": gap,
        })
        if gap < 0 or gap > max_gap_tokens:
            event["reason"] = "inter_quote_gap_outside_limit"
            audit.append(event)
            continue

        previous_text = " ".join(
            str(_token_attr(tokens[index], "text", default=""))
            for index in range(prev_start, prev_end + 1)
        ).rstrip().rstrip('"”’')
        if not previous_text.endswith("?"):
            event["reason"] = "previous_quote_not_a_question"
            audit.append(event)
            continue

        vocative_ids: dict[str, dict[str, Any]] = {}
        for mention_index, (start, end, category, text) in enumerate(entities):
            start, end = int(start), int(end)
            prop, ner_type = _parts(category)
            if ner_type != "PER" or prop == "PRON":
                continue
            if (
                start < prev_start or end > prev_end
                or start < 0 or end >= len(tokens)
            ):
                continue
            vocative_tokens = []
            for token_index in range(start, end + 1):
                dependency = str(_token_attr(
                    tokens[token_index], "deprel", "dependency_relation", default=""
                )).casefold()
                if dependency == "vocative":
                    vocative_tokens.append(token_index)
            if not vocative_tokens:
                continue
            identity = registry.identity_for_mention(mention_index)
            if identity is None or identity.is_narrator or not identity.is_established:
                continue
            if identity.identity_id == previous_speaker.identity_id:
                continue
            vocative_ids[identity.identity_id] = {
                "identity_id": identity.identity_id,
                "identity_label": identity.label,
                "mention_index": mention_index,
                "mention_text": str(text),
                "vocative_token_indices": vocative_tokens,
            }

        if not vocative_ids:
            event["reason"] = "no_distinct_established_vocative_addressee"
            audit.append(event)
            continue
        if len(vocative_ids) != 1:
            event["reason"] = "multiple_possible_vocative_addressees"
            event["possible_addressee_identity_ids"] = sorted(vocative_ids)
            audit.append(event)
            continue

        addressee = next(iter(vocative_ids.values()))
        identity = registry.identities[addressee["identity_id"]]
        anchor = identity.canonical_mention_index
        if (
            anchor is None
            or identity.canonical_is_quoted
            or identity.canonical_is_pronominal
        ):
            event["reason"] = "addressee_has_no_clean_canonical_anchor"
            event["inferred_addressee_identity_id"] = identity.identity_id
            event["inferred_addressee_label"] = identity.label
            event["vocative_mention_index"] = addressee["mention_index"]
            event["vocative_mention_text"] = addressee["mention_text"]
            audit.append(event)
            continue

        result[quote_index] = anchor
        event.update({
            "applied": True,
            "inferred_addressee_identity_id": identity.identity_id,
            "inferred_addressee_label": identity.label,
            "vocative_mention_index": addressee["mention_index"],
            "vocative_mention_text": addressee["mention_text"],
            "vocative_token_indices": addressee["vocative_token_indices"],
            "previous_quote_ended_with_question_mark": True,
            "selected_canonical_mention_index": anchor,
            "reason": "unresolved_immediate_response_to_unique_vocative",
        })
        audit.append(event)

    return result, audit
