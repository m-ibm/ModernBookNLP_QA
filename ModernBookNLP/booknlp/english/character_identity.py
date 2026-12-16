"""Book-level character identities for quote-speaker experiments.

This module deliberately separates mention detection, identity resolution,
speaker eligibility, and quote-level scoring.  It does not invent aliases:
mentions share an identity only when the caller supplies a non-null coreference
assignment.  Unassigned mentions remain separate anonymous identities.
"""
from __future__ import annotations

from collections import Counter, defaultdict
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
    if bool(_token_attr(tokens[start], "inQuote", "in_quote", default=False)):
        return True
    if bool(_token_attr(tokens[end], "inQuote", "in_quote", default=False)):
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
    for index in range(int(start), int(end) + 1):
        token = tokens[index]
        head = int(_token_attr(token, "dephead", "syntactic_head_ID",
                               default=index))
        if head < int(start) or head > int(end):
            pos = str(_token_attr(token, "pos", "POS_tag", default="")).upper()
            if pos == "PRON":
                return True
    return False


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
            if not quoted and not pronominal and prop in {"PROP", "NOM"}:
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
        elif noms and len(members) >= 2:
            # A description can name a character when it belongs to an
            # independently established multi-mention identity. A lone
            # generic mention ("the woman") remains anonymous.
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
            is_established=(len(members) > 1 or bool(label)),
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
        "is_local": bool(distance <= local_radius and position != "overlap"),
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
        if metadata["position"] == "overlap":
            reasons.append("inside_target_quote")
        if policy == "strict_exclusion":
            if metadata["is_quoted"]:
                reasons.append("quoted_mention_excluded")
            if metadata["is_pronominal"]:
                reasons.append("pronominal_mention_excluded")
        else:
            if metadata["is_pronominal"]:
                penalty -= 3.0
                reasons.append("pronominal_lower_priority")
            if metadata["is_quoted"]:
                penalty -= 4.0
                reasons.append("quoted_lower_priority")
        if metadata["is_nominal"] and not (
            metadata["has_reporting_link"] or metadata["identity_has_name"]
        ):
            reasons.append("unresolved_nominal_description")
        excluded_reasons = {
            "outside_local_radius", "inside_target_quote",
            "quoted_mention_excluded", "pronominal_mention_excluded",
            "unresolved_nominal_description",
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
