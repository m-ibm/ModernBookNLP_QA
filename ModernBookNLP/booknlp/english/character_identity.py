"""Book-level character identities for quote-speaker experiments.

Initial proper-name clusters seed character identities. Neural coreference
attaches pronouns and descriptions only when a cluster resolves unambiguously
to one named seed. Conflicts are kept explicit; speaker eligibility and
quote-level scoring remain separate from identity reconciliation.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
import unicodedata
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
    has_clean_named_anchor: bool = False
    identity_conflict: bool = False
    source_coref_conflict: bool = False
    conflict_reasons: list[str] = field(default_factory=list)
    coref_ids: list[str] = field(default_factory=list)


@dataclass
class CharacterIdentityRegistry:
    identities: dict[str, CharacterIdentity]
    identity_by_mention: dict[int, str]
    ignored_non_person_mention_count: int = 0
    conflicted_coref_cluster_count: int = 0
    narrator_resolution: dict[str, Any] = field(default_factory=dict)

    def identity_for_mention(self, mention_index: int) -> CharacterIdentity | None:
        identity_id = self.identity_by_mention.get(int(mention_index))
        return self.identities.get(identity_id) if identity_id is not None else None

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "identity_count": len(self.identities),
            "ignored_non_person_mention_count": self.ignored_non_person_mention_count,
            "conflicted_coref_cluster_count": self.conflicted_coref_cluster_count,
            "narrator_resolution": dict(self.narrator_resolution),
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
                    "has_clean_named_anchor": item.has_clean_named_anchor,
                    "identity_conflict": item.identity_conflict,
                    "source_coref_conflict": item.source_coref_conflict,
                    "conflict_reasons": list(item.conflict_reasons),
                    "coref_ids": list(item.coref_ids),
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


_NAME_TITLE_WORDS = {
    "mr", "mrs", "ms", "miss", "mister", "mistah", "mastah", "master",
    "dr", "doctor", "professor", "prof", "inspector", "detective",
    "sergeant", "serjeant", "officer", "chief", "commissar", "captain",
    "lieutenant", "major", "colonel", "constable", "marshal", "minister",
    "president", "judge", "sir", "dame", "lord", "lady", "father",
    "mother", "uncle", "aunt",
}
_GENERIC_ROLE_WORDS = _NAME_TITLE_WORDS | {
    "boss", "guard", "agent", "policeman", "policewoman", "soldier",
    "driver", "person", "man", "woman", "boy", "girl", "writer",
    "writers", "suspect", "stranger", "caller", "speaker", "narrator",
    "servant", "worker", "official", "detective", "cop", "doctor",
}
_ARTICLES_AND_FILLERS = {"a", "an", "the", "one", "of", "in", "at", "to"}


def _surface_word_tokens(value: Any) -> tuple[str, ...]:
    normalized = unicodedata.normalize("NFKD", str(value or "")).casefold()
    normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return tuple(re.findall(r"[^\W_]+", normalized, flags=re.UNICODE))


def _normalized_name_tokens(value: Any) -> tuple[str, ...]:
    tokens = list(_surface_word_tokens(value))
    while tokens and tokens[0] in _NAME_TITLE_WORDS:
        tokens.pop(0)
    return tuple(
        token for token in tokens if token not in _ARTICLES_AND_FILLERS
    )


def _is_generic_role_surface(value: Any) -> bool:
    words = _surface_word_tokens(value)
    if not words:
        return True
    meaningful = [
        token for token in words if token not in _ARTICLES_AND_FILLERS
    ]
    return not meaningful or all(
        token in _GENERIC_ROLE_WORDS for token in meaningful
    )


def _clean_name_display(value: Any) -> str:
    words = re.findall(r"[^\W_]+", str(value or ""), flags=re.UNICODE)
    while words and _surface_word_tokens(words[0])[0] in _NAME_TITLE_WORDS:
        words.pop(0)
    return " ".join(words).strip() or str(value or "").strip()


def _is_properish_nominal(entity: Sequence[Any], tokens: Sequence[Any]) -> bool:
    start, end, _category, text = entity
    if _is_generic_role_surface(text):
        return False
    if int(start) < 0 or int(end) >= len(tokens) or int(end) < int(start):
        return False
    return any(
        str(_token_attr(tokens[index], "pos", "POS_tag", default="")).upper()
        == "PROPN"
        for index in range(int(start), int(end) + 1)
    )


def _build_name_seed_groups(
    entities: Sequence[Sequence[Any]],
    coref_assignments: Sequence[Any],
    name_assignments: Sequence[Any] | None,
    tokens: Sequence[Any],
    quotes: Sequence[tuple[int, int]],
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """Create conservative named-identity seeds before attaching coreference.

    NameCoref assignments are used as an independent seed signal. A seed group
    containing incompatible full names is split. Individual name components
    are attached to a longer name only when that longer identity is unique.
    """
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for mention_index, entity in enumerate(entities):
        start, end, category, text = entity
        prop, ner_type = _parts(category)
        if prop != "PROP" or ner_type != "PER":
            continue
        if _is_quoted(int(start), int(end), tokens, quotes):
            continue
        if _is_pronominal_mention(entity, tokens):
            continue
        name_tokens = _normalized_name_tokens(text)
        if not name_tokens or _is_generic_role_surface(text):
            continue

        coref_value = coref_assignments[mention_index]
        if (
            name_assignments is not None
            and name_assignments[mention_index] is not None
            and name_assignments[mention_index] != -1
        ):
            key = ("name_ref", str(name_assignments[mention_index]))
        elif coref_value is not None and coref_value != -1:
            key = ("coref_name", str(coref_value), name_tokens)
        else:
            key = ("unassigned_name", mention_index)

        grouped[key].append({
            "mention_index": mention_index,
            "tokens": tuple(name_tokens),
            "surface": str(text),
        })

    seed_groups: list[dict[str, Any]] = []
    for key, records in grouped.items():
        forms = {record["tokens"] for record in records}
        all_tokens = set().union(*(set(form) for form in forms))
        compatible = (
            len(forms) <= 1
            or any(
                len(form) > 1
                and set(form).issuperset(all_tokens)
                and all(
                    len(other_form) == 1
                    for other_form in forms
                    if other_form != form
                )
                for form in forms
            )
        )
        if compatible:
            seed_groups.append({
                "source_key": key,
                "records": records,
                "tokens": all_tokens,
            })
            continue

        # A NameCoref group may itself have over-merged unrelated names.
        # Keep each incompatible normalized form as a separate seed.
        by_form: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            by_form[record["tokens"]].append(record)
        for form, form_records in by_form.items():
            seed_groups.append({
                "source_key": (*key, "split", form),
                "records": form_records,
                "tokens": set(form),
            })

    if not seed_groups:
        return [], {}

    parents = list(range(len(seed_groups)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    seed_for_mention: dict[int, int] = {}
    for seed_index, group in enumerate(seed_groups):
        for record in group["records"]:
            seed_for_mention[int(record["mention_index"])] = seed_index

    # If a neural coreference cluster contains several separate name seeds,
    # merge only when one full-name seed covers otherwise single-token
    # components. Distinct multi-token name forms remain separate.
    coref_seed_groups: dict[str, set[int]] = defaultdict(set)
    for mention_index, seed_index in seed_for_mention.items():
        assignment = coref_assignments[mention_index]
        if assignment is not None and assignment != -1:
            coref_seed_groups[str(assignment)].add(seed_index)

    for seed_indices in coref_seed_groups.values():
        roots = {find(index) for index in seed_indices}
        if len(roots) <= 1:
            continue
        union_tokens = set().union(
            *(seed_groups[index]["tokens"] for index in roots)
        )
        spanning = [
            index for index in roots
            if (
                len(seed_groups[index]["tokens"]) > 1
                and seed_groups[index]["tokens"].issuperset(union_tokens)
                and all(
                    len(seed_groups[other]["tokens"]) == 1
                    for other in roots if other != index
                )
            )
        ]
        if len(spanning) == 1:
            for index in roots:
                union(spanning[0], index)

    # Resolve a one-token name component only when there is one longer
    # identity containing it. Multi-token overlaps and namesakes remain split.
    root_items = {}
    for seed_index, group in enumerate(seed_groups):
        root = find(seed_index)
        current = root_items.setdefault(root, {"tokens": set(), "mentions": []})
        current["tokens"].update(group["tokens"])
        current["mentions"].extend(
            int(record["mention_index"]) for record in group["records"]
        )

    alias_merges: list[tuple[int, int]] = []
    roots = list(root_items)
    for alias_root in roots:
        alias_tokens = root_items[alias_root]["tokens"]
        candidates = [
            target_root for target_root in roots
            if target_root != alias_root
            and len(alias_tokens) == 1
            and alias_tokens < root_items[target_root]["tokens"]
        ]
        if len(candidates) == 1:
            alias_merges.append((alias_root, candidates[0]))
    for alias_root, target_root in alias_merges:
        union(alias_root, target_root)

    final_groups: dict[int, dict[str, Any]] = {}
    for seed_index, group in enumerate(seed_groups):
        root = find(seed_index)
        current = final_groups.setdefault(root, {
            "tokens": set(),
            "mentions": [],
            "source_keys": [],
        })
        current["tokens"].update(group["tokens"])
        current["mentions"].extend(
            int(record["mention_index"]) for record in group["records"]
        )
        current["source_keys"].append(str(group["source_key"]))

    ordered_roots = sorted(
        final_groups,
        key=lambda root: min(final_groups[root]["mentions"]),
    )
    remap = {root: new_index for new_index, root in enumerate(ordered_roots)}
    mention_to_seed = {
        mention_index: remap[find(seed_index)]
        for mention_index, seed_index in seed_for_mention.items()
    }
    seeds = []
    for root in ordered_roots:
        item = final_groups[root]
        seeds.append({
            "mentions": sorted(set(item["mentions"])),
            "tokens": set(item["tokens"]),
            "source_keys": sorted(set(item["source_keys"])),
        })
    return seeds, mention_to_seed


def build_character_identity_registry(
    entities: Sequence[Sequence[Any]],
    coref_assignments: Sequence[Any],
    tokens: Sequence[Any],
    quotes: Sequence[tuple[int, int]],
    name_assignments: Sequence[Any] | None = None,
    narrator_name: str | None = None,
) -> CharacterIdentityRegistry:
    """Build conflict-checked character identities from names plus coreference.

    Clean unquoted proper-name mentions seed identities. NameCoref assignments
    and normalized name components can reconcile aliases, but a component is
    merged into a longer name only when that target is unique. Neural coreference
    attaches pronouns and nominal mentions only when the cluster resolves to one
    named identity. Clusters containing multiple incompatible named identities
    are split; their unanchored mentions stay in a separate conflicted identity.

    Non-PER mentions never share a character identity with PER mentions.
    COREF 0 remains explicitly marked as narrator, but is eligible as a
    character speaker when it resolves to a clean named anchor (e.g. Borlú).
    """
    if len(entities) != len(coref_assignments):
        raise ValueError(
            "entities and coref_assignments must have the same length "
            f"({len(entities)} != {len(coref_assignments)})"
        )
    if name_assignments is not None and len(entities) != len(name_assignments):
        raise ValueError(
            "entities and name_assignments must have the same length "
            f"({len(entities)} != {len(name_assignments)})"
        )

    person_by_coref: dict[str, list[int]] = defaultdict(list)
    unassigned_persons: list[int] = []
    ignored_non_person = 0
    for mention_index, entity in enumerate(entities):
        _prop, ner_type = _parts(entity[2])
        if ner_type != "PER":
            ignored_non_person += 1
            continue
        assignment = coref_assignments[mention_index]
        if assignment is None or assignment == -1:
            unassigned_persons.append(mention_index)
        else:
            person_by_coref[str(assignment)].append(mention_index)

    seeds, seed_by_mention = _build_name_seed_groups(
        entities, coref_assignments, name_assignments, tokens, quotes
    )

    identity_members: dict[str, set[int]] = defaultdict(set)
    for seed_index, seed in enumerate(seeds):
        identity_members[f"seed:{seed_index}"].update(seed["mentions"])

    roots_per_coref: dict[str, set[int]] = defaultdict(set)
    for coref_id, members in person_by_coref.items():
        roots = {
            seed_by_mention[index]
            for index in members if index in seed_by_mention
        }
        roots_per_coref[coref_id].update(roots)
        if len(roots) == 1:
            seed_index = next(iter(roots))
            identity_members[f"seed:{seed_index}"].update(members)
        elif len(roots) > 1:
            # Do not let a contaminated cluster's pronouns/noun descriptions
            # attach arbitrarily to one of its named characters.
            unseeded = [
                index for index in members if index not in seed_by_mention
            ]
            if unseeded:
                identity_members[f"conflicted:{coref_id}"].update(unseeded)
        else:
            identity_members[f"coref:{coref_id}"].update(members)

    for mention_index in unassigned_persons:
        if mention_index not in seed_by_mention:
            identity_members[f"anonymous:{mention_index}"].add(mention_index)

    narrator_resolution: dict[str, Any] = {
        "name_hint": narrator_name,
        "status": "not_requested" if narrator_name is None else "not_resolved",
        "matched_seed_count": 0,
        "matched_identity_id": None,
        "reason": "no_narrator_name_hint" if narrator_name is None else None,
    }
    explicit_narrator_target_key: str | None = None
    explicit_narrator_conflict = False
    if narrator_name is not None:
        narrator_tokens = set(_normalized_name_tokens(narrator_name))
        if not narrator_tokens:
            raise ValueError(
                "narrator_name must contain at least one non-generic name token"
            )
        matching_seed_indices = [
            seed_index for seed_index, seed in enumerate(seeds)
            if narrator_tokens.issubset(set(seed["tokens"]))
        ]
        narrator_resolution["matched_seed_count"] = len(matching_seed_indices)
        narrator_members = person_by_coref.get("0", [])
        if not matching_seed_indices:
            narrator_resolution.update({
                "status": "name_not_found",
                "reason": "no_named_seed_matches_the_supplied_narrator_name",
            })
        elif len(matching_seed_indices) > 1:
            narrator_resolution.update({
                "status": "ambiguous_name",
                "reason": "narrator_name_matches_multiple_named_identities",
            })
        elif not narrator_members:
            narrator_resolution.update({
                "status": "no_narrator_coreference_mentions",
                "reason": "coref_zero_has_no_person_mentions_to_attach",
            })
        else:
            target_seed = matching_seed_indices[0]
            target_key = f"seed:{target_seed}"
            narrator_roots = {
                seed_by_mention[index]
                for index in narrator_members
                if index in seed_by_mention
            }
            if not narrator_roots:
                unseeded_narrator_members = identity_members.pop(
                    "coref:0", set()
                )
                identity_members.setdefault(target_key, set()).update(
                    unseeded_narrator_members
                )
                explicit_narrator_target_key = target_key
                narrator_resolution.update({
                    "status": "resolved",
                    "reason": "explicit_name_hint_linked_unseeded_narrator_cluster",
                })
            elif narrator_roots == {target_seed}:
                explicit_narrator_target_key = target_key
                narrator_resolution.update({
                    "status": "resolved",
                    "reason": "narrator_cluster_already_resolves_to_named_identity",
                })
            elif target_seed in narrator_roots:
                unseeded_narrator_members = identity_members.pop(
                    "conflicted:0", set()
                )
                identity_members.setdefault(target_key, set()).update(
                    unseeded_narrator_members
                )
                explicit_narrator_target_key = target_key
                narrator_resolution.update({
                    "status": "resolved_with_conflict_override",
                    "reason": (
                        "explicit_name_hint_selected_narrator_identity_from_a_"
                        "coreference_cluster_with_multiple_named_seeds"
                    ),
                })
            else:
                explicit_narrator_conflict = True
                if len(narrator_roots) == 1:
                    conflicting_seed = next(iter(narrator_roots))
                    unseeded_narrator_members = {
                        index for index in narrator_members
                        if index not in seed_by_mention
                    }
                    identity_members.setdefault(
                        f"seed:{conflicting_seed}", set()
                    ).difference_update(unseeded_narrator_members)
                    identity_members.setdefault("conflicted:0", set()).update(
                        unseeded_narrator_members
                    )
                narrator_resolution.update({
                    "status": "coreference_conflict",
                    "reason": (
                        "coref_zero_resolves_to_a_different_named_identity; "
                        "unseeded narrator mentions were detached from that "
                        "identity and kept conflicted"
                    ),
                })

    identities: dict[str, CharacterIdentity] = {}
    identity_by_mention: dict[int, str] = {}

    for internal_key, member_set in identity_members.items():
        members = sorted(member_set)
        if not members:
            continue
        coref_ids = sorted({
            str(coref_assignments[index])
            for index in members
            if coref_assignments[index] is not None
            and coref_assignments[index] != -1
        })
        if internal_key.startswith("seed:"):
            seed_index = int(internal_key.split(":", 1)[1])
            if (
                len(coref_ids) == 1
                and len(roots_per_coref[coref_ids[0]]) == 1
                and not (
                    explicit_narrator_conflict and "0" in coref_ids
                )
            ):
                identity_id = f"coref:{coref_ids[0]}"
            else:
                identity_id = f"name:{seed_index}"
        elif internal_key.startswith("conflicted:"):
            identity_id = f"conflicted:coref:{internal_key.split(':', 1)[1]}"
        else:
            identity_id = internal_key

        prop_names: Counter[str] = Counter()
        nominal_names: Counter[str] = Counter()
        properish_nominals: Counter[str] = Counter()
        aliases: Counter[str] = Counter()
        canonical_candidates: list[tuple[int, int, int]] = []
        clean_prop_indices: set[int] = set()
        clean_properish_nominal_indices: set[int] = set()

        for mention_index in members:
            start, end, category, text = entities[mention_index]
            prop, ner_type = _parts(category)
            if ner_type != "PER":
                continue
            surface = str(text).strip()
            if surface:
                aliases[surface] += 1

            quoted = _is_quoted(int(start), int(end), tokens, quotes)
            pronominal = _is_pronominal_mention(
                entities[mention_index], tokens
            )
            if quoted or pronominal:
                continue

            if prop == "PROP":
                name_tokens = _normalized_name_tokens(surface)
                if name_tokens and not _is_generic_role_surface(surface):
                    display_name = _clean_name_display(surface)
                    prop_names[display_name] += 1
                    clean_prop_indices.add(mention_index)
                    canonical_candidates.append((
                        0, -(int(end) - int(start) + 1), mention_index
                    ))
            elif prop == "NOM" and not _is_generic_role_surface(surface):
                nominal_names[surface] += 1
                if _is_properish_nominal(entities[mention_index], tokens):
                    properish_nominals[surface] += 1
                    clean_properish_nominal_indices.add(mention_index)

        repeated_nominal_labels = {
            surface for surface, count in nominal_names.items() if count >= 2
        }
        for surface in properish_nominals:
            for mention_index in members:
                start, end, category, text = entities[mention_index]
                if (
                    _parts(category)[0] == "NOM"
                    and str(text).strip() == surface
                    and not _is_quoted(int(start), int(end), tokens, quotes)
                    and not _is_pronominal_mention(entities[mention_index], tokens)
                ):
                    canonical_candidates.append((
                        1, -(int(end) - int(start) + 1), mention_index
                    ))
        for surface in repeated_nominal_labels:
            for mention_index in members:
                start, end, category, text = entities[mention_index]
                if (
                    _parts(category)[0] == "NOM"
                    and str(text).strip() == surface
                    and not _is_quoted(int(start), int(end), tokens, quotes)
                    and not _is_pronominal_mention(entities[mention_index], tokens)
                ):
                    canonical_candidates.append((
                        2, -(int(end) - int(start) + 1), mention_index
                    ))

        label = None
        label_kind = None
        label_evidence_count = 0
        if prop_names:
            label, label_evidence_count = max(
                prop_names.items(),
                key=lambda item: (
                    item[1],
                    len(_normalized_name_tokens(item[0])),
                    len(item[0]),
                    item[0].casefold(),
                ),
            )
            label_kind = "proper"
        elif properish_nominals:
            label, label_evidence_count = properish_nominals.most_common(1)[0]
            label_kind = "descriptive"
        elif repeated_nominal_labels:
            repeated_counts = Counter({
                surface: nominal_names[surface]
                for surface in repeated_nominal_labels
            })
            label, label_evidence_count = repeated_counts.most_common(1)[0]
            label_kind = "descriptive"

        canonical = None
        if canonical_candidates:
            canonical_candidates.sort(
                key=lambda row: (row[0], row[1], row[2])
            )
            canonical = canonical_candidates[0][2]

        has_clean_named_anchor = bool(
            clean_prop_indices or clean_properish_nominal_indices
        )
        conflict = internal_key.startswith("conflicted:")
        source_coref_conflict = any(
            len(roots_per_coref[coref_id]) > 1 for coref_id in coref_ids
        )
        conflict_reasons = []
        if conflict:
            conflict_reasons.append(
                "multiple_named_identity_seeds_in_coref_cluster"
            )
        if source_coref_conflict:
            conflict_reasons.append(
                "source_coreference_cluster_contains_multiple_named_identities"
            )

        if explicit_narrator_target_key is not None:
            is_narrator = internal_key == explicit_narrator_target_key
        elif explicit_narrator_conflict:
            is_narrator = internal_key == "conflicted:0"
        else:
            is_narrator = (
                "0" in coref_ids
                and not source_coref_conflict
            ) or internal_key == "conflicted:0"
        if label is None and is_narrator:
            label = "Narrator"
            label_kind = "system"

        item = CharacterIdentity(
            identity_id=identity_id,
            coref_id=coref_ids[0] if len(coref_ids) == 1 else None,
            member_mention_indices=members,
            label=label,
            label_kind=label_kind,
            canonical_mention_index=canonical,
            canonical_is_quoted=False,
            is_narrator=is_narrator,
            is_established=bool(
                has_clean_named_anchor or repeated_nominal_labels
            ),
            canonical_is_pronominal=False,
            aliases=[surface for surface, _count in aliases.most_common()],
            label_evidence_count=int(label_evidence_count),
            has_clean_named_anchor=has_clean_named_anchor,
            identity_conflict=conflict,
            source_coref_conflict=source_coref_conflict,
            conflict_reasons=conflict_reasons,
            coref_ids=coref_ids,
        )
        identities[identity_id] = item
        for mention_index in members:
            identity_by_mention[mention_index] = identity_id

    if narrator_name is not None and len(matching_seed_indices) == 1:
        matched_seed_mentions = seeds[matching_seed_indices[0]]["mentions"]
        if matched_seed_mentions:
            narrator_resolution["matched_identity_id"] = identity_by_mention.get(
                int(matched_seed_mentions[0])
            )

    return CharacterIdentityRegistry(
        identities,
        identity_by_mention,
        ignored_non_person_mention_count=ignored_non_person,
        conflicted_coref_cluster_count=sum(
            1 for coref_id, roots in roots_per_coref.items()
            if len(roots) > 1
        ),
        narrator_resolution=narrator_resolution,
    )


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
        and identity.has_clean_named_anchor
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
        "identity_has_clean_named_anchor": bool(
            identity and identity.has_clean_named_anchor
        ),
        "identity_conflict": bool(identity and identity.identity_conflict),
        "source_coref_conflict": bool(
            identity and identity.source_coref_conflict
        ),
        "is_generic_role_label": _is_generic_role_surface(text),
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
    elif metadata.get("identity_conflict", False):
        reasons.append("conflicted_coreference_identity")
    elif (
        metadata.get("identity_is_narrator", False)
        and not metadata.get("identity_has_clean_named_anchor", False)
    ):
        reasons.append("narrator_identity_without_clean_named_anchor")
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

        # Role-only surfaces are not character names. They may still serve as
        # a local anonymous speaker when directly linked to this quote, or as
        # an alias inside an identity that has an independently clean name.
        if (
            metadata.get("is_generic_role_label", False)
            and not metadata.get("identity_has_clean_named_anchor", False)
            and not metadata["has_reporting_link"]
        ):
            reasons.append("generic_role_without_named_identity_or_reporting_link")
        if metadata["is_nominal"] and not (
            metadata["has_reporting_link"]
            or metadata["identity_has_clean_named_anchor"]
            or metadata["identity_is_established"]
        ):
            reasons.append("unresolved_nominal_description")

        excluded_reasons = {
            "outside_local_radius", "unlinked_future_mention",
            "inside_target_quote", "quoted_mention_excluded",
            "pronominal_mention_excluded",
            "unresolved_nominal_description",
            "generic_role_without_named_identity_or_reporting_link",
            "narrator_identity_without_clean_named_anchor",
        }
        included = not any(reason in excluded_reasons for reason in reasons)
    else:
        if not metadata.get("identity_is_established", False):
            reasons.append("identity_not_established")
        elif not metadata.get("identity_has_clean_named_anchor", False):
            reasons.append("identity_has_no_clean_named_anchor")
        elif metadata.get("is_generic_role_label", False):
            # A role mention can be an alias of a named identity, but it must
            # not be the canonical global anchor.
            reasons.append("generic_role_cannot_be_global_anchor")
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
                reason in {
                    "quoted_anchor_excluded", "pronominal_anchor_excluded"
                }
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
    name_assignments: Sequence[Any] | None = None,
    narrator_name: str | None = None,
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
        entities, identity_assignments, tokens, quotes,
        name_assignments=name_assignments,
        narrator_name=narrator_name,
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
