#!/usr/bin/env python3
"""Predicted-speaker versus oracle-speaker LitBankCoref ablation.

The ordinary entity and ModernBERT attribution stages run once. LitBankCoref
then runs twice over identical source mentions, initial name clusters, gender
estimates, and quote spans. The second pass replaces a reference-aligned quote's
speaker mention pointer with one canonical, existing, unquoted PER mention.

The maintained reference CSV is an oracle intervention, not independent gold.
"""
from __future__ import annotations

import argparse
import collections
import copy
import csv
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

ROLE_PREFIXES = {
    "mr", "mrs", "ms", "miss", "dr", "doctor", "professor", "prof",
    "inspector", "detective", "senior", "chief", "commissar", "sergeant",
    "officer", "captain", "lieutenant", "major", "colonel", "constable",
    "marshal", "minister", "president", "judge", "sir", "dame", "lord",
    "lady", "father", "mother", "uncle", "aunt",
}
GENERIC_LABELS = {
    "person", "unknown", "anonymous", "unidentified", "speaker", "caller",
    "man", "woman", "boy", "girl", "agent", "officer", "guard", "policeman",
    "policewoman", "detective", "inspector", "soldier", "driver", "narrator",
    "group", "crowd", "people", "they",
}
FIRST_PERSON = {"i", "me", "my", "mine", "myself"}


def norm(value: Any) -> str:
    value = unicodedata.normalize("NFKD", str(value or "")).casefold()
    value = "".join(c for c in value if not unicodedata.combining(c))
    return "".join(c for c in value if c.isalnum())


def word_tokens(value: Any) -> list[str]:
    value = unicodedata.normalize("NFKD", str(value or "")).casefold()
    value = "".join(c for c in value if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", value)


def is_true(value: Any) -> bool:
    return str(value or "").strip().casefold() in {"true", "1", "yes", "y"}


def load_reference(path: Path) -> list[dict[str, Any]]:
    required = {"Start Location", "End Location", "Is Quote", "Speaker", "identity_key"}
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Reference CSV is missing columns: {sorted(missing)}")
        for row_no, row in enumerate(reader, start=2):
            if not is_true(row.get("Is Quote")):
                continue
            try:
                start, end = int(row["Start Location"]), int(row["End Location"])
            except (TypeError, ValueError):
                continue
            identity = str(row.get("identity_key") or "").strip()
            if not identity or end <= start:
                continue
            rows.append({
                "row_no": row_no,
                "start": start,
                "end": end,
                "identity": identity,
                "speaker": str(row.get("Speaker") or "").strip(),
                "expected_speaker": str(row.get("expected_speaker") or "").strip(),
                "chapter": str(row.get("chapter") or row.get("Chapter") or ""),
            })
    return rows


def _identity_is_anonymous(identity: str, rows: list[dict[str, Any]]) -> bool:
    key = norm(identity)
    if not key or key.startswith(("anonymous", "unknown", "unidentified", "narrator")):
        return True
    return any(
        norm(row.get("expected_speaker")) in {"anonymous", "unknown", "unidentified"}
        for row in rows
    )


def build_identity_aliases(reference_rows: list[dict[str, Any]]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Create conservative data-derived aliases; ambiguous aliases are excluded."""
    grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in reference_rows:
        grouped[row["identity"]].append(row)

    aliases_by_identity: dict[str, set[str]] = collections.defaultdict(set)
    alias_to_identities: dict[str, set[str]] = collections.defaultdict(set)

    for identity, rows in grouped.items():
        if _identity_is_anonymous(identity, rows):
            continue
        labels = {identity}
        for row in rows:
            if row["speaker"]:
                labels.add(row["speaker"])
            if row["expected_speaker"] and norm(row["expected_speaker"]) not in {
                "anonymous", "unknown", "unidentified"
            }:
                labels.add(row["expected_speaker"])

        for label in labels:
            parts = word_tokens(label)
            if not parts:
                continue

            variants = [parts]
            stripped = list(parts)
            while stripped and stripped[0] in ROLE_PREFIXES:
                stripped.pop(0)
            if stripped:
                variants.append(stripped)

                # A speaker may be mentioned by a given name alone ("Taskin")
                # or by another individual name component. Add all components;
                # alias_to_identities below records collisions so the anchor
                # selector can use a component only when it is unique.
                variants.extend([[component] for component in stripped])

                # Retain surname and multi-token suffix variants.
                for index in range(1, len(stripped)):
                    if stripped[index:]:
                        variants.append(stripped[index:])

            # Preserve deterministic insertion order while removing duplicates.
            for variant in dict.fromkeys(tuple(value) for value in variants):
                alias = "".join(variant)
                if len(alias) < 3 or alias in GENERIC_LABELS:
                    continue
                aliases_by_identity[identity].add(alias)
                alias_to_identities[alias].add(identity)

    return aliases_by_identity, alias_to_identities


def entity_alias_keys(text: Any) -> list[str]:
    """Return exact and article-stripped mention aliases for conservative matching."""
    parts = word_tokens(text)
    variants = [parts]
    while parts and parts[0] in {"a", "an", "the"}:
        parts = parts[1:]
        if parts:
            variants.append(parts)
    return list(dict.fromkeys(
        "".join(variant) for variant in variants if len("".join(variant)) >= 3
    ))


def entity_fields(entity: tuple[Any, ...]) -> tuple[int, int, str, str, str]:
    start, end, category, text = entity
    parts = str(category).split("_", 1)
    prop = parts[0] if len(parts) == 2 else ""
    ner_type = parts[-1]
    return int(start), int(end), prop, ner_type, str(text)


def build_quote_char_spans(tokens: list[Any], quotes: list[tuple[int, int]]) -> list[tuple[int, int]]:
    token_by_id = {int(token.token_id): token for token in tokens}
    spans = []
    for start, end in quotes:
        start, end = int(start), int(end)
        if start not in token_by_id or end not in token_by_id:
            spans.append((-1, -1))
        else:
            spans.append((
                int(token_by_id[start].startByte),
                int(token_by_id[end].endByte),
            ))
    return spans


def build_oracle_speaker_map(
    tokens: list[Any],
    entities: list[tuple[Any, ...]],
    quotes: list[tuple[int, int]],
    reference_rows: list[dict[str, Any]],
    predicted_mentions: list[int | None],
    min_overlap: float = 0.80,
) -> tuple[list[int | None], list[dict[str, Any]], dict[str, Any]]:
    aliases_by_identity, alias_to_identities = build_identity_aliases(reference_rows)

    # Only existing, unquoted, non-pronominal PER mentions can be anchors.
    anchors: dict[str, list[tuple[int, int, int, int, str]]] = collections.defaultdict(list)
    for entity_index, entity in enumerate(entities):
        start, end, prop, ner_type, text = entity_fields(entity)
        if ner_type != "PER" or prop == "PRON":
            continue
        if start < 0 or end < start or end >= len(tokens):
            continue
        if bool(tokens[start].inQuote) or bool(tokens[end].inQuote):
            continue
        mention_aliases = entity_alias_keys(text)
        matched_identities = set()
        matched_alias = ""
        for alias in mention_aliases:
            matches = alias_to_identities.get(alias, set())
            matched_identities.update(matches)
            if matches and not matched_alias:
                matched_alias = alias
        # The union across exact/article-stripped forms must still identify
        # exactly one reference identity; stripping an article cannot resolve
        # an otherwise ambiguous name.
        if len(matched_identities) != 1:
            continue
        identity = next(iter(matched_identities))
        anchors[identity].append((
            0 if prop == "PROP" else 1,
            -len(matched_alias),
            start,
            entity_index,
            text,
        ))

    canonical_anchor: dict[str, int] = {}
    anchor_text: dict[str, str] = {}
    for identity, candidates in anchors.items():
        candidates.sort()
        _prop_rank, _length_rank, _start, entity_index, text = candidates[0]
        canonical_anchor[identity] = int(entity_index)
        anchor_text[identity] = str(text)

    quote_spans = build_quote_char_spans(tokens, quotes)
    oracle_mentions = list(predicted_mentions)
    alignment_rows = []
    counts = collections.Counter()

    for quote_index, ((token_start, token_end), (char_start, char_end)) in enumerate(zip(quotes, quote_spans)):
        quote_length = max(1, char_end - char_start)
        qualifying = []
        if char_start >= 0 and char_end > char_start:
            for ref in reference_rows:
                overlap = max(0, min(char_end, ref["end"]) - max(char_start, ref["start"]))
                if not overlap:
                    continue
                quote_fraction = overlap / quote_length
                ref_fraction = overlap / max(1, ref["end"] - ref["start"])
                if quote_fraction >= min_overlap and ref_fraction >= min_overlap:
                    qualifying.append((overlap, quote_fraction, ref_fraction, ref))

        qualifying.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        selected = None
        tied = False
        if qualifying:
            selected = qualifying[0][3]
            if len(qualifying) > 1:
                second = qualifying[1]
                if second[0] == qualifying[0][0] and second[3]["identity"] != selected["identity"]:
                    tied = True
                    selected = None

        baseline_mention = predicted_mentions[quote_index] if quote_index < len(predicted_mentions) else None
        row = {
            "quote_index": quote_index,
            "quote_start_token": int(token_start),
            "quote_end_token": int(token_end),
            "quote_start_char": char_start,
            "quote_end_char": char_end,
            "reference_row": "",
            "reference_identity": "",
            "reference_speaker": "",
            "chapter": "",
            "reference_overlap_status": "unmatched",
            "anchor_entity_index": "",
            "anchor_entity_text": "",
            "oracle_override": False,
            "fallback_reason": "",
            "baseline_entity_index": "" if baseline_mention is None else int(baseline_mention),
        }

        if tied:
            row["reference_overlap_status"] = "ambiguous_reference_overlap"
            row["fallback_reason"] = "ambiguous_reference_overlap"
            counts["ambiguous_reference_overlap"] += 1
        elif selected is None:
            row["fallback_reason"] = "no_high_overlap_reference"
            counts["no_high_overlap_reference"] += 1
        else:
            identity = selected["identity"]
            row.update({
                "reference_row": selected["row_no"],
                "reference_identity": identity,
                "reference_speaker": selected["speaker"],
                "chapter": selected["chapter"],
                "reference_overlap_status": "aligned",
            })
            counts["aligned_reference_quotes"] += 1
            anchor = canonical_anchor.get(identity)
            if anchor is None:
                row["fallback_reason"] = "no_unambiguous_unquoted_PER_anchor"
                counts["aligned_but_no_anchor"] += 1
            else:
                oracle_mentions[quote_index] = anchor
                row.update({
                    "anchor_entity_index": anchor,
                    "anchor_entity_text": anchor_text[identity],
                    "oracle_override": True,
                })
                counts["oracle_overrides"] += 1

        alignment_rows.append(row)

    summary = {
        "reference_dialogue_rows": len(reference_rows),
        "predicted_quotes": len(quotes),
        "reference_identities": len(aliases_by_identity),
        "reference_identities_with_anchor": len(canonical_anchor),
        **dict(counts),
        "override_coverage_all_quotes": counts["oracle_overrides"] / max(1, len(quotes)),
        "override_coverage_aligned_quotes": counts["oracle_overrides"] / max(1, counts["aligned_reference_quotes"]),
    }
    return oracle_mentions, alignment_rows, summary


def b3_metrics(gold: list[str], predicted: list[Any]) -> dict[str, Any]:
    if len(gold) != len(predicted):
        raise ValueError("Gold and predicted arrays must have equal length")
    n = len(gold)
    if not n:
        return {"n": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    pred_counts = collections.Counter()
    gold_counts = collections.Counter()
    intersections = collections.Counter()
    normalized_predictions = []
    for index, (gold_id, pred_id) in enumerate(zip(gold, predicted)):
        pred_key = f"__ABSTAIN_{index}" if pred_id is None or str(pred_id) in {"", "None"} else str(pred_id)
        normalized_predictions.append(pred_key)
        pred_counts[pred_key] += 1
        gold_counts[str(gold_id)] += 1
        intersections[(pred_key, str(gold_id))] += 1

    precision = recall = 0.0
    for gold_id, pred_key in zip(gold, normalized_predictions):
        same = intersections[(pred_key, str(gold_id))]
        precision += same / pred_counts[pred_key]
        recall += same / gold_counts[str(gold_id)]
    precision /= n
    recall /= n
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"n": n, "precision": precision, "recall": recall, "f1": f1}


def _speaker_for_quote(index: int, mentions: list[int | None], assignments: list[Any]) -> Any:
    if index >= len(mentions) or mentions[index] is None:
        return None
    mention = int(mentions[index])
    if mention < 0 or mention >= len(assignments):
        return None
    return assignments[mention]




def build_selective_oracle_speaker_map(
    tokens: list[Any],
    entities: list[tuple[Any, ...]],
    quotes: list[tuple[int, int]],
    reference_rows: list[dict[str, Any]],
    baseline_mentions: list[int | None],
    baseline_assignments: list[Any],
    min_cluster_purity: float = 0.95,
    min_cluster_observations: int = 2,
    manual_cluster_links: dict[str, str] | None = None,
    manual_mention_identity_map: dict[str, str] | None = None,
    manual_force_oracle_quotes: set[int] | None = None,
    precomputed_oracle_result: tuple[
        list[int | None], list[dict[str, Any]], dict[str, Any]
    ] | None = None,
) -> tuple[list[int | None], list[dict[str, Any]], dict[str, Any]]:
    """Correct only quote pointers whose baseline COREF identity is not already
    supported as the reference speaker.

    A baseline cluster is considered identifiable by (1) unambiguous mention
    aliases in its member PER mentions, including a role prefix only when that
    role uniquely identifies one reference character in this book, or (2) a
    sufficiently consistent history of aligned baseline quote assignments.
    The latter is explicitly reference-informed and is used only for this
    selective-oracle diagnostic, never as an inference-time feature.
    """
    if not 0.0 <= min_cluster_purity <= 1.0:
        raise ValueError("min_cluster_purity must be between 0 and 1")
    if min_cluster_observations < 1:
        raise ValueError("min_cluster_observations must be at least 1")

    if precomputed_oracle_result is None:
        full_oracle_mentions, alignment, full_summary = build_oracle_speaker_map(
            tokens, entities, quotes, reference_rows, baseline_mentions
        )
    else:
        full_oracle_mentions, alignment, full_summary = precomputed_oracle_result
    _aliases_by_identity, alias_to_identities = build_identity_aliases(reference_rows)

    # A professional role may identify a single character (for example,
    # "Inspector" -> Inspector Borlú). Never treat greetings such as "sir"
    # as identity aliases: they are address relations, not names.
    safe_role_prefixes = {
        "inspector", "detective", "senior", "chief", "commissar", "sergeant",
        "officer", "captain", "lieutenant", "major", "colonel", "constable",
        "marshal", "minister", "president", "judge",
    }
    role_to_identities: dict[str, set[str]] = collections.defaultdict(set)
    grouped_reference: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for reference in reference_rows:
        grouped_reference[str(reference["identity"])].append(reference)
    for identity, rows in grouped_reference.items():
        for row in rows:
            for label in (identity, row.get("speaker"), row.get("expected_speaker")):
                parts = word_tokens(label)
                prefix = []
                for part in parts:
                    if part not in safe_role_prefixes:
                        break
                    prefix.append(part)
                    role_to_identities["".join(prefix)].add(identity)
    for role_alias, identities in role_to_identities.items():
        if len(identities) == 1:
            alias_to_identities[role_alias].update(identities)

    cluster_alias_identities: dict[str, set[str]] = collections.defaultdict(set)
    prop_cluster_identities: dict[str, set[str]] = collections.defaultdict(set)
    for entity_index, entity in enumerate(entities):
        _start, _end, prop, ner_type, text = entity_fields(entity)
        if ner_type != "PER" or prop == "PRON" or entity_index >= len(baseline_assignments):
            continue
        cluster = baseline_assignments[entity_index]
        if cluster is None:
            continue
        matched = set()
        for alias in entity_alias_keys(text):
            matched.update(alias_to_identities.get(alias, set()))
        if matched:
            cluster_alias_identities[str(cluster)].update(matched)
            if prop == "PROP":
                prop_cluster_identities[str(cluster)].update(matched)

    # Manually reviewed orphan links are accepted only when the target cluster
    # contains PROP_PER mentions that resolve to exactly one reference identity.
    manual_link_sources: dict[str, str] = {}
    for orphan_cluster, named_cluster in (manual_cluster_links or {}).items():
        target_identities = prop_cluster_identities.get(str(named_cluster), set())
        if len(target_identities) == 1:
            cluster_alias_identities[str(orphan_cluster)].update(target_identities)
            manual_link_sources[str(orphan_cluster)] = str(named_cluster)

    # Reference identities observed among baseline quote pointers provide a
    # second, lower-confidence way to identify fragmented/unnamed clusters.
    quote_observations: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for row in alignment:
        if row.get("reference_overlap_status") != "aligned":
            continue
        quote_index = int(row["quote_index"])
        cluster = _speaker_for_quote(
            quote_index, baseline_mentions, baseline_assignments
        )
        if cluster is not None:
            quote_observations[str(cluster)][str(row["reference_identity"])] += 1

    cluster_mapping: dict[str, dict[str, Any]] = {}
    all_clusters = (
        set(cluster_alias_identities)
        | set(quote_observations)
        | {
            str(value) for value in baseline_assignments
            if value is not None
        }
    )
    for cluster in all_clusters:
        alias_identities = cluster_alias_identities.get(cluster, set())
        observations = quote_observations.get(cluster, collections.Counter())
        if len(alias_identities) == 1:
            cluster_mapping[cluster] = {
                "identity": next(iter(alias_identities)),
                "source": (
                    "manual_reviewed_orphan_to_PROP_PER_cluster"
                    if cluster in manual_link_sources
                    else "unique_member_name_or_role_alias"
                ),
                "manual_target_coref_id": manual_link_sources.get(cluster),
                "purity": 1.0,
                "observation_count": int(sum(observations.values())),
                "alias_identity_count": 1,
                "status": "uniquely_mapped",
            }
        elif len(alias_identities) > 1:
            cluster_mapping[cluster] = {
                "identity": None,
                "source": "conflicting_member_aliases",
                "purity": 0.0,
                "observation_count": int(sum(observations.values())),
                "alias_identity_count": len(alias_identities),
                "status": "ambiguous",
            }
        elif observations:
            total = sum(observations.values())
            ordered = observations.most_common()
            top_identity, top_count = ordered[0]
            tied = len(ordered) > 1 and ordered[1][1] == top_count
            purity = top_count / total
            if (
                not tied
                and total >= min_cluster_observations
                and purity >= min_cluster_purity
            ):
                cluster_mapping[cluster] = {
                    "identity": top_identity,
                    "source": "baseline_quote_reference_mode",
                    "purity": purity,
                    "observation_count": int(total),
                    "alias_identity_count": 0,
                    "status": "uniquely_mapped",
                }
            else:
                cluster_mapping[cluster] = {
                    "identity": None,
                    "source": "insufficient_or_mixed_quote_history",
                    "purity": purity,
                    "observation_count": int(total),
                    "alias_identity_count": 0,
                    "status": "ambiguous" if tied else "unresolved",
                }
        else:
            cluster_mapping[cluster] = {
                "identity": None,
                "source": "no_identity_evidence",
                "purity": 0.0,
                "observation_count": 0,
                "alias_identity_count": 0,
                "status": "unresolved",
            }

    selective_mentions = list(baseline_mentions)
    selective_rows = []
    counts = collections.Counter()
    for row in alignment:
        result = dict(row)
        if row.get("reference_overlap_status") != "aligned":
            result.update({
                "selective_oracle_override": False,
                "selective_action": "not_reference_aligned",
            })
            selective_rows.append(result)
            continue

        quote_index = int(row["quote_index"])
        baseline_mention = (
            baseline_mentions[quote_index]
            if quote_index < len(baseline_mentions) else None
        )
        baseline_cluster = _speaker_for_quote(
            quote_index, baseline_mentions, baseline_assignments
        )
        mapping = (
            cluster_mapping.get(str(baseline_cluster))
            if baseline_cluster is not None else None
        ) or {
            "identity": None,
            "source": "no_baseline_speaker_cluster",
            "purity": 0.0,
            "observation_count": 0,
            "alias_identity_count": 0,
            "status": "unresolved",
        }
        reference_identity = str(row["reference_identity"])
        anchor_value = row.get("anchor_entity_index")
        try:
            anchor = int(anchor_value) if anchor_value not in (None, "") else None
        except (TypeError, ValueError):
            anchor = None

        manual_mention_identity = (
            (manual_mention_identity_map or {}).get(str(baseline_mention))
            if baseline_mention is not None else None
        )
        force_quote = quote_index in (manual_force_oracle_quotes or set())

        if force_quote and anchor is not None:
            selective_mentions[quote_index] = anchor
            action = "manual_force_oracle_override"
        elif force_quote and anchor is None:
            action = "manual_force_without_safe_anchor_kept_baseline"
        elif (
            manual_mention_identity is not None
            and manual_mention_identity == reference_identity
            and baseline_mention is not None
        ):
            action = "preserved_baseline_by_manual_mention_identity"
        elif (
            manual_mention_identity is not None
            and manual_mention_identity != reference_identity
            and anchor is not None
        ):
            selective_mentions[quote_index] = anchor
            action = "corrected_by_manual_mention_identity"
        elif mapping["identity"] == reference_identity and baseline_mention is not None:
            action = "preserved_baseline_already_correct"
        elif mapping["identity"] is not None and anchor is not None:
            # Only override when the baseline cluster positively identifies a
            # different person. A mixed/unmapped cluster is not proof that this
            # particular mention is wrong, so preserve it conservatively.
            selective_mentions[quote_index] = anchor
            action = "corrected_mapped_wrong_identity"
        elif baseline_mention is None and anchor is not None:
            selective_mentions[quote_index] = anchor
            action = "filled_baseline_abstention"
        elif anchor is None:
            action = "no_safe_anchor_kept_baseline"
        else:
            action = "baseline_identity_uncertain_preserved"
        counts[action] += 1

        selective_override = (
            baseline_mention != selective_mentions[quote_index]
        )
        result.update({
            "selective_oracle_override": bool(selective_override),
            "selective_action": action,
            "baseline_speaker_cluster": baseline_cluster,
            "baseline_cluster_reference_identity": mapping["identity"] or "",
            "baseline_cluster_mapping_source": mapping["source"],
            "baseline_cluster_mapping_status": mapping["status"],
            "baseline_cluster_reference_purity": float(mapping["purity"]),
            "baseline_cluster_reference_observations": int(mapping["observation_count"]),
            "baseline_mention_manual_identity": manual_mention_identity or "",
            "manual_force_oracle_quote": bool(force_quote),
            "selective_anchor_entity_index": (
                anchor if selective_override else ""
            ),
        })
        # Keep calculate_metrics' overridden subset aligned with this variant.
        result["oracle_override"] = bool(selective_override)
        selective_rows.append(result)

    counts["selective_oracle_overrides"] = sum(
        1 for row in selective_rows if row.get("selective_oracle_override")
    )
    counts["aligned_reference_quotes"] = sum(
        1 for row in selective_rows
        if row.get("reference_overlap_status") == "aligned"
    )
    mapping_counts = collections.Counter(
        row.get("status", "unknown") for row in cluster_mapping.values()
    )
    summary = {
        "method": (
            "Preserve the baseline pointer when its selected mention is manually "
            "mapped to the reference identity, or its baseline COREF cluster "
            "maps uniquely to that identity by member name/unique role alias or "
            "very high-purity reference-informed history. Override only when "
            "there is positive evidence of a different identity, the baseline "
            "abstained, or the quote is manually adjudicated for correction. "
            "Ambiguous/unmapped baseline pointers are preserved."
        ),
        "min_cluster_purity": min_cluster_purity,
        "min_cluster_observations": min_cluster_observations,
        "baseline_clusters": len(cluster_mapping),
        "baseline_clusters_uniquely_mapped": mapping_counts["uniquely_mapped"],
        "baseline_clusters_ambiguous": mapping_counts["ambiguous"],
        "baseline_clusters_unresolved": mapping_counts["unresolved"],
        **dict(counts),
        "full_oracle_summary": full_summary,
    }
    return selective_mentions, selective_rows, summary


def calculate_metrics(
    entities: list[tuple[Any, ...]],
    quotes: list[tuple[int, int]],
    alignment: list[dict[str, Any]],
    baseline_mentions: list[int | None],
    oracle_mentions: list[int | None],
    baseline_assignments: list[Any],
    oracle_assignments: list[Any],
) -> dict[str, Any]:
    aligned = [row for row in alignment if row["reference_overlap_status"] == "aligned"]
    overridden = [row for row in aligned if row["oracle_override"]]

    def quote_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
        gold = [row["reference_identity"] for row in rows]
        base = [_speaker_for_quote(int(row["quote_index"]), baseline_mentions, baseline_assignments) for row in rows]
        oracle = [_speaker_for_quote(int(row["quote_index"]), oracle_mentions, oracle_assignments) for row in rows]
        bm = b3_metrics(gold, base)
        om = b3_metrics(gold, oracle)
        return {"baseline": bm, "oracle": om, "delta_f1": om["f1"] - bm["f1"]}

    # Build a token-to-quote lookup once, avoiding a quote x entity nested scan.
    token_owner: dict[int, int] = {}
    quote_width: dict[int, int] = {}
    for qi, (start, end) in enumerate(quotes):
        width = int(end) - int(start)
        quote_width[qi] = width
        for token_id in range(int(start), int(end) + 1):
            previous = token_owner.get(token_id)
            if previous is None or width < quote_width[previous]:
                token_owner[token_id] = qi

    aligned_by_q = {int(row["quote_index"]): row for row in aligned}
    fp_gold, fp_base, fp_oracle = [], [], []
    for entity_index, entity in enumerate(entities):
        start, end, prop, ner_type, text = entity_fields(entity)
        if prop != "PRON" or ner_type != "PER" or norm(text) not in FIRST_PERSON:
            continue
        qi = token_owner.get(start)
        if qi is None or qi not in aligned_by_q:
            continue
        q_start, q_end = quotes[qi]
        if start < q_start or end > q_end:
            continue
        fp_gold.append(aligned_by_q[qi]["reference_identity"])
        fp_base.append(baseline_assignments[entity_index])
        fp_oracle.append(oracle_assignments[entity_index])

    fp_base_metrics = b3_metrics(fp_gold, fp_base)
    fp_oracle_metrics = b3_metrics(fp_gold, fp_oracle)

    per_chapter = {}
    for chapter in sorted({row["chapter"] for row in aligned}):
        subset = [row for row in aligned if row["chapter"] == chapter]
        per_chapter[chapter] = quote_metrics(subset)

    return {
        "quote_speaker_coreference": {
            "all_aligned": quote_metrics(aligned),
            "oracle_overridden": quote_metrics(overridden),
        },
        "first_person_pronouns_inside_aligned_quotes": {
            "baseline": fp_base_metrics,
            "oracle": fp_oracle_metrics,
            "delta_f1": fp_oracle_metrics["f1"] - fp_base_metrics["f1"],
        },
        "per_chapter": per_chapter,
    }


def evaluate_character_candidate_recall(
    reference_rows: list[dict[str, Any]],
    alignment: list[dict[str, Any]],
    entities: list[tuple[Any, ...]],
    registry: Any,
    candidate_audits: list[dict[str, Any]],
    quote_audits: list[dict[str, Any]],
) -> dict[str, Any]:
    """Measure candidate recall and whether the selected identity is correct.

    Reference aliases are used only to label the evaluation target. Candidate
    generation, identity clustering, ranking and selection remain reference-blind.
    A mention must match exactly one reference identity; an inferred identity
    cluster must in turn map to exactly one reference identity.
    """
    _aliases_by_identity, alias_to_identities = build_identity_aliases(reference_rows)

    entity_reference_identity: dict[int, str] = {}
    reference_entity_counts_by_identity: collections.Counter = collections.Counter()
    ambiguous_alias_reference_ids: set[str] = set()
    ambiguous_alias_mention_count = 0
    for entity_index, entity in enumerate(entities):
        _start, _end, prop, ner_type, text = entity_fields(entity)
        if ner_type != "PER" or prop not in {"PROP", "NOM"}:
            continue
        matches: set[str] = set()
        for alias in entity_alias_keys(text):
            matches.update(alias_to_identities.get(alias, set()))
        if len(matches) == 1:
            reference_identity = next(iter(matches))
            entity_reference_identity[entity_index] = reference_identity
            reference_entity_counts_by_identity[reference_identity] += 1
        elif len(matches) > 1:
            ambiguous_alias_mention_count += 1
            ambiguous_alias_reference_ids.update(matches)

    reference_ids_by_inferred_identity: dict[str, set[str]] = collections.defaultdict(set)
    reference_inferred_identity_ids: dict[str, set[str]] = collections.defaultdict(set)
    for mention_index, reference_identity in entity_reference_identity.items():
        inferred = registry.identity_for_mention(mention_index)
        if inferred is not None:
            reference_ids_by_inferred_identity[inferred.identity_id].add(reference_identity)
            reference_inferred_identity_ids[reference_identity].add(inferred.identity_id)

    uniquely_represented_reference_ids = {
        next(iter(reference_ids))
        for reference_ids in reference_ids_by_inferred_identity.values()
        if len(reference_ids) == 1
    }
    ambiguously_clustered_reference_ids = {
        reference_id
        for reference_ids in reference_ids_by_inferred_identity.values()
        if len(reference_ids) > 1
        for reference_id in reference_ids
    }

    reference_rows_by_identity: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in reference_rows:
        reference_rows_by_identity[str(row["identity"])].append(row)

    candidate_audit_by_quote = {
        int(row["quote_index"]): row for row in candidate_audits
        if row.get("quote_index") is not None
    }
    quote_audit_by_quote = {
        int(row["quote_index"]): row for row in quote_audits
        if row.get("quote_index") is not None
    }

    quote_results: dict[int, dict[str, Any]] = {}
    chapter_counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    overall = collections.Counter()

    for aligned_row in alignment:
        if aligned_row.get("reference_overlap_status") != "aligned":
            continue
        quote_index = int(aligned_row["quote_index"])
        reference_identity = str(aligned_row.get("reference_identity") or "")
        identity_rows = reference_rows_by_identity.get(reference_identity, [])
        is_anonymous = _identity_is_anonymous(reference_identity, identity_rows)
        chapter = str(aligned_row.get("chapter") or "")
        quote_audit = quote_audit_by_quote.get(quote_index, {})
        selected_identity_id = quote_audit.get("selected_identity_id")
        selected_reference_ids = (
            reference_ids_by_inferred_identity.get(str(selected_identity_id), set())
            if selected_identity_id is not None else set()
        )
        selected_correct = selected_reference_ids == {reference_identity}

        if is_anonymous:
            details = {
                "quote_index": quote_index,
                "reference_identity": reference_identity,
                "candidate_recall_evaluable": False,
                "reference_identity_detected": False,
                "candidate_pool_contains_reference_identity": False,
                "selected_identity_correct": False,
                "candidate_recall_status": "anonymous_or_unknown_reference",
                "candidate_pool_identity_count": 0,
                "selected_identity_id": selected_identity_id,
                "selected_identity_reference_ids": sorted(selected_reference_ids),
                "reference_matching_entity_count": 0,
                "reference_registry_identity_count": 0,
                "reference_matching_identity_ids": [],
            }
            quote_results[quote_index] = details
            continue

        overall["named_aligned_quotes"] += 1
        chapter_counts[chapter]["named_aligned_quotes"] += 1

        detected = reference_identity in uniquely_represented_reference_ids
        ambiguous = (
            reference_identity in ambiguously_clustered_reference_ids
            or reference_identity in ambiguous_alias_reference_ids
        )
        if detected:
            overall["reference_identity_detected_quotes"] += 1
            chapter_counts[chapter]["reference_identity_detected_quotes"] += 1

        selected_context = quote_audit.get("context_graph_index")
        candidate_audit = candidate_audit_by_quote.get(quote_index, {})
        selected_context_audit = None
        for context in candidate_audit.get("contexts", []):
            if context.get("context_graph_index") == selected_context:
                selected_context_audit = context
                break

        candidate_identity_ids = {
            str(row.get("identity_id"))
            for row in (selected_context_audit or {}).get("candidate_rows", [])
            if row.get("identity_id") is not None
        }
        matching_candidate_identity_ids = sorted(
            identity_id
            for identity_id in candidate_identity_ids
            if reference_ids_by_inferred_identity.get(identity_id, set())
            == {reference_identity}
        )
        hit = bool(matching_candidate_identity_ids)
        if hit:
            overall["candidate_recall_hits"] += 1
            chapter_counts[chapter]["candidate_recall_hits"] += 1
            status = "hit"
        elif detected:
            status = "correct_identity_not_in_selected_candidate_pool"
        elif ambiguous:
            status = "reference_identity_mapping_ambiguous"
        else:
            status = "reference_identity_not_detected"

        if selected_correct:
            overall["selected_identity_correct_count"] += 1
            chapter_counts[chapter]["selected_identity_correct_count"] += 1
        if hit and not selected_correct:
            overall["candidate_pool_hit_but_selected_wrong"] += 1
            chapter_counts[chapter]["candidate_pool_hit_but_selected_wrong"] += 1
        if selected_context_audit is None:
            overall["quotes_without_selected_context_audit"] += 1
            chapter_counts[chapter]["quotes_without_selected_context_audit"] += 1

        details = {
            "quote_index": quote_index,
            "chapter": chapter,
            "reference_identity": reference_identity,
            "candidate_recall_evaluable": True,
            "reference_identity_detected": bool(detected),
            "reference_identity_mapping_ambiguous": bool(ambiguous and not detected),
            "candidate_pool_contains_reference_identity": hit,
            "selected_identity_correct": bool(selected_correct),
            "candidate_recall_status": status,
            "selected_context_graph_index": selected_context,
            "candidate_pool_identity_count": len(candidate_identity_ids),
            "selected_identity_id": selected_identity_id,
            "selected_identity_reference_ids": sorted(selected_reference_ids),
            "reference_matching_entity_count": int(
                reference_entity_counts_by_identity[reference_identity]
            ),
            "reference_registry_identity_count": len(
                reference_inferred_identity_ids.get(reference_identity, set())
            ),
            "reference_matching_identity_ids": matching_candidate_identity_ids,
        }
        quote_results[quote_index] = details

    def rates(counts: collections.Counter) -> dict[str, Any]:
        named = int(counts["named_aligned_quotes"])
        detected_count = int(counts["reference_identity_detected_quotes"])
        hit_count = int(counts["candidate_recall_hits"])
        correct_count = int(counts["selected_identity_correct_count"])
        return {
            "named_aligned_quotes": named,
            "reference_identity_detected_quotes": detected_count,
            "candidate_recall_hits": hit_count,
            "selected_identity_correct_count": correct_count,
            "candidate_pool_hit_but_selected_wrong": int(
                counts["candidate_pool_hit_but_selected_wrong"]
            ),
            "reference_identity_detection_coverage": (
                detected_count / named if named else 0.0
            ),
            "candidate_recall_given_identity_detected": (
                hit_count / detected_count if detected_count else 0.0
            ),
            "end_to_end_candidate_recall": hit_count / named if named else 0.0,
            "selected_identity_top1_accuracy": (
                correct_count / named if named else 0.0
            ),
            "selected_identity_accuracy_given_identity_detected": (
                correct_count / detected_count if detected_count else 0.0
            ),
            "selected_identity_accuracy_given_candidate_hit": (
                correct_count / hit_count if hit_count else 0.0
            ),
        }

    per_chapter = {
        chapter: rates(counts)
        for chapter, counts in sorted(chapter_counts.items())
    }
    return {
        "methodology": (
            "Reference labels are used only for evaluation. Detected PER PROP/NOM "
            "mentions map to a reference identity only through a unique exact or "
            "article-stripped alias. A neutral-coreference cluster maps to a reference "
            "identity only when all uniquely matching member mentions agree. Candidate "
            "recall checks the selected context's candidate pool. Selected top-1 "
            "accuracy separately checks whether the identity actually chosen maps "
            "uniquely to the reference speaker. The current identity mapping is "
            "cluster-level; it does not independently certify that a cluster's "
            "canonical anchor surface is itself a correct alias."
        ),
        "overall": {
            **rates(overall),
            "anonymous_or_unknown_aligned_quotes": sum(
                1 for row in quote_results.values()
                if row["candidate_recall_status"] == "anonymous_or_unknown_reference"
            ),
            "ambiguous_alias_mention_count": ambiguous_alias_mention_count,
            "ambiguously_clustered_reference_identity_count": len(
                ambiguously_clustered_reference_ids
            ),
            "quotes_without_selected_context_audit": int(
                overall["quotes_without_selected_context_audit"]
            ),
        },
        "per_chapter": per_chapter,
        "quotes": [quote_results[index] for index in sorted(quote_results)],
    }


def write_entities(path: Path, entities: list[tuple[Any, ...]], assignments: list[Any]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow(["COREF", "start_token", "end_token", "prop", "cat", "text"])
        for assignment, entity in zip(assignments, entities):
            start, end, category, text = entity
            parts = str(category).split("_", 1)
            writer.writerow([assignment, start, end, parts[0] if len(parts) == 2 else "", parts[-1], text])


def write_quotes(
    path: Path,
    tokens: list[Any],
    quotes: list[tuple[int, int]],
    attributed: list[int | None],
    entities: list[tuple[Any, ...]],
    assignments: list[Any],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow(["quote_start", "quote_end", "mention_start", "mention_end", "mention_phrase", "char_id", "quote"])
        for index, (start, end) in enumerate(quotes):
            mention = attributed[index] if index < len(attributed) else None
            if mention is None or not 0 <= int(mention) < len(entities):
                mention_start = mention_end = phrase = speaker = ""
            else:
                mention_start, mention_end, _category, phrase = entities[int(mention)]
                speaker = assignments[int(mention)]
            text = " ".join(token.text for token in tokens[int(start):int(end) + 1])
            writer.writerow([start, end, mention_start, mention_end, phrase, speaker, text])


def write_alignment(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("No quote alignment rows to write")
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_no_anchor_quote_audit(
    path: Path,
    tokens: list[Any],
    entities: list[tuple[Any, ...]],
    quotes: list[tuple[int, int]],
    alignment: list[dict[str, Any]],
    context_window_tokens: int = 250,
) -> tuple[int, int]:
    """Export nearby non-pronominal PER mentions with speaker-likelihood features.

    Non-PER mentions are excluded. A prior unquoted PER mention is a potential
    speaker candidate; a post-quote mention is a potential candidate only when
    its dependency head links it to a local speech-reporting verb whose nearest
    quote is this quote. Mentions inside quotations and unrelated future
    introductions remain visible but are not marked as potential speakers.
    """
    if context_window_tokens < 0:
        raise ValueError("context_window_tokens must be non-negative")

    unresolved = [
        row for row in alignment
        if row.get("reference_overlap_status") == "aligned"
        and row.get("fallback_reason") == "no_unambiguous_unquoted_PER_anchor"
    ]

    fieldnames = [
        "quote_index", "quote_start_token", "quote_end_token", "quote_text",
        "reference_identity", "reference_speaker", "chapter", "fallback_reason",
        "baseline_entity_index", "baseline_entity_start_token",
        "baseline_entity_end_token", "baseline_entity_prop",
        "baseline_entity_cat", "baseline_entity_text",
        "candidate_entity_index", "candidate_start_token", "candidate_end_token",
        "candidate_prop", "candidate_cat", "candidate_text",
        "candidate_is_unquoted", "candidate_distance_tokens",
        "candidate_position", "candidate_is_prior_unquoted_PER",
        "candidate_has_local_reporting_relation", "candidate_reporting_verb",
        "candidate_reporting_verb_index", "candidate_is_potential_speaker",
    ]

    from booknlp.english.dialogue_context_ranking import (
        build_quote_position_index,
        candidate_dialogue_features,
    )
    quote_position_index = build_quote_position_index(quotes)

    audit_rows = []
    for alignment_row in unresolved:
        quote_index = int(alignment_row["quote_index"])
        if not 0 <= quote_index < len(quotes):
            continue
        quote_start, quote_end = map(int, quotes[quote_index])
        quote_text = " ".join(
            token.text for token in tokens[quote_start:quote_end + 1]
        )

        baseline_index_value = alignment_row.get("baseline_entity_index")
        try:
            baseline_index = int(baseline_index_value)
        except (TypeError, ValueError):
            baseline_index = None

        baseline = None
        if baseline_index is not None and 0 <= baseline_index < len(entities):
            b_start, b_end, b_prop, b_cat, b_text = entity_fields(entities[baseline_index])
            baseline = {
                "baseline_entity_index": baseline_index,
                "baseline_entity_start_token": b_start,
                "baseline_entity_end_token": b_end,
                "baseline_entity_prop": b_prop,
                "baseline_entity_cat": b_cat,
                "baseline_entity_text": b_text,
            }
        else:
            baseline = {
                "baseline_entity_index": baseline_index_value or "",
                "baseline_entity_start_token": "",
                "baseline_entity_end_token": "",
                "baseline_entity_prop": "",
                "baseline_entity_cat": "",
                "baseline_entity_text": "",
            }

        base_row = {
            "quote_index": quote_index,
            "quote_start_token": quote_start,
            "quote_end_token": quote_end,
            "quote_text": quote_text,
            "reference_identity": alignment_row.get("reference_identity", ""),
            "reference_speaker": alignment_row.get("reference_speaker", ""),
            "chapter": alignment_row.get("chapter", ""),
            "fallback_reason": alignment_row.get("fallback_reason", ""),
            **baseline,
        }

        nearby = []
        for entity_index, entity in enumerate(entities):
            start, end, prop, ner_type, text = entity_fields(entity)
            if start < 0 or end < start or end >= len(tokens):
                continue
            # This is a speaker-candidate audit, not a general mention audit.
            # Non-PER categories (including NOM_LOC/NOM_FAC/etc.) are excluded.
            # Pronouns are not safe identity anchors or candidate introductions.
            if ner_type != "PER" or prop == "PRON":
                continue
            distance = max(0, start - quote_end - 1, quote_start - end - 1)
            if distance > context_window_tokens:
                continue
            is_unquoted = not (
                bool(tokens[start].inQuote) or bool(tokens[end].inQuote)
            )
            features = candidate_dialogue_features(
                quote_index, entity_index, quotes, entities, tokens,
                quote_position_index=quote_position_index,
            )
            # Do not list a future introduction or a mention inside dialogue
            # as a speaker option. Only prior unquoted PER mentions and
            # syntactically linked local reporting subjects remain.
            if not features["is_potential_speaker"]:
                continue
            nearby.append({
                "candidate_entity_index": entity_index,
                "candidate_start_token": start,
                "candidate_end_token": end,
                "candidate_prop": prop,
                "candidate_cat": ner_type,
                "candidate_text": text,
                "candidate_is_unquoted": is_unquoted,
                "candidate_distance_tokens": distance,
                "candidate_position": features["position"],
                "candidate_is_prior_unquoted_PER": features["is_prior_unquoted_per"],
                "candidate_has_local_reporting_relation": features["has_local_reporting_relation"],
                "candidate_reporting_verb": features["reporting_verb"] or "",
                "candidate_reporting_verb_index": (
                    "" if features["reporting_verb_index"] is None
                    else features["reporting_verb_index"]
                ),
                "candidate_is_potential_speaker": features["is_potential_speaker"],
            })

        nearby.sort(key=lambda candidate: (
            candidate["candidate_distance_tokens"],
            candidate["candidate_start_token"],
            candidate["candidate_entity_index"],
        ))
        if nearby:
            for candidate in nearby:
                row = dict(base_row)
                row.update(candidate)
                audit_rows.append(row)
        else:
            row = dict(base_row)
            row.update({
                "candidate_entity_index": "",
                "candidate_start_token": "",
                "candidate_end_token": "",
                "candidate_prop": "",
                "candidate_cat": "",
                "candidate_text": "",
                "candidate_is_unquoted": "",
                "candidate_distance_tokens": "",
                "candidate_position": "",
                "candidate_is_prior_unquoted_PER": "",
                "candidate_has_local_reporting_relation": "",
                "candidate_reporting_verb": "",
                "candidate_reporting_verb_index": "",
                "candidate_is_potential_speaker": "",
            })
            audit_rows.append(row)

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(audit_rows)

    return len(unresolved), len(audit_rows)


def parse_manual_cluster_links(value: str) -> dict[str, str]:
    """Parse manually reviewed baseline_coref_id:named_coref_id pairs."""
    links: dict[str, str] = {}
    for item in str(value or "").split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":", 1)
        if len(parts) != 2 or not all(part.strip() for part in parts):
            raise ValueError(
                f"Invalid manual cluster link {item!r}; expected orphan_id:named_id"
            )
        orphan, named = (part.strip() for part in parts)
        if orphan == named:
            raise ValueError("Manual orphan links must connect distinct clusters")
        links[orphan] = named
    return links


def apply_orphan_cluster_reconciliation(
    baseline_assignments: list[Any],
    reconciliation: dict[str, Any],
) -> tuple[list[Any], dict[str, Any]]:
    """Apply orphan->named links and allocate a distinct ID to each orphan.

    Existing named/coreference IDs are retained. Linked orphans take the ID of
    their PROP_PER target; every non-linked orphan receives a fresh numeric ID
    above the existing range. The source assignments are never mutated.
    """
    reconciled = list(baseline_assignments)
    rows = list(reconciliation.get("clusters", []))
    id_map: dict[str, Any] = {}
    labels = {}
    numeric_ids = []
    for value in baseline_assignments:
        try:
            numeric_ids.append(int(value))
        except (TypeError, ValueError):
            continue
    next_id = max(numeric_ids, default=0) + 1

    for row in rows:
        source_id = str(row["orphan_coref_id"])
        if row.get("status") == "linked" and row.get("target_named_coref_id") not in ("", None):
            target_id = row["target_named_coref_id"]
            try:
                target_id = int(target_id)
            except (TypeError, ValueError):
                target_id = str(target_id)
            reconciled_id = target_id
        else:
            reconciled_id = next_id
            next_id += 1
        id_map[source_id] = reconciled_id
        labels[str(reconciled_id)] = (
            row.get("suggested_reference_identity")
            if row.get("status") == "linked"
            else row.get("assigned_identity", "")
        )

        row["reconciled_coref_id"] = reconciled_id
        row["reconciliation_applied"] = True
        row["merged_into_named_cluster"] = bool(
            row.get("status") == "linked"
        )

    for index, value in enumerate(baseline_assignments):
        mapped = id_map.get(str(value))
        if mapped is not None:
            reconciled[index] = mapped

    # Occurrence-level adjudications split a specific mention out of a
    # contaminated global cluster (e.g. two occurrences of "sir" with
    # different addressees). This is intentionally limited to reviewed indices.
    applied_mention_overrides = []
    for override in reconciliation.get("manual_mention_overrides", []):
        mention_index = int(override["mention_index"])
        if not 0 <= mention_index < len(reconciled):
            continue
        target_id = override["target_named_coref_id"]
        try:
            target_id = int(target_id)
        except (TypeError, ValueError):
            target_id = str(target_id)
        old_id = reconciled[mention_index]
        reconciled[mention_index] = target_id
        applied_mention_overrides.append({
            **override,
            "previous_reconciled_coref_id": old_id,
            "reconciled_coref_id": target_id,
        })

    reconciliation["applied_mention_overrides"] = applied_mention_overrides
    reconciliation["applied_coref_id_map"] = id_map
    reconciliation["reconciled_identity_labels"] = labels
    reconciliation["reconciliation_applied"] = True
    reconciliation["reconciled_coref_cluster_count"] = len({
        str(value) for value in reconciled if value is not None
    })
    reconciliation["reconciled_unknown_cluster_count"] = sum(
        str(row.get("assigned_identity", "")).startswith("UNKNOWN_")
        for row in rows
    )
    reconciliation["reconciled_ambiguous_cluster_count"] = sum(
        str(row.get("assigned_identity", "")).startswith("AMBIGUOUS_")
        for row in rows
    )
    return reconciled, reconciliation


def build_orphan_cluster_reconciliation(
    entities: list[tuple[Any, ...]],
    baseline_assignments: list[Any],
    alignment: list[dict[str, Any]],
    reference_rows: list[dict[str, Any]],
    manual_links: dict[str, str] | None = None,
    manual_mention_identity_map: dict[str, str] | None = None,
    speaker_cluster_key: str = "baseline_speaker_cluster",
    min_quote_observations: int = 2,
    min_quote_purity: float = 0.95,
) -> dict[str, Any]:
    """Resolve each PER coref cluster lacking PROP_PER before giving it UNKNOWN_n.

    The report is deliberately a sidecar identity mapping; it does not rewrite
    BookNLP coreference IDs. Strong automatic links require a unique mention
    alias or repeated, high-purity reference-linked speaker evidence. A manually
    reviewed orphan->named cluster map can supply a link where the current
    model's coreference chain is fragmented (e.g. the Vilyem/your chain).
    """
    if len(entities) != len(baseline_assignments):
        raise ValueError("entities and baseline assignments must have equal length")
    if min_quote_observations < 1:
        raise ValueError("min_quote_observations must be at least 1")
    if not 0.0 <= min_quote_purity <= 1.0:
        raise ValueError("min_quote_purity must be between 0 and 1")
    manual_links = dict(manual_links or {})
    _aliases_by_identity, alias_to_identities = build_identity_aliases(reference_rows)

    # A title-only alias is usable only when it names one character in the book.
    safe_roles = {
        "inspector", "detective", "senior", "chief", "commissar", "sergeant",
        "officer", "captain", "lieutenant", "major", "colonel", "constable",
        "marshal", "minister", "president", "judge",
    }
    role_targets: dict[str, set[str]] = collections.defaultdict(set)
    by_identity: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in reference_rows:
        by_identity[str(row["identity"])].append(row)
    for identity, rows in by_identity.items():
        for row in rows:
            for label in (identity, row.get("speaker"), row.get("expected_speaker")):
                prefix = []
                for word in word_tokens(label):
                    if word not in safe_roles:
                        break
                    prefix.append(word)
                    role_targets["".join(prefix)].add(identity)
    for role, identities in role_targets.items():
        if len(identities) == 1:
            alias_to_identities[role].update(identities)

    members_by_cluster: dict[str, list[int]] = collections.defaultdict(list)
    prop_clusters: set[str] = set()
    prop_cluster_identity: dict[str, set[str]] = collections.defaultdict(set)
    for mention_index, entity in enumerate(entities):
        _start, _end, prop, ner_type, text = entity_fields(entity)
        if ner_type != "PER":
            continue
        cluster_value = baseline_assignments[mention_index]
        if cluster_value is None or cluster_value == -1:
            continue
        cluster = str(cluster_value)
        members_by_cluster[cluster].append(mention_index)
        if prop == "PROP":
            prop_clusters.add(cluster)
            for alias in entity_alias_keys(text):
                prop_cluster_identity[cluster].update(
                    alias_to_identities.get(alias, set())
                )

    identity_to_named_clusters: dict[str, set[str]] = collections.defaultdict(set)
    for cluster, identities in prop_cluster_identity.items():
        for identity in identities:
            identity_to_named_clusters[identity].add(cluster)

    quote_history: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for row in alignment:
        if row.get("reference_overlap_status") != "aligned":
            continue
        # A quote-speaker alignment only counts when its baseline pointer is
        # already inside this cluster; this remains an oracle diagnostic signal.
        cluster = row.get(speaker_cluster_key)
        if cluster not in (None, ""):
            quote_history[str(cluster)][str(row["reference_identity"])] += 1

    ordered_orphans = sorted(
        (
            cluster for cluster in members_by_cluster
            if cluster not in prop_clusters
        ),
        key=lambda cluster: min(members_by_cluster[cluster]),
    )
    rows = []
    next_unknown = 1
    next_ambiguous = 1
    missing_manual_targets = []
    for cluster in ordered_orphans:
        member_indices = members_by_cluster[cluster]
        alias_identities: set[str] = set()
        phrases = []
        for mention_index in member_indices:
            _start, _end, prop, ner_type, phrase = entity_fields(
                entities[mention_index]
            )
            if prop == "PRON":
                continue
            phrases.append(phrase)
            for alias in entity_alias_keys(phrase):
                alias_identities.update(alias_to_identities.get(alias, set()))

        observations = quote_history.get(cluster, collections.Counter())
        observation_total = sum(observations.values())
        history_identities = set(observations)
        suggested_identity = None
        target_cluster = None
        link_method = None
        status = None

        manual_target = manual_links.get(cluster)
        if manual_target is not None:
            target_identities = prop_cluster_identity.get(manual_target, set())
            if manual_target in prop_clusters and len(target_identities) == 1:
                target_cluster = manual_target
                link_method = "manual_reviewed_orphan_to_PROP_PER_cluster"
                status = "linked"
                suggested_identity = next(iter(target_identities))
            else:
                missing_manual_targets.append({
                    "orphan_coref_id": cluster,
                    "requested_named_coref_id": manual_target,
                    "reason": (
                        "target_cluster_does_not_have_one_unambiguous_PROP_PER_identity"
                    ),
                    "target_identity_candidates": sorted(target_identities),
                })

        if status is None and len(alias_identities) == 1:
            suggested_identity = next(iter(alias_identities))
            targets = identity_to_named_clusters.get(suggested_identity, set())
            if len(targets) == 1:
                target_cluster = next(iter(targets))
                link_method = "unique_member_name_or_role_alias"
                status = "linked"
            elif len(targets) > 1:
                status = "ambiguous_named_target_clusters"

        if status is None and not alias_identities and observation_total:
            ordered = observations.most_common()
            top_identity, top_count = ordered[0]
            tied = len(ordered) > 1 and ordered[1][1] == top_count
            purity = top_count / observation_total
            if (
                not tied
                and observation_total >= min_quote_observations
                and purity >= min_quote_purity
            ):
                targets = identity_to_named_clusters.get(top_identity, set())
                if len(targets) == 1:
                    suggested_identity = top_identity
                    target_cluster = next(iter(targets))
                    link_method = "repeated_reference_linked_speaker_history"
                    status = "linked"
                elif len(targets) > 1:
                    status = "ambiguous_named_target_clusters"
            elif len(history_identities) > 1 or tied:
                status = "ambiguous_mixed_speaker_history"
            else:
                suggested_identity = top_identity
                status = "unconfirmed_single_or_low_purity_speaker_history"

        if status is None and alias_identities:
            status = (
                "ambiguous_member_aliases"
                if len(alias_identities) > 1 else "named_identity_without_PROP_cluster"
            )

        if status == "linked":
            assigned_identity = f"coref:{target_cluster}"
        elif status and status.startswith("ambiguous_"):
            assigned_identity = f"AMBIGUOUS_{next_ambiguous}"
            next_ambiguous += 1
        elif status == "named_identity_without_PROP_cluster" and len(alias_identities) == 1:
            assigned_identity = f"named:{next(iter(alias_identities))}"
        elif status == "unconfirmed_single_or_low_purity_speaker_history":
            # A weak quote-history hint is not enough to merge the orphan with
            # a named cluster. Retain a distinct UNKNOWN identity and preserve
            # the suggestion only as audit metadata.
            assigned_identity = f"UNKNOWN_{next_unknown}"
            next_unknown += 1
        else:
            # Each genuinely unlinked orphan gets its own UNKNOWN label; there
            # is deliberately no shared catch-all unknown character.
            assigned_identity = f"UNKNOWN_{next_unknown}"
            next_unknown += 1

        rows.append({
            "orphan_coref_id": cluster,
            "assigned_identity": assigned_identity,
            "status": status or "unresolved_no_named_link",
            "link_method": link_method or "",
            "target_named_coref_id": target_cluster or "",
            "suggested_reference_identity": suggested_identity or (
                next(iter(alias_identities))
                if len(alias_identities) == 1 else ""
            ),
            "member_count": len(member_indices),
            "member_mention_indices": member_indices,
            "member_phrases": sorted(set(str(value) for value in phrases)),
            "reference_speaker_observation_count": observation_total,
            "reference_speaker_observations": dict(observations),
            "manual_link_requested": manual_target or "",
        })

    manual_mention_overrides = []
    manual_mention_override_errors = []
    for raw_index, identity in (manual_mention_identity_map or {}).items():
        try:
            mention_index = int(raw_index)
        except (TypeError, ValueError):
            manual_mention_override_errors.append({
                "mention_index": str(raw_index),
                "identity": str(identity),
                "reason": "invalid_mention_index",
            })
            continue
        if not 0 <= mention_index < len(entities):
            manual_mention_override_errors.append({
                "mention_index": mention_index,
                "identity": str(identity),
                "reason": "mention_index_out_of_range",
            })
            continue
        source_cluster = baseline_assignments[mention_index]
        target_clusters = identity_to_named_clusters.get(str(identity), set())
        if len(target_clusters) == 1:
            manual_mention_overrides.append({
                "mention_index": mention_index,
                "source_coref_id": str(source_cluster),
                "target_named_coref_id": next(iter(target_clusters)),
                "reference_identity": str(identity),
                "method": "manual_occurrence_level_identity_adjudication",
            })
        else:
            manual_mention_override_errors.append({
                "mention_index": mention_index,
                "source_coref_id": str(source_cluster),
                "identity": str(identity),
                "target_named_coref_candidates": sorted(target_clusters),
                "reason": (
                    "no_unique_PROP_PER_cluster_for_manual_identity"
                    if not target_clusters else "multiple_PROP_PER_clusters_for_manual_identity"
                ),
            })

    present_orphan_ids = set(ordered_orphans)
    unmatched_manual_links = [
        {
            "orphan_coref_id": str(orphan_id),
            "requested_named_coref_id": str(named_id),
            "reason": "orphan_coref_id_not_present_or_has_PROP_PER_member",
        }
        for orphan_id, named_id in manual_links.items()
        if str(orphan_id) not in present_orphan_ids
    ]

    return {
        "manual_mention_overrides": manual_mention_overrides,
        "manual_mention_override_errors": manual_mention_override_errors,
        "unmatched_manual_links": unmatched_manual_links,
        "methodology": (
            "This is a sidecar identity reconciliation audit. First, every "
            "baseline PER cluster containing no PROP_PER is checked for a unique "
            "member name/role alias to an existing PROP_PER identity; repeated "
            "reference-linked speaker history is a secondary oracle-only link "
            "signal; explicit manual links are supported for reviewed fragments. "
            "Only after no unique named cluster can be linked is a distinct "
            "UNKNOWN_n assigned. Mixed or conflicted clusters are marked "
            "AMBIGUOUS_n rather than falsely treated as one unknown character. "
            "The source BookNLP COREF IDs are not modified."
        ),
        "prop_per_cluster_count": len(prop_clusters),
        "orphan_cluster_count": len(ordered_orphans),
        "linked_orphan_cluster_count": sum(
            row["status"] == "linked" for row in rows
        ),
        "unknown_identity_count": sum(
            row["assigned_identity"].startswith("UNKNOWN_") for row in rows
        ),
        "unresolved_named_candidate_count": sum(
            row["status"] == "unconfirmed_single_or_low_purity_speaker_history"
            for row in rows
        ),
        "known_name_without_prop_anchor_count": sum(
            row["assigned_identity"].startswith("named:") for row in rows
        ),
        "ambiguous_cluster_count": sum(
            row["assigned_identity"].startswith("AMBIGUOUS_") for row in rows
        ),
        "manual_links": manual_links,
        "missing_manual_targets": missing_manual_targets,
        "min_quote_observations": min_quote_observations,
        "min_quote_purity": min_quote_purity,
        "clusters": rows,
    }


DEFAULT_CASE_QUOTES = (
    "1,3,7,9,11,13,23,27,54,79,80,81,82,83,84,95,96,1000"
)


def parse_quote_indices(value: str) -> set[int]:
    """Parse comma-separated zero-based quote indices; an empty value disables cases."""
    indices: set[int] = set()
    for item in str(value or "").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            index = int(item)
        except ValueError as exc:
            raise ValueError(f"Invalid quote index {item!r}") from exc
        if index < 0:
            raise ValueError("Quote indices must be non-negative")
        indices.add(index)
    return indices


def _token_audit_dict(token: Any) -> dict[str, Any]:
    return {
        "token_id": int(getattr(token, "token_id", -1)),
        "text": str(getattr(token, "text", "")),
        "lemma": str(getattr(token, "lemma", "")),
        "pos": str(getattr(token, "pos", "")),
        "fine_pos": str(getattr(token, "fine_pos", "")),
        "deprel": str(getattr(token, "deprel", "")),
        "dephead": int(getattr(token, "dephead", -1)),
        "sentence_id": int(getattr(token, "sentence_id", -1)),
        "paragraph_id": int(getattr(token, "paragraph_id", -1)),
        "in_quote": bool(getattr(token, "inQuote", False)),
    }


def write_case_candidate_audit(
    path: Path,
    score_audit: list[dict[str, Any]],
    entities: list[tuple[Any, ...]],
    quotes: list[tuple[int, int]],
    tokens: list[Any],
    alignment: list[dict[str, Any]],
    baseline_mentions: list[int | None],
    baseline_assignments: list[Any],
    selective_mentions: list[int | None],
    selective_assignments: list[Any],
    manual_mention_identity_map: dict[str, str] | None = None,
    manual_cluster_links: dict[str, str] | None = None,
    manual_force_oracle_quotes: set[int] | None = None,
) -> int:
    """Write every ModernQA candidate/logit and all available context tokens for selected cases."""
    alignment_by_quote = {
        int(row["quote_index"]): row for row in alignment
    }
    rows_written = 0
    with path.open("w", encoding="utf-8") as out:
        for record in sorted(
            score_audit,
            key=lambda item: (
                int(item.get("quote_index", -1)),
                int(item.get("context_graph_index", -1)),
            ),
        ):
            quote_index = int(record["quote_index"])
            if not 0 <= quote_index < len(quotes):
                continue
            q_start, q_end = map(int, quotes[quote_index])
            quote_text = " ".join(
                str(getattr(token, "text", ""))
                for token in tokens[q_start:q_end + 1]
            )
            context_start = record.get("context_start_token")
            context_end = record.get("context_end_token")
            if context_start is None or context_end is None:
                candidate_spans = [
                    entity_fields(entities[int(index)])[:2]
                    for index in record.get("candidate_entity_indices", [])
                    if index is not None and 0 <= int(index) < len(entities)
                ]
                all_starts = [q_start] + [span[0] for span in candidate_spans]
                all_ends = [q_end] + [span[1] for span in candidate_spans]
                context_start = min(all_starts)
                context_end = max(all_ends)
            context_start = max(0, int(context_start))
            context_end = min(len(tokens) - 1, int(context_end))
            context_tokens = [
                _token_audit_dict(token)
                for token in tokens[context_start:context_end + 1]
            ]

            candidate_indices = record.get("candidate_entity_indices", [])
            model_logits = record.get("model_candidate_logits", [])
            ranked_logits = record.get("candidate_logits", [])
            features = record.get("candidate_features", [])
            candidates = []
            for local_index, entity_index in enumerate(candidate_indices):
                if entity_index is None or not 0 <= int(entity_index) < len(entities):
                    continue
                entity_index = int(entity_index)
                start, end, prop, ner_type, phrase = entity_fields(
                    entities[entity_index]
                )
                feature = (
                    dict(features[local_index])
                    if local_index < len(features) else {}
                )
                candidates.append({
                    "entity_index": entity_index,
                    "start_token": start,
                    "end_token": end,
                    "prop": prop,
                    "category": ner_type,
                    "text": phrase,
                    "distance_from_quote_end": (
                        start - q_end if start > q_end
                        else end - q_start if end < q_start
                        else 0
                    ),
                    "is_inside_quote": bool(
                        start <= q_end and end >= q_start
                    ),
                    "model_logit": (
                        float(model_logits[local_index])
                        if local_index < len(model_logits) else None
                    ),
                    "ranked_logit": (
                        float(ranked_logits[local_index])
                        if local_index < len(ranked_logits) else None
                    ),
                    "context_features": feature,
                    "baseline_coref": (
                        baseline_assignments[entity_index]
                        if entity_index < len(baseline_assignments) else None
                    ),
                    "selective_coref": (
                        selective_assignments[entity_index]
                        if entity_index < len(selective_assignments) else None
                    ),
                    "manual_reference_identity": (
                        (manual_mention_identity_map or {}).get(str(entity_index), "")
                    ),
                    "manual_orphan_target_coref": (
                        (manual_cluster_links or {}).get(
                            str(
                                baseline_assignments[entity_index]
                                if entity_index < len(baseline_assignments) else ""
                            ),
                            "",
                        )
                    ),
                })
            candidates.sort(
                key=lambda item: (
                    item["ranked_logit"] is not None,
                    item["ranked_logit"] if item["ranked_logit"] is not None else -1e30,
                ),
                reverse=True,
            )
            for rank, candidate in enumerate(candidates, start=1):
                candidate["rank_by_record_logit"] = rank

            alignment_row = alignment_by_quote.get(quote_index, {})
            baseline_mention = (
                baseline_mentions[quote_index]
                if quote_index < len(baseline_mentions) else None
            )
            selective_mention = (
                selective_mentions[quote_index]
                if quote_index < len(selective_mentions) else None
            )

            row = {
                "schema_version": 1,
                "quote_index": quote_index,
                "quote_start_token": q_start,
                "quote_end_token": q_end,
                "quote_text": quote_text,
                "context_graph_index": int(record["context_graph_index"]),
                "context_node_id": record.get("context_node_id"),
                "context_start_token": context_start,
                "context_end_token": context_end,
                "context_tokens": context_tokens,
                "context_text": " ".join(
                    item["text"] for item in context_tokens
                ),
                "candidate_count": len(candidate_indices),
                "ranking_mode": (
                    candidates[0]["context_features"].get("ranking_mode")
                    if candidates else "model"
                ),
                "baseline_selected_entity_index": baseline_mention,
                "baseline_selected_entity": (
                    entity_fields(entities[int(baseline_mention)])[4]
                    if baseline_mention is not None
                    and 0 <= int(baseline_mention) < len(entities) else None
                ),
                "baseline_selected_coref": (
                    _speaker_for_quote(
                        quote_index, baseline_mentions, baseline_assignments
                    )
                ),
                "selective_oracle_entity_index": selective_mention,
                "selective_oracle_entity": (
                    entity_fields(entities[int(selective_mention)])[4]
                    if selective_mention is not None
                    and 0 <= int(selective_mention) < len(entities) else None
                ),
                "selective_oracle_coref": (
                    _speaker_for_quote(
                        quote_index, selective_mentions, selective_assignments
                    )
                ),
                "reference_alignment": alignment_row,
                "manual_case_adjudication": {
                    "entity_identity_by_index": manual_mention_identity_map or {},
                    "force_oracle_quote": quote_index in (
                        manual_force_oracle_quotes or set()
                    ),
                },
                "candidates": candidates,
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows_written += 1
    return rows_written


def write_case_replay_bundle(
    path: Path,
    *,
    case_quote_indices: set[int],
    score_audit: list[dict[str, Any]],
    embedding_audit: list[dict[str, Any]],
    entities: list[tuple[Any, ...]],
    quotes: list[tuple[int, int]],
    tokens: list[Any],
    reference_rows: list[dict[str, Any]],
    alignment: list[dict[str, Any]],
    baseline_mentions: list[int | None],
    baseline_assignments: list[Any],
    selective_mentions: list[int | None],
    selective_assignments: list[Any],
    projection_state: dict[str, Any],
    ranking_mode: str,
    manual_mention_identity_map: dict[str, str] | None = None,
    manual_cluster_links: dict[str, str] | None = None,
) -> None:
    """Persist CPU-only representations and the trained ranking head for deterministic replays."""
    import torch

    selected_scores = [
        dict(row) for row in score_audit
        if int(row.get("quote_index", -1)) in case_quote_indices
    ]
    selected_embeddings = []
    for record in embedding_audit:
        quote_ids = list(record.get("quote_indices", []))
        if not any(index in case_quote_indices for index in quote_ids):
            continue
        positions = [
            position for position, quote_id in enumerate(quote_ids)
            if quote_id in case_quote_indices
        ]
        clone = dict(record)
        clone["quote_indices"] = [quote_ids[position] for position in positions]
        quote_embeddings = record["quote_embeddings"]
        clone["quote_embeddings"] = quote_embeddings[positions].detach().cpu()
        clone["mention_embeddings"] = record["mention_embeddings"].detach().cpu()
        selected_embeddings.append(clone)

    payload = {
        "schema_version": 1,
        "description": (
            "Per-case ModernQA quote/mention contextual representations, all "
            "candidate logits/features, context spans, and trained projection head. "
            "Replay changes candidate eligibility and recomputes the scoring head; "
            "it does not rerun the ModernBERT encoder."
        ),
        "case_quote_indices": sorted(case_quote_indices),
        "entities": [list(entity) for entity in entities],
        "quotes": [list(quote) for quote in quotes],
        "tokens": [_token_audit_dict(token) for token in tokens],
        "reference_rows": reference_rows,
        "alignment": alignment,
        "baseline_mentions": list(baseline_mentions),
        "baseline_assignments": list(baseline_assignments),
        "selective_mentions": list(selective_mentions),
        "selective_assignments": list(selective_assignments),
        "ranking_mode": ranking_mode,
        "manual_mention_identity_map": {
            str(key): str(value)
            for key, value in (manual_mention_identity_map or {}).items()
        },
        "manual_cluster_links": {
            str(key): str(value)
            for key, value in (manual_cluster_links or {}).items()
        },
        "candidate_score_audit": selected_scores,
        "candidate_embedding_audit": selected_embeddings,
        "projection_state_dict": {
            key: value.detach().cpu()
            for key, value in projection_state.items()
        },
    }
    torch.save(payload, path)


def _install_coref_hook(
    nlp: Any,
    reference_csv: Path,
    threshold_grid: list[tuple[float, float]] | None = None,
    character_identity_experiments: bool = False,
    character_local_radius: int = 200,
    reporting_verbs: list[str] | None = None,
    narrator_name: str | None = None,
    case_quote_indices: set[int] | None = None,
    selective_min_cluster_purity: float = 0.95,
    selective_min_cluster_observations: int = 2,
    manual_orphan_cluster_links: dict[str, str] | None = None,
    manual_mention_identity_map: dict[str, str] | None = None,
    manual_force_oracle_quotes: set[int] | None = None,
) -> dict[str, Any]:
    original_tag = nlp.litbank_coref.tag
    captured: dict[str, Any] = {}

    def wrapped_tag(tokens, entities, refs, genders, predicted_mentions, quotes):
        if captured:
            raise RuntimeError("Unexpected second call to the coreference hook")
        raw_entities = copy.deepcopy(entities)
        raw_refs = copy.deepcopy(refs)
        raw_genders = copy.deepcopy(genders)
        baseline_mentions = list(predicted_mentions)
        baseline_assignments = original_tag(
            tokens, entities, refs, genders, baseline_mentions, quotes
        )

        reference_rows = load_reference(reference_csv)
        known_reference_identities = {
            str(row["identity"]) for row in reference_rows
        }
        invalid_manual_identities = sorted(
            set(manual_mention_identity_map.values()) - known_reference_identities
        )
        if invalid_manual_identities:
            raise ValueError(
                "Manual entity identity map refers to identities absent from "
                f"the reference CSV: {invalid_manual_identities}"
            )
        invalid_manual_mentions = []
        for index in manual_mention_identity_map:
            try:
                numeric_index = int(index)
            except (TypeError, ValueError):
                invalid_manual_mentions.append(index)
                continue
            if numeric_index < 0 or numeric_index >= len(raw_entities):
                invalid_manual_mentions.append(index)
        invalid_manual_mentions = sorted(
            invalid_manual_mentions, key=lambda value: str(value)
        )
        if invalid_manual_mentions:
            raise ValueError(
                "Manual entity identity map contains out-of-range mention indices: "
                f"{invalid_manual_mentions}"
            )
        invalid_manual_quotes = sorted(
            index for index in manual_force_oracle_quotes if index >= len(quotes)
        )
        if invalid_manual_quotes:
            raise ValueError(
                "Manual force-oracle quote indices are out of range: "
                f"{invalid_manual_quotes}"
            )
        oracle_mentions, alignment, alignment_summary = build_oracle_speaker_map(
            tokens, raw_entities, quotes, reference_rows, baseline_mentions
        )
        oracle_entities = copy.deepcopy(raw_entities)
        oracle_refs = copy.deepcopy(raw_refs)
        oracle_genders_input = copy.deepcopy(raw_genders)
        oracle_assignments = original_tag(
            tokens, oracle_entities, oracle_refs, oracle_genders_input,
            oracle_mentions, quotes
        )

        from booknlp.english.gender_inference_model_1 import GenderEM
        gender_model = GenderEM(
            tokens=tokens,
            entities=oracle_entities,
            refs=oracle_refs,
            genders=nlp.gender_cats,
            hyperparameterFile=nlp.gender_hyperparameterFile,
        )
        oracle_genders = gender_model.update_gender_from_coref(
            copy.deepcopy(raw_genders), oracle_entities, oracle_assignments
        )

        selective_mentions, selective_alignment, selective_summary = (
            build_selective_oracle_speaker_map(
                tokens,
                raw_entities,
                quotes,
                reference_rows,
                baseline_mentions,
                baseline_assignments,
                min_cluster_purity=selective_min_cluster_purity,
                min_cluster_observations=selective_min_cluster_observations,
                manual_cluster_links=manual_orphan_cluster_links,
                manual_mention_identity_map=manual_mention_identity_map,
                manual_force_oracle_quotes=manual_force_oracle_quotes,
                precomputed_oracle_result=(
                    oracle_mentions, alignment, alignment_summary
                ),
            )
        )
        selective_entities = copy.deepcopy(raw_entities)
        selective_refs = copy.deepcopy(raw_refs)
        selective_genders_input = copy.deepcopy(raw_genders)
        selective_assignments = original_tag(
            tokens, selective_entities, selective_refs, selective_genders_input,
            selective_mentions, quotes
        )
        for alignment_row in selective_alignment:
            quote_index = int(alignment_row["quote_index"])
            alignment_row["selective_speaker_cluster"] = _speaker_for_quote(
                quote_index, selective_mentions, selective_assignments
            )
        selective_gender_model = GenderEM(
            tokens=tokens,
            entities=selective_entities,
            refs=selective_refs,
            genders=nlp.gender_cats,
            hyperparameterFile=nlp.gender_hyperparameterFile,
        )
        selective_genders = selective_gender_model.update_gender_from_coref(
            copy.deepcopy(raw_genders), selective_entities, selective_assignments
        )

        metrics = calculate_metrics(
            raw_entities, quotes, alignment, baseline_mentions, oracle_mentions,
            baseline_assignments, oracle_assignments
        )
        selective_metrics = calculate_metrics(
            raw_entities, quotes, selective_alignment, baseline_mentions,
            selective_mentions, baseline_assignments, selective_assignments
        )

        identity_variant_outputs = {}
        identity_registry_audit = None
        neutral_identity_assignments = None
        if character_identity_experiments:
            from booknlp.english.character_identity import (
                build_character_identity_registry,
                build_global_character_anchor_scores,
                run_character_identity_variant,
                apply_conservative_vocative_turn_state,
            )

            score_audit = getattr(
                nlp.quote_attrib, "last_candidate_score_audit", None
            )
            if not score_audit:
                raise RuntimeError(
                    "Character identity experiments were enabled, but ModernQA "
                    "did not capture candidate scores. Check "
                    "modern_qa_capture_candidate_scores."
                )

            # Build identities with no predicted speaker pointer. This avoids
            # using the same quote's first-person speaker link as evidence for
            # the identity that will be used to re-score that quote. Also skip
            # NameCoref's final identical-NOM-string merge: "the boss" in two
            # scenes must not become one character solely because the surface
            # phrase repeats; the neural coreference evidence must support it.
            identity_entities = copy.deepcopy(raw_entities)
            identity_refs = copy.deepcopy(raw_refs)
            identity_genders = copy.deepcopy(raw_genders)
            coref_model = nlp.litbank_coref.model
            previous_pronominal_only = coref_model.pronominalCorefOnly
            coref_model.pronominalCorefOnly = False
            try:
                neutral_identity_assignments = original_tag(
                    tokens,
                    identity_entities,
                    identity_refs,
                    identity_genders,
                    [None] * len(quotes),
                    quotes,
                    cluster_identical_nominals=False,
                )
            finally:
                coref_model.pronominalCorefOnly = previous_pronominal_only

            neutral_registry = build_character_identity_registry(
                raw_entities, neutral_identity_assignments, tokens, quotes,
                name_assignments=raw_refs,
                narrator_name=narrator_name,
            )
            identity_registry_audit = neutral_registry.to_audit_dict()

            embedding_audit = getattr(
                nlp.quote_attrib, "last_candidate_embedding_audit", None
            )
            if not embedding_audit:
                raise RuntimeError(
                    "Character identity experiments were enabled, but quote/mention "
                    "embeddings were not captured. Check ModernQA candidate embedding capture."
                )
            import torch

            identity_scorer_model = nlp.quote_attrib.model
            identity_scorer_device = next(
                identity_scorer_model.proj.parameters()
            ).device

            def score_identity_pairs(quote_vectors, anchor_vectors):
                if not quote_vectors:
                    return []
                quote_batch = torch.stack([
                    vector.detach().float().cpu()
                    if torch.is_tensor(vector) else torch.as_tensor(vector).float()
                    for vector in quote_vectors
                ]).to(identity_scorer_device)
                anchor_batch = torch.stack([
                    vector.detach().float().cpu()
                    if torch.is_tensor(vector) else torch.as_tensor(vector).float()
                    for vector in anchor_vectors
                ]).to(identity_scorer_device)
                with torch.no_grad():
                    pair_features = torch.cat(
                        (quote_batch, anchor_batch), dim=-1
                    )
                    values = identity_scorer_model.proj(pair_features).squeeze(-1)
                return values.detach().float().cpu().tolist()

            global_anchor_scores = build_global_character_anchor_scores(
                neutral_registry,
                embedding_audit,
                score_identity_pairs,
            )
            identity_embedding_stats = {
                "embedding_context_count": len(embedding_audit),
                "quote_embedding_count": sum(
                    len(record.get("quote_indices", []))
                    for record in embedding_audit
                ),
                "mention_embedding_count": sum(
                    len(record.get("mention_indices", []))
                    for record in embedding_audit
                ),
                "quote_context_anchor_score_count": sum(
                    len(identity_rows)
                    for context_rows in global_anchor_scores.values()
                    for identity_rows in context_rows.values()
                ),
                "quote_context_count_with_global_anchor_scores": sum(
                    len(context_rows) for context_rows in global_anchor_scores.values()
                ),
            }

            for policy in ("strict_exclusion", "downweighted"):
                for tier in ("A", "A+B"):
                    variant = run_character_identity_variant(
                        raw_entities,
                        neutral_identity_assignments,
                        tokens,
                        quotes,
                        score_audit,
                        policy,
                        tier,
                        local_radius=character_local_radius,
                        global_anchor_scores=global_anchor_scores,
                        ranking_mode=nlp.quote_attrib.speaker_ranking_mode,
                        reporting_verbs=(
                            set(reporting_verbs) if reporting_verbs else None
                        ),
                        name_assignments=raw_refs,
                        narrator_name=narrator_name,
                    )
                    variant_mentions, turn_state_audit = (
                        apply_conservative_vocative_turn_state(
                            variant["predictions"],
                            raw_entities,
                            tokens,
                            quotes,
                            variant["registry"],
                            variant["quote_audits"],
                        )
                    )

                    for event in turn_state_audit:
                        if not event.get("applied"):
                            continue
                        qrow = variant["quote_audits"][event["quote_index"]]
                        qrow.update({
                            "selected_entity_index": event[
                                "selected_canonical_mention_index"
                            ],
                            "selected_identity_id": event[
                                "inferred_addressee_identity_id"
                            ],
                            "selected_identity_label": event[
                                "inferred_addressee_label"
                            ],
                            "selection_reason": event["reason"],
                            "turn_state_inferred": True,
                            "turn_state_evidence": event,
                            "abstained": False,
                        })
                    for qrow in variant["quote_audits"]:
                        qrow.setdefault("turn_state_inferred", False)

                    trial_entities = copy.deepcopy(raw_entities)
                    # Preserve the speaker-neutral character links in the
                    # exported variant. Clear only quoted first-person
                    # pronouns so LitBankCoref's existing hard speaker link
                    # can attach them to this variant's selected identity.
                    trial_refs = copy.deepcopy(neutral_identity_assignments)
                    first_person = {"i", "me", "my", "mine", "myself"}
                    for entity_index, (start, end, category, text) in enumerate(
                        raw_entities
                    ):
                        parts = str(category).split("_", 1)
                        prop = parts[0] if len(parts) == 2 else ""
                        ner_type = parts[-1]
                        if (
                            prop == "PRON"
                            and ner_type == "PER"
                            and str(text).strip().casefold() in first_person
                            and tokens[int(start)].inQuote
                            and tokens[int(end)].inQuote
                        ):
                            trial_refs[entity_index] = -1
                    trial_genders = copy.deepcopy(raw_genders)
                    trial_assignments = original_tag(
                        tokens,
                        trial_entities,
                        trial_refs,
                        trial_genders,
                        variant_mentions,
                        quotes,
                        cluster_identical_nominals=False,
                    )
                    trial_metrics = calculate_metrics(
                        raw_entities,
                        quotes,
                        alignment,
                        baseline_mentions,
                        variant_mentions,
                        baseline_assignments,
                        trial_assignments,
                    )

                    from booknlp.english.gender_inference_model_1 import GenderEM
                    trial_gender_model = GenderEM(
                        tokens=tokens,
                        entities=trial_entities,
                        refs=trial_refs,
                        genders=nlp.gender_cats,
                        hyperparameterFile=nlp.gender_hyperparameterFile,
                    )
                    trial_final_genders = trial_gender_model.update_gender_from_coref(
                        copy.deepcopy(raw_genders),
                        trial_entities,
                        trial_assignments,
                    )

                    candidate_recall = evaluate_character_candidate_recall(
                        reference_rows,
                        alignment,
                        raw_entities,
                        variant["registry"],
                        variant["candidate_audits"],
                        variant["quote_audits"],
                    )
                    recall_by_quote = {
                        int(row["quote_index"]): row
                        for row in candidate_recall["quotes"]
                    }
                    for quote_row in variant["quote_audits"]:
                        recall_row = recall_by_quote.get(int(quote_row["quote_index"]))
                        if recall_row is not None:
                            quote_row.update(recall_row)
                    # Candidate-level audits are used transiently for recall
                    # evaluation only. Do not retain them: serializing every
                    # quote/context/identity pair produced a multi-tens-of-GB file.
                    variant["candidate_audits"].clear()

                    variant_key = f"{policy}_{tier.replace('+', '_plus_')}"
                    identity_variant_outputs[variant_key] = {
                        "policy": policy,
                        "tier": tier,
                        "speaker_mentions": list(variant_mentions),
                        "assignments": list(trial_assignments),
                        "genders": trial_final_genders,
                        "metrics": trial_metrics,
                        "quote_audits": variant["quote_audits"],
                        "turn_state_audit": turn_state_audit,
                        "candidate_recall": candidate_recall,
                    }

        # Evaluate many confidence policies using this single ModernBERT pass.
        # Re-run only LitBankCoref over independent deep copies for each pair.
        threshold_grid_rows = []
        diagnostics = getattr(nlp.quote_attrib, "last_attribution_diagnostics", [])
        if threshold_grid:
            if len(diagnostics) != len(quotes):
                raise RuntimeError(
                    "Threshold grid requires one ModernBERT diagnostic per quote; "
                    f"got {len(diagnostics)} diagnostics for {len(quotes)} quotes."
                )
            for min_probability, min_margin in threshold_grid:
                trial_mentions = []
                accepted_count = 0
                for quote_index, diagnostic in enumerate(diagnostics):
                    candidate = diagnostic.get("top_candidate_entity_index")
                    probability = diagnostic.get("top_probability")
                    margin = diagnostic.get("probability_margin")
                    accepted = (
                        candidate is not None
                        and probability is not None
                        and margin is not None
                        and float(probability) >= min_probability
                        and float(margin) >= min_margin
                    )
                    if accepted:
                        trial_mentions.append(int(candidate))
                        accepted_count += 1
                    else:
                        trial_mentions.append(None)

                trial_entities = copy.deepcopy(raw_entities)
                trial_refs = copy.deepcopy(raw_refs)
                trial_genders = copy.deepcopy(raw_genders)
                trial_assignments = original_tag(
                    tokens, trial_entities, trial_refs, trial_genders,
                    trial_mentions, quotes
                )
                trial_metrics = calculate_metrics(
                    raw_entities, quotes, alignment, baseline_mentions,
                    trial_mentions, baseline_assignments, trial_assignments
                )
                quote_metric = trial_metrics["quote_speaker_coreference"]["all_aligned"]
                fp_metric = trial_metrics["first_person_pronouns_inside_aligned_quotes"]
                threshold_grid_rows.append({
                    "min_speaker_probability": min_probability,
                    "min_speaker_margin": min_margin,
                    "accepted_pointers": accepted_count,
                    "abstained_pointers": len(quotes) - accepted_count,
                    "pointer_coverage": accepted_count / max(1, len(quotes)),
                    "aligned_quote_count": quote_metric["baseline"]["n"],
                    "quote_speaker_baseline_f1": quote_metric["baseline"]["f1"],
                    "quote_speaker_thresholded_f1": quote_metric["oracle"]["f1"],
                    "quote_speaker_delta_f1": quote_metric["oracle"]["f1"] - quote_metric["baseline"]["f1"],
                    "first_person_count": fp_metric["baseline"]["n"],
                    "first_person_baseline_f1": fp_metric["baseline"]["f1"],
                    "first_person_thresholded_f1": fp_metric["oracle"]["f1"],
                    "first_person_delta_f1": fp_metric["oracle"]["f1"] - fp_metric["baseline"]["f1"],
                })
        captured.update({
            "tokens": tokens,
            "entities": raw_entities,
            "raw_refs": raw_refs,
            "raw_genders": raw_genders,
            "quotes": list(quotes),
            "baseline_mentions": baseline_mentions,
            "oracle_mentions": oracle_mentions,
            "baseline_assignments": list(baseline_assignments),
            "oracle_assignments": list(oracle_assignments),
            "oracle_genders": oracle_genders,
            "selective_mentions": selective_mentions,
            "selective_assignments": list(selective_assignments),
            "selective_genders": selective_genders,
            "selective_alignment": selective_alignment,
            "selective_summary": selective_summary,
            "selective_metrics": selective_metrics,
            "alignment": alignment,
            "alignment_summary": alignment_summary,
            "metrics": metrics,
            "case_candidate_score_audit": [
                dict(row) for row in (
                    getattr(nlp.quote_attrib, "last_candidate_score_audit", []) or []
                )
                if case_quote_indices is None
                or int(row.get("quote_index", -1)) in case_quote_indices
            ],
            "case_candidate_embedding_audit": [
                dict(record) for record in (
                    getattr(nlp.quote_attrib, "last_candidate_embedding_audit", []) or []
                )
                if case_quote_indices is None
                or any(
                    index in case_quote_indices
                    for index in record.get("quote_indices", [])
                )
            ],
            "case_audit_quote_indices": sorted(case_quote_indices or []),
            "threshold_grid": threshold_grid_rows,
            "character_identity_variants": identity_variant_outputs,
            "character_identity_registry": identity_registry_audit,
            "neutral_identity_assignments": (
                list(neutral_identity_assignments)
                if neutral_identity_assignments is not None else None
            ),
            "identity_embedding_stats": (
                identity_embedding_stats
                if character_identity_experiments else None
            ),
        })
        return baseline_assignments

    # Functions assigned to an instance attribute are not descriptor-bound.
    nlp.litbank_coref.tag = wrapped_tag
    return captured


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--book-id", default="Book")
    parser.add_argument("--model", choices=["big", "small"], default="big")
    parser.add_argument("--model-path", type=Path, default=Path.home() / "booknlp_models")
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument("--direct-qa", action="store_true")
    parser.add_argument(
        "--min-speaker-probability",
        type=float,
        default=0.0,
        help="Minimum top-candidate softmax probability; 0 disables this gate.",
    )
    parser.add_argument(
        "--min-speaker-margin",
        type=float,
        default=0.0,
        help="Minimum top1-vs-top2 probability margin; 0 disables this gate.",
    )
    parser.add_argument(
        "--no-anchor-context-tokens",
        type=int,
        default=250,
        help="Token radius for nearby non-pronominal PER mentions in the no-anchor audit.",
    )
    parser.add_argument(
        "--speaker-ranking-mode",
        choices=["model", "dialogue_context"],
        default="model",
        help="Use original ModernBERT logits or opt-in dialogue-context reranking.",
    )
    parser.add_argument(
        "--threshold-grid",
        default="",
        help=(
            "Comma-separated min_probability:min_margin pairs, e.g. "
            "'0:0,0.25:0.05,0.40:0.10,0.55:0.20'. "
            "Runs all policies after one attribution pass."
        ),
    )
    parser.add_argument("--allow-non-pronominal-coref", action="store_true")
    parser.add_argument(
        "--character-identity-experiments",
        action="store_true",
        help=(
            "Run strict/downweighted × Tier A/A+B identity variants after one "
            "ModernBERT pass; performs a speaker-neutral coreference bootstrap "
            "and captures all mention logits."
        ),
    )
    parser.add_argument(
        "--character-local-radius",
        type=int,
        default=200,
        help="Token radius for Tier A local candidates (default: 200).",
    )
    parser.add_argument(
        "--narrator-name",
        default=None,
        help=(
            "Optional known narrator character name. It is used only to link "
            "the COREF 0 narrator cluster to one unique detected name identity; "
            "it is not read from the evaluation reference CSV."
        ),
    )
    parser.add_argument(
        "--reporting-verbs",
        default="",
        help=(
            "Optional comma-separated reporting predicate lemmas. Empty uses "
            "the package's default speech-verb inventory."
        ),
    )
    parser.add_argument(
        "--case-quotes",
        default=DEFAULT_CASE_QUOTES,
        help=(
            "Comma-separated zero-based quote indices for complete forensic "
            "candidate/embedding capture and model replay. Empty disables case capture."
        ),
    )
    parser.add_argument(
        "--selective-oracle-min-cluster-purity",
        type=float,
        default=0.95,
        help="Minimum reference-speaker mode purity to treat a baseline cluster as uniquely identified.",
    )
    parser.add_argument(
        "--selective-oracle-min-cluster-observations",
        type=int,
        default=2,
        help="Minimum aligned quote observations required for mode-based cluster identity.",
    )
    parser.add_argument(
        "--manual-orphan-cluster-links",
        default="",
        help=(
            "Optional comma-separated manually reviewed baseline_coref_id:named_coref_id "
            "links, e.g. '574:229' for the Vilyem chain in this baseline run."
        ),
    )
    parser.add_argument(
        "--manual-case-adjudications",
        type=Path,
        default=None,
        help=(
            "Optional JSON with entity_identity_by_index and force_oracle_quote_indices "
            "for manually adjudicated ambiguous baseline mentions."
        ),
    )
    args = parser.parse_args()

    threshold_grid = []
    if args.threshold_grid.strip():
        for item in args.threshold_grid.split(","):
            try:
                probability_text, margin_text = item.split(":", 1)
                probability, margin = float(probability_text), float(margin_text)
            except (ValueError, TypeError) as exc:
                parser.error(f"Invalid --threshold-grid item {item!r}; expected p:m")
            if not (0.0 <= probability <= 1.0 and 0.0 <= margin <= 1.0):
                parser.error("Threshold-grid values must both be between 0 and 1")
            pair = (probability, margin)
            if pair not in threshold_grid:
                threshold_grid.append(pair)
    if threshold_grid and (args.min_speaker_probability != 0.0 or args.min_speaker_margin != 0.0):
        parser.error(
            "--threshold-grid performs its own sweep; leave --min-speaker-probability "
            "and --min-speaker-margin at their defaults (0.0)."
        )

    reporting_verbs = sorted({
        item.strip().casefold()
        for item in args.reporting_verbs.split(",")
        if item.strip()
    })
    try:
        case_quote_indices = parse_quote_indices(args.case_quotes)
        manual_orphan_links = parse_manual_cluster_links(
            args.manual_orphan_cluster_links
        )
    except ValueError as exc:
        parser.error(str(exc))
    manual_mention_identity_map: dict[str, str] = {}
    manual_force_oracle_quotes: set[int] = set()
    if args.manual_case_adjudications is not None:
        adjudication_path = args.manual_case_adjudications.expanduser().resolve()
        if not adjudication_path.is_file():
            parser.error(f"Manual adjudication file does not exist: {adjudication_path}")
        adjudications = json.loads(adjudication_path.read_text(encoding="utf-8"))
        manual_mention_identity_map = {
            str(key): str(value)
            for key, value in adjudications.get("entity_identity_by_index", {}).items()
        }
        try:
            manual_force_oracle_quotes = {
                int(value) for value in adjudications.get("force_oracle_quote_indices", [])
            }
        except (TypeError, ValueError) as exc:
            parser.error(f"Invalid force_oracle_quote_indices: {exc}")
        if any(index < 0 for index in manual_force_oracle_quotes):
            parser.error("Manual forced quote indices must be non-negative")
    if not 0.0 <= args.selective_oracle_min_cluster_purity <= 1.0:
        parser.error("--selective-oracle-min-cluster-purity must be between 0 and 1")
    if args.selective_oracle_min_cluster_observations < 1:
        parser.error("--selective-oracle-min-cluster-observations must be at least 1")
    source = args.source.expanduser().resolve()
    reference_csv = args.reference_csv.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not source.is_file() or not reference_csv.is_file():
        raise FileNotFoundError("Source text or reference CSV does not exist")
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.no_anchor_context_tokens < 0:
        parser.error("--no-anchor-context-tokens must be non-negative")
    if args.character_local_radius < 0:
        parser.error("--character-local-radius must be non-negative")
    if args.narrator_name and not args.character_identity_experiments:
        parser.error("--narrator-name requires --character-identity-experiments")

    from booknlp.english.english_booknlp import EnglishBookNLP
    from booknlp.english.litbank_quote import QuoteTagger
    if not callable(getattr(QuoteTagger(), "repair_text", None)):
        raise RuntimeError(
            "PR #14 code is required: QuoteTagger.repair_text was not found. "
            "Checkout fix/generic-quote-extraction or run after PR #14 is merged."
        )

    model_params = {
        "pipeline": "entity,quote,coref",
        "model": args.model,
        "model_path": str(args.model_path.expanduser().resolve()),
        "spacy_model": args.spacy_model,
        "modern_qa": True,
        "direct_qa": bool(args.direct_qa),
        "modern_qa_min_speaker_probability": (
            0.0 if threshold_grid else args.min_speaker_probability
        ),
        "modern_qa_min_speaker_margin": (
            0.0 if threshold_grid else args.min_speaker_margin
        ),
        "modern_qa_speaker_ranking_mode": args.speaker_ranking_mode,
        "modern_qa_capture_candidate_scores": bool(
            args.character_identity_experiments or case_quote_indices
        ),
        "modern_qa_candidate_audit_quote_indices": (
            None if args.character_identity_experiments
            else sorted(case_quote_indices) if case_quote_indices else []
        ),
        "modern_qa_reporting_verbs": reporting_verbs or None,
        "pronominalCorefOnly": not args.allow_non_pronominal_coref,
    }
    nlp = EnglishBookNLP(model_params)
    captured = _install_coref_hook(
        nlp,
        reference_csv,
        threshold_grid=threshold_grid,
        character_identity_experiments=args.character_identity_experiments,
        character_local_radius=args.character_local_radius,
        reporting_verbs=reporting_verbs,
        narrator_name=args.narrator_name,
        case_quote_indices=case_quote_indices,
        selective_min_cluster_purity=args.selective_oracle_min_cluster_purity,
        selective_min_cluster_observations=args.selective_oracle_min_cluster_observations,
        manual_orphan_cluster_links=manual_orphan_links,
        manual_mention_identity_map=manual_mention_identity_map,
        manual_force_oracle_quotes=manual_force_oracle_quotes,
    )

    # BookNLP writes diagnostic pickles into ./examples; isolate those files.
    runtime_dir = output_dir / ".oracle_runtime"
    (runtime_dir / "examples").mkdir(parents=True, exist_ok=True)
    previous_cwd = Path.cwd()
    try:
        os.chdir(runtime_dir)
        nlp.process(str(source), str(output_dir), args.book_id)
    finally:
        os.chdir(previous_cwd)

    if not captured:
        raise RuntimeError("Coreference hook was not called; check the pipeline configuration")

    # Reference offsets point into the unmodified source. Refuse to score a
    # run that inserted a delimiter before tokenization unless an offset-map
    # adaptation is implemented for that input.
    repair_path = output_dir / f"{args.book_id}.quote_repairs.json"
    if repair_path.is_file():
        repair_log = json.loads(repair_path.read_text(encoding="utf-8"))
        if repair_log.get("repairs"):
            raise RuntimeError(
                "This reference-offset experiment requires an empty quote repair log; "
                "the current run inserted delimiter characters. See " + str(repair_path)
            )

    entities = captured["entities"]
    assignments = captured["oracle_assignments"]
    tokens = captured["tokens"]
    quotes = captured["quotes"]
    oracle_mentions = captured["oracle_mentions"]

    write_entities(output_dir / f"{args.book_id}.oracle.entities", entities, assignments)
    write_quotes(
        output_dir / f"{args.book_id}.oracle.quotes", tokens, quotes,
        oracle_mentions, entities, assignments
    )
    oracle_book = nlp.get_syntax(tokens, entities, assignments, captured["oracle_genders"])
    (output_dir / f"{args.book_id}.oracle.book").write_text(
        json.dumps(oracle_book, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_alignment(output_dir / "oracle_speaker_alignment.csv", captured["alignment"])

    selective_assignments = captured["selective_assignments"]
    selective_mentions = captured["selective_mentions"]
    write_entities(
        output_dir / f"{args.book_id}.selective_oracle.entities",
        entities,
        selective_assignments,
    )
    write_quotes(
        output_dir / f"{args.book_id}.selective_oracle.quotes",
        tokens,
        quotes,
        selective_mentions,
        entities,
        selective_assignments,
    )
    selective_book = nlp.get_syntax(
        tokens,
        entities,
        selective_assignments,
        captured["selective_genders"],
    )
    (output_dir / f"{args.book_id}.selective_oracle.book").write_text(
        json.dumps(selective_book, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_alignment(
        output_dir / "selective_oracle_speaker_alignment.csv",
        captured["selective_alignment"],
    )

    orphan_reconciliation = build_orphan_cluster_reconciliation(
        entities,
        captured["baseline_assignments"],
        captured["selective_alignment"],
        load_reference(reference_csv),
        manual_links=manual_orphan_links,
        manual_mention_identity_map=manual_mention_identity_map,
    )
    reconciled_assignments, orphan_reconciliation = (
        apply_orphan_cluster_reconciliation(
            captured["baseline_assignments"],
            orphan_reconciliation,
        )
    )
    orphan_reconciled_metrics = calculate_metrics(
        entities,
        quotes,
        captured["alignment"],
        captured["baseline_mentions"],
        captured["baseline_mentions"],
        captured["baseline_assignments"],
        reconciled_assignments,
    )
    selective_reconciled_metrics = calculate_metrics(
        entities,
        quotes,
        captured["alignment"],
        captured["baseline_mentions"],
        captured["selective_mentions"],
        captured["baseline_assignments"],
        reconciled_assignments,
    )

    # Run downstream BookNLP serialization on the reconciled assignment copy.
    # The baseline, full-oracle and selective-oracle outputs remain untouched.
    from booknlp.english.gender_inference_model_1 import GenderEM
    reconciled_entities = copy.deepcopy(entities)
    reconciled_refs = copy.deepcopy(captured["raw_refs"])
    reconciled_gender_model = GenderEM(
        tokens=tokens,
        entities=reconciled_entities,
        refs=reconciled_refs,
        genders=nlp.gender_cats,
        hyperparameterFile=nlp.gender_hyperparameterFile,
    )
    reconciled_genders = reconciled_gender_model.update_gender_from_coref(
        copy.deepcopy(captured["raw_genders"]),
        reconciled_entities,
        reconciled_assignments,
    )
    write_entities(
        output_dir / f"{args.book_id}.reconciled_orphan.entities",
        reconciled_entities,
        reconciled_assignments,
    )
    write_quotes(
        output_dir / f"{args.book_id}.reconciled_orphan.quotes",
        tokens,
        quotes,
        captured["baseline_mentions"],
        reconciled_entities,
        reconciled_assignments,
    )
    reconciled_book = nlp.get_syntax(
        tokens,
        reconciled_entities,
        reconciled_assignments,
        reconciled_genders,
    )
    (output_dir / f"{args.book_id}.reconciled_orphan.book").write_text(
        json.dumps(reconciled_book, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    # Same repaired identity IDs, but with the selective-oracle quote pointers.
    write_quotes(
        output_dir / f"{args.book_id}.selective_reconciled_orphan.quotes",
        tokens,
        quotes,
        captured["selective_mentions"],
        reconciled_entities,
        reconciled_assignments,
    )

    orphan_reconciliation_path = (
        output_dir / "orphan_cluster_reconciliation.json"
    )
    orphan_reconciliation_path.write_text(
        json.dumps(orphan_reconciliation, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    case_score_audit = captured["case_candidate_score_audit"]
    case_embedding_audit = captured["case_candidate_embedding_audit"]
    case_audit_outputs = {}
    if case_quote_indices:
        available_case_ids = {
            int(row.get("quote_index", -1)) for row in case_score_audit
        }
        missing_cases = sorted(case_quote_indices - available_case_ids)
        if missing_cases:
            print(
                "WARNING: no candidate-score records were captured for case quote(s): "
                + ", ".join(map(str, missing_cases)),
                flush=True,
            )
        candidate_audit_path = output_dir / "case_candidate_audit.jsonl"
        audit_rows_written = write_case_candidate_audit(
            candidate_audit_path,
            case_score_audit,
            entities,
            quotes,
            tokens,
            captured["alignment"],
            captured["baseline_mentions"],
            captured["baseline_assignments"],
            selective_mentions,
            selective_assignments,
            manual_mention_identity_map=manual_mention_identity_map,
            manual_cluster_links=manual_orphan_links,
            manual_force_oracle_quotes=manual_force_oracle_quotes,
        )
        # Include forced per-quote adjudications in the human-readable audit.
        case_audit_outputs["manual_force_oracle_quote_indices"] = sorted(
            manual_force_oracle_quotes
        )
        replay_path = output_dir / f"{args.book_id}.case_replay.pt"
        write_case_replay_bundle(
            replay_path,
            case_quote_indices=case_quote_indices,
            score_audit=case_score_audit,
            embedding_audit=case_embedding_audit,
            entities=entities,
            quotes=quotes,
            tokens=tokens,
            reference_rows=load_reference(reference_csv),
            alignment=captured["alignment"],
            baseline_mentions=captured["baseline_mentions"],
            baseline_assignments=captured["baseline_assignments"],
            selective_mentions=selective_mentions,
            selective_assignments=selective_assignments,
            projection_state=nlp.quote_attrib.model.proj.state_dict(),
            ranking_mode=args.speaker_ranking_mode,
            manual_mention_identity_map=manual_mention_identity_map,
            manual_cluster_links=manual_orphan_links,
        )
        case_audit_outputs = {
            "requested_quote_indices": sorted(case_quote_indices),
            "candidate_score_quote_count": len(available_case_ids),
            "candidate_context_records": len(case_score_audit),
            "embedding_context_records": len(case_embedding_audit),
            "detailed_case_jsonl_rows": audit_rows_written,
            "candidate_audit_file": candidate_audit_path.name,
            "replay_bundle_file": replay_path.name,
            "replay_bundle_note": (
                "Replay recomputes the trained quote/mention projection head over "
                "captured contextual embeddings while changing future-candidate "
                "eligibility. It does not rerun the ModernBERT encoder or change "
                "the context-window tokenization."
            ),
        }
        (output_dir / "case_replay_metadata.json").write_text(
            json.dumps(case_audit_outputs, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if captured.get("threshold_grid"):
        grid_path = output_dir / "speaker_pointer_threshold_grid.csv"
        with grid_path.open("w", encoding="utf-8", newline="") as grid_out:
            writer = csv.DictWriter(
                grid_out, fieldnames=list(captured["threshold_grid"][0])
            )
            writer.writeheader()
            writer.writerows(captured["threshold_grid"])
        print(f"Speaker-pointer threshold grid written: {grid_path}")
    no_anchor_quote_count, no_anchor_audit_rows = write_no_anchor_quote_audit(
        output_dir / "no_anchor_quote_audit.csv",
        tokens,
        entities,
        quotes,
        captured["alignment"],
        context_window_tokens=args.no_anchor_context_tokens,
    )

    identity_variant_summary_rows = []
    if captured.get("character_identity_variants"):
        registry_path = output_dir / "character_identity_registry.json"
        registry_path.write_text(
            json.dumps(
                {
                    "identity_bootstrap": (
                        "LitBankCoref with all quote speaker pointers set to None, "
                        "pronominalCorefOnly=False, and cluster_identical_nominals=False"
                    ),
                    "identical_nominal_string_merge": (
                        "disabled for neutral bootstrap and identity variants; "
                        "the neural coreference assignment must support grouping "
                        "repeated descriptions such as 'the boss'"
                    ),
                    "registry": captured["character_identity_registry"],
                    "neutral_coreference_assignments": captured[
                        "neutral_identity_assignments"
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        decision_path = output_dir / "character_identity_decisions.csv"
        turn_path = output_dir / "character_identity_turn_state_audit.jsonl"
        per_chapter_path = output_dir / "character_identity_per_chapter.csv"
        decision_rows = []
        per_chapter_rows = []
        identity_records = captured["character_identity_registry"]["identities"]
        named_identity_count = sum(1 for item in identity_records if item["label"])
        anonymous_identity_count = sum(1 for item in identity_records if not item["label"])
        with turn_path.open("w", encoding="utf-8") as turn_out:
            for variant_key, variant in captured[
                "character_identity_variants"
            ].items():
                suffix = variant_key
                write_entities(
                    output_dir / f"{args.book_id}.identity_{suffix}.entities",
                    entities,
                    variant["assignments"],
                )
                write_quotes(
                    output_dir / f"{args.book_id}.identity_{suffix}.quotes",
                    tokens,
                    quotes,
                    variant["speaker_mentions"],
                    entities,
                    variant["assignments"],
                )
                variant_book = nlp.get_syntax(
                    tokens,
                    entities,
                    variant["assignments"],
                    variant["genders"],
                )
                (output_dir / f"{args.book_id}.identity_{suffix}.book").write_text(
                    json.dumps(variant_book, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                qmetric = variant["metrics"]["quote_speaker_coreference"]["all_aligned"]
                fpmetric = variant["metrics"][
                    "first_person_pronouns_inside_aligned_quotes"
                ]
                candidate_recall = variant["candidate_recall"]
                recall_overall = candidate_recall["overall"]
                recall_by_chapter = candidate_recall["per_chapter"]
                quote_audits = variant["quote_audits"]
                selected_count = sum(
                    1 for row in quote_audits
                    if row.get("selected_entity_index") is not None
                )
                candidate_counts = [
                    int(row.get("candidate_count", 0)) for row in quote_audits
                ]
                mean_candidates = (
                    sum(candidate_counts) / len(candidate_counts)
                    if candidate_counts else 0.0
                )
                sorted_candidate_counts = sorted(candidate_counts)
                if sorted_candidate_counts:
                    middle = len(sorted_candidate_counts) // 2
                    median_candidates = (
                        float(sorted_candidate_counts[middle])
                        if len(sorted_candidate_counts) % 2
                        else (
                            sorted_candidate_counts[middle - 1]
                            + sorted_candidate_counts[middle]
                        ) / 2.0
                    )
                    p95_candidates = float(
                        sorted_candidate_counts[
                            min(
                                len(sorted_candidate_counts) - 1,
                                max(0, int(0.95 * len(sorted_candidate_counts)) - 1),
                            )
                        ]
                    )
                else:
                    median_candidates = 0.0
                    p95_candidates = 0.0
                identity_variant_summary_rows.append({
                    "variant": variant_key,
                    "eligibility_policy": variant["policy"],
                    "candidate_tier": variant["tier"],
                    "quotes_total": len(quotes),
                    "quotes_with_speaker": selected_count,
                    "speaker_pointer_coverage": selected_count / max(1, len(quotes)),
                    "mean_identity_candidates": mean_candidates,
                    "median_identity_candidates": median_candidates,
                    "p95_identity_candidates": p95_candidates,
                    "quote_speaker_aligned_n": qmetric["oracle"]["n"],
                    "quote_speaker_b3_f1": qmetric["oracle"]["f1"],
                    "quote_speaker_delta_from_baseline": qmetric["delta_f1"],
                    "first_person_n": fpmetric["oracle"]["n"],
                    "first_person_b3_f1": fpmetric["oracle"]["f1"],
                    "first_person_delta_from_baseline": fpmetric["delta_f1"],
                    "candidate_recall_named_quote_n": recall_overall[
                        "named_aligned_quotes"
                    ],
                    "candidate_recall_identity_detected_n": recall_overall[
                        "reference_identity_detected_quotes"
                    ],
                    "candidate_recall_hits": recall_overall[
                        "candidate_recall_hits"
                    ],
                    "selected_identity_correct_count": recall_overall[
                        "selected_identity_correct_count"
                    ],
                    "candidate_pool_hit_but_selected_wrong": recall_overall[
                        "candidate_pool_hit_but_selected_wrong"
                    ],
                    "selected_identity_top1_accuracy": recall_overall[
                        "selected_identity_top1_accuracy"
                    ],
                    "selected_identity_accuracy_given_identity_detected": recall_overall[
                        "selected_identity_accuracy_given_identity_detected"
                    ],
                    "selected_identity_accuracy_given_candidate_hit": recall_overall[
                        "selected_identity_accuracy_given_candidate_hit"
                    ],
                    "reference_identity_detection_coverage": recall_overall[
                        "reference_identity_detection_coverage"
                    ],
                    "candidate_recall_given_identity_detected": recall_overall[
                        "candidate_recall_given_identity_detected"
                    ],
                    "end_to_end_candidate_recall": recall_overall[
                        "end_to_end_candidate_recall"
                    ],
                    "reporting_subject_overrides": sum(
                        1 for row in quote_audits
                        if row.get("reporting_override")
                    ),
                    "vocative_turn_inferences": sum(
                        1 for row in variant["turn_state_audit"]
                        if row.get("applied")
                    ),
                    "vocative_turn_state_checks": len(variant["turn_state_audit"]),
                    "identity_count": len(identity_records),
                    "named_identity_count": named_identity_count,
                    "anonymous_identity_count": anonymous_identity_count,
                    "unrepresented_global_identity_total": sum(
                        int(row.get("unrepresented_global_identity_count", 0))
                        for row in quote_audits
                    ),
                })
                for row in quote_audits:
                    decision_rows.append({
                        "variant": variant_key,
                        **row,
                    })
                for chapter, chapter_metrics in variant["metrics"]["per_chapter"].items():
                    recall_metrics = recall_by_chapter.get(chapter, {})
                    per_chapter_rows.append({
                        "variant": variant_key,
                        "chapter": chapter,
                        "aligned_quote_count": chapter_metrics["baseline"]["n"],
                        "baseline_quote_speaker_b3_f1": chapter_metrics["baseline"]["f1"],
                        "variant_quote_speaker_b3_f1": chapter_metrics["oracle"]["f1"],
                        "delta_from_baseline": chapter_metrics["delta_f1"],
                        "candidate_recall_named_quote_n": recall_metrics.get(
                            "named_aligned_quotes", 0
                        ),
                        "candidate_recall_identity_detected_n": recall_metrics.get(
                            "reference_identity_detected_quotes", 0
                        ),
                        "candidate_recall_hits": recall_metrics.get(
                            "candidate_recall_hits", 0
                        ),
                        "selected_identity_correct_count": recall_metrics.get(
                            "selected_identity_correct_count", 0
                        ),
                        "candidate_pool_hit_but_selected_wrong": recall_metrics.get(
                            "candidate_pool_hit_but_selected_wrong", 0
                        ),
                        "selected_identity_top1_accuracy": recall_metrics.get(
                            "selected_identity_top1_accuracy", 0.0
                        ),
                        "selected_identity_accuracy_given_identity_detected": recall_metrics.get(
                            "selected_identity_accuracy_given_identity_detected", 0.0
                        ),
                        "selected_identity_accuracy_given_candidate_hit": recall_metrics.get(
                            "selected_identity_accuracy_given_candidate_hit", 0.0
                        ),
                        "reference_identity_detection_coverage": recall_metrics.get(
                            "reference_identity_detection_coverage", 0.0
                        ),
                        "candidate_recall_given_identity_detected": recall_metrics.get(
                            "candidate_recall_given_identity_detected", 0.0
                        ),
                        "end_to_end_candidate_recall": recall_metrics.get(
                            "end_to_end_candidate_recall", 0.0
                        ),
                    })
                for row in variant["turn_state_audit"]:
                    turn_out.write(json.dumps({
                        "variant": variant_key,
                        **row,
                    }, ensure_ascii=False) + "\n")

        if decision_rows:
            with decision_path.open("w", encoding="utf-8", newline="") as decision_out:
                writer = csv.DictWriter(
                    decision_out,
                    fieldnames=list(decision_rows[0]),
                    extrasaction="ignore",
                )
                writer.writeheader()
                writer.writerows(decision_rows)

        summary_path = output_dir / "character_identity_variant_summary.csv"
        candidate_recall_path = output_dir / "character_identity_candidate_recall.json"
        candidate_recall_path.write_text(
            json.dumps(
                {
                    "evaluation_only": True,
                    "reference_used_for_candidate_construction": False,
                    "methodology": next(iter(
                        captured["character_identity_variants"].values()
                    ))["candidate_recall"]["methodology"],
                    "variants": {
                        variant_key: variant["candidate_recall"]
                        for variant_key, variant in captured[
                            "character_identity_variants"
                        ].items()
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        if per_chapter_rows:
            with per_chapter_path.open("w", encoding="utf-8", newline="") as chapter_out:
                writer = csv.DictWriter(
                    chapter_out,
                    fieldnames=list(per_chapter_rows[0]),
                )
                writer.writeheader()
                writer.writerows(per_chapter_rows)
        if identity_variant_summary_rows:
            with summary_path.open("w", encoding="utf-8", newline="") as summary_out:
                writer = csv.DictWriter(
                    summary_out,
                    fieldnames=list(identity_variant_summary_rows[0]),
                )
                writer.writeheader()
                writer.writerows(identity_variant_summary_rows)

        identity_report = [
            "# Character-identity attribution ablation",
            "",
            "Identity clusters were bootstrapped with quote speaker pointers set to None, pronominalCorefOnly=False, and cluster_identical_nominals=False. The maintained reference is used only for evaluation.",
            "",
            f"Neutral-bootstrap identities: {len(identity_records)} total "
            f"({named_identity_count} named, {anonymous_identity_count} anonymous).",
            f"Captured {captured['identity_embedding_stats']['quote_embedding_count']} quote-context embeddings and "
            f"{captured['identity_embedding_stats']['mention_embedding_count']} mention-context embeddings; "
            f"scored {captured['identity_embedding_stats']['quote_context_anchor_score_count']} "
            "global identity anchors across quote contexts.",
            "",
            "| Variant | Coverage | Mean IDs | Median | P95 | Quote-speaker B³ F1 | Δ vs baseline | First-person B³ F1 | Δ vs baseline | Candidate recall* | End-to-end recall | Selected top-1 | Identity detection | Reporting overrides | Turn inferences |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in identity_variant_summary_rows:
            identity_report.append(
                f"| {row['variant']} | {100*row['speaker_pointer_coverage']:.1f}% "
                f"| {row['mean_identity_candidates']:.1f} "
                f"| {row['median_identity_candidates']:.1f} "
                f"| {row['p95_identity_candidates']:.1f} "
                f"| {100*row['quote_speaker_b3_f1']:.2f}% "
                f"| {100*row['quote_speaker_delta_from_baseline']:+.2f} pp "
                f"| {100*row['first_person_b3_f1']:.2f}% "
                f"| {100*row['first_person_delta_from_baseline']:+.2f} pp "
                f"| {100*row['candidate_recall_given_identity_detected']:.1f}% "
                f"| {100*row['end_to_end_candidate_recall']:.1f}% "
                f"| {100*row['selected_identity_top1_accuracy']:.1f}% "
                f"| {100*row['reference_identity_detection_coverage']:.1f}% "
                f"| {row['reporting_subject_overrides']} "
                f"| {row['vocative_turn_inferences']} |"
            )
        identity_report.extend([
            "",
            "## Files",
            "",
            "- character_identity_registry.json: neutral-bootstrap identity clusters, mention membership, labels and canonical anchors.",
            "- character_identity_decisions.csv: one selected identity/speaker decision per quote and variant.",
            "- character_identity_candidate_recall.json: per-variant quote-level, overall and per-chapter candidate recall; reference labels are used only for evaluation.",
            "- character_identity_turn_state_audit.jsonl: only conservative vocative-based response inferences.",
            "- character_identity_per_chapter.csv: per-chapter baseline/variant quote-speaker B-cubed and candidate-recall results.",
            "- Book.identity_<variant>.entities, .quotes, .book: complete downstream outputs for each variant.",
            "",
            "*Candidate recall is calculated over aligned quotes whose reference speaker is named/identifiable. 'Candidate recall' is conditional on the neutral identity registry uniquely representing that reference identity; 'end-to-end recall' also counts failures to detect/link the identity. Identity detection coverage reports that upstream limitation separately. A hit means at least one candidate in the context actually selected for that quote maps uniquely to the reference identity. Ambiguous aliases and clusters that merge multiple reference identities are not credited. Reference labels are used only for evaluation, never to create or rank candidates.",
            "",
            "Tier A+B adds one global canonical anchor per established identity. Each quote representation is paired with the canonical-anchor representation captured in the context where that mention occurs, then passed through the existing ModernQA scoring head. This is a cross-context extrapolation from the original within-context training setup; compare it empirically with Tier A rather than assuming it is better. Identities without canonical anchors or captured anchor embeddings are listed/countable in the candidate audit and are not assigned fabricated scores.",
            "",
            "Reporting-subject overrides require a unique syntactic subject linked to a nearby quote by the configurable reporting-predicate inventory. Turn-state inference only fills unresolved quotes when the preceding attributed quote ends in a question mark, contains exactly one PERSON vocative linked to another established identity, and the next quote follows within the configured token gap. It never overrides a model-selected speaker.",
            "",
            "These are within-book, maintained-reference diagnostics. They do not establish cross-book accuracy or justify changing default production behaviour.",
        ])
        (output_dir / "character_identity_variant_report.md").write_text(
            "\n".join(identity_report) + "\n",
            encoding="utf-8",
        )

    summary = {
        "experiment": "oracle-speaker coreference ablation",
        "baseline": (
            "PR #14 quote parser, ordinary ModernBERT joint QA, ordinary LitBankCoref"
            if args.speaker_ranking_mode == "model"
            else "PR #14 quote parser, dialogue-context-reranked ModernBERT joint QA, ordinary LitBankCoref"
        ),
        "oracle": "same mentions, spans, initial clusters and model; reference-aligned quotes point to one canonical existing unquoted PER mention",
        "configuration": model_params,
        "experiment_settings": {
            "no_anchor_audit_context_window_tokens": args.no_anchor_context_tokens,
            "speaker_ranking_mode": args.speaker_ranking_mode,
            "case_quote_indices": sorted(case_quote_indices),
            "selective_oracle_min_cluster_purity": args.selective_oracle_min_cluster_purity,
            "selective_oracle_min_cluster_observations": args.selective_oracle_min_cluster_observations,
            "manual_orphan_cluster_links": manual_orphan_links,
            "manual_case_adjudications": (
                str(args.manual_case_adjudications.expanduser().resolve())
                if args.manual_case_adjudications else None
            ),
            "character_identity_experiments": args.character_identity_experiments,
            "character_local_radius": args.character_local_radius,
            "reporting_verbs": reporting_verbs or "package_default",
            "threshold_grid": [
                {"min_speaker_probability": p, "min_speaker_margin": m}
                for p, m in threshold_grid
            ],
        },
        "no_anchor_quote_audit": {
            "unanchored_aligned_quotes": no_anchor_quote_count,
            "candidate_rows": no_anchor_audit_rows,
            "output_file": "no_anchor_quote_audit.csv",
        },
        "alignment": captured["alignment_summary"],
        "metrics": captured["metrics"],
        "selective_oracle": {
            "method": captured["selective_summary"],
            "metrics": captured["selective_metrics"],
            "alignment_file": "selective_oracle_speaker_alignment.csv",
            "files": [
                f"{args.book_id}.selective_oracle.entities",
                f"{args.book_id}.selective_oracle.quotes",
                f"{args.book_id}.selective_oracle.book",
                "selective_oracle_speaker_alignment.csv",
            ],
            "interpretation": (
                "Preserves baseline pointers unless their selected mention or "
                "cluster is positively mapped to a different reference identity, "
                "the pointer is missing, or a quote is manually adjudicated for "
                "correction. Manually adjudicated mention identities allow the "
                "same ambiguous surface mention to be preserved in one quote "
                "and corrected in another. Ambiguous/unmapped clusters are "
                "preserved. This is a reference-informed diagnostic, not an "
                "inference-time speaker mapping rule."
            ),
        },
        "case_replay": case_audit_outputs,
        "orphan_cluster_reconciliation": {
            "file": orphan_reconciliation_path.name,
            "outputs": [
                f"{args.book_id}.reconciled_orphan.entities",
                f"{args.book_id}.reconciled_orphan.quotes",
                f"{args.book_id}.reconciled_orphan.book",
                f"{args.book_id}.selective_reconciled_orphan.quotes",
            ],
            "summary": {
                key: value for key, value in orphan_reconciliation.items()
                if key not in {"clusters", "manual_links", "missing_manual_targets"}
            },
            "quote_speaker_metrics": {
                "baseline_pointers_with_reconciled_coref": (
                    orphan_reconciled_metrics["quote_speaker_coreference"]["all_aligned"]
                ),
                "selective_pointers_with_reconciled_coref": (
                    selective_reconciled_metrics["quote_speaker_coreference"]["all_aligned"]
                ),
            },
            "manual_links": manual_orphan_links,
            "manual_mention_identity_map": manual_mention_identity_map,
            "manual_force_oracle_quotes": sorted(manual_force_oracle_quotes),
            "note": (
                "The reconciliation is applied to a separate Book.reconciled_orphan.* "
                "output variant. Linked orphan clusters reuse their target PROP_PER "
                "cluster IDs; non-linked orphan clusters each receive a distinct "
                "numeric COREF ID and an UNKNOWN_n, AMBIGUOUS_n or named: identity "
                "label in the sidecar. Baseline, full-oracle and selective-oracle "
                "assignments are not modified."
            ),
        },
        "character_identity_experiments": {
            "enabled": bool(args.character_identity_experiments),
            "identity_bootstrap": (
                "speaker-neutral LitBankCoref pass with pronominalCorefOnly=False "
                "and cluster_identical_nominals=False"
                if args.character_identity_experiments else None
            ),
            "local_radius_tokens": (
                args.character_local_radius
                if args.character_identity_experiments else None
            ),
            "reporting_predicates": reporting_verbs or "package_default",
            "embedding_statistics": (
                captured.get("identity_embedding_stats")
                if args.character_identity_experiments else None
            ),
            "variants": identity_variant_summary_rows,
            "audit_files": (
                [
                    "character_identity_registry.json",
                    "character_identity_decisions.csv",
                    "character_identity_candidate_recall.json",
                    "character_identity_turn_state_audit.jsonl",
                    "character_identity_variant_summary.csv",
                    "character_identity_variant_report.md",
                    "character_identity_per_chapter.csv",
                ]
                if args.character_identity_experiments else []
            ),
        },
        "limitations": [
            "The project-maintained reference CSV is not independently adjudicated gold.",
            "The oracle intervenes only at the quote-to-speaker mention pointer; it does not retrain or alter ModernBERT.",
            "Quotes without a reliable reference match or safe PER anchor retain the predicted pointer.",
            "The oracle may point to a canonical mention anywhere in the book. This is an upper-bound diagnostic, not a deployable local candidate retriever.",
            "Both coreference passes use the same raw entity mentions, initial name-resolution assignments, quote boundaries, model weights and settings.",
            "COREF 0 is the narrator identity, not UNKNOWN.",
        ],
    }
    (output_dir / "oracle_speaker_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    q_all = captured["metrics"]["quote_speaker_coreference"]["all_aligned"]
    q_oracle = captured["metrics"]["quote_speaker_coreference"]["oracle_overridden"]
    q_selective_all = captured["selective_metrics"]["quote_speaker_coreference"]["all_aligned"]
    q_selective_override = captured["selective_metrics"]["quote_speaker_coreference"]["oracle_overridden"]
    fp = captured["metrics"]["first_person_pronouns_inside_aligned_quotes"]
    q_reconciled = orphan_reconciled_metrics["quote_speaker_coreference"]["all_aligned"]
    q_selective_reconciled = selective_reconciled_metrics["quote_speaker_coreference"]["all_aligned"]
    report = [
        "# Oracle-speaker coreference ablation",
        "",
        f"- Predicted quotes: {captured['alignment_summary']['predicted_quotes']:,}",
        f"- Reference dialogue rows: {captured['alignment_summary']['reference_dialogue_rows']:,}",
        f"- Aligned reference quotes: {captured['alignment_summary'].get('aligned_reference_quotes', 0):,}",
        f"- Oracle overrides: {captured['alignment_summary'].get('oracle_overrides', 0):,}",
        f"- Aligned quotes without safe anchor: {captured['alignment_summary'].get('aligned_but_no_anchor', 0):,}",
        f"- No-anchor audit quotes exported: {no_anchor_quote_count:,}",
        f"- Nearby PER candidate rows exported: {no_anchor_audit_rows:,}",
        "",
        "The follow-on review input is no_anchor_quote_audit.csv. It contains every still-unanchored aligned quote and nearby non-pronominal PER mentions, with position and local reporting-verb features; it does not auto-assign any of them.",
        "",
        "## Quote-speaker coreference (B-cubed)",
        "",
        "| Subset | n | Baseline F1 | Full-oracle F1 | Selective-oracle F1 | Selective Δ (pp) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| All aligned | {q_all['baseline']['n']} | {100*q_all['baseline']['f1']:.2f}% | {100*q_all['oracle']['f1']:.2f}% | {100*q_selective_all['oracle']['f1']:.2f}% | {100*q_selective_all['delta_f1']:+.2f} |",
        f"| Full-oracle overridden | {q_oracle['baseline']['n']} | {100*q_oracle['baseline']['f1']:.2f}% | {100*q_oracle['oracle']['f1']:.2f}% | — | — |",
        f"| Selective-oracle overridden | {q_selective_override['baseline']['n']} | — | — | {100*q_selective_override['oracle']['f1']:.2f}% | {100*q_selective_override['delta_f1']:+.2f} |",
        "",
        f"- Selective-oracle overrides: {captured['selective_summary'].get('selective_oracle_overrides', 0)}",
        f"- Baseline pointers preserved as already correct: {captured['selective_summary'].get('preserved_baseline_already_correct', 0)}",
        f"- Aligned quotes with no safe correction anchor: {captured['selective_summary'].get('no_safe_anchor_kept_baseline', 0)}",
        "",
        "## Orphan/coreference identity reconciliation (B-cubed)",
        "",
        "| Variant | n | Baseline F1 | Reconciled F1 | Delta (pp) |",
        "|---|---:|---:|---:|---:|",
        f"| Baseline speaker pointers | {q_reconciled['baseline']['n']} | {100*q_reconciled['baseline']['f1']:.2f}% | {100*q_reconciled['oracle']['f1']:.2f}% | {100*q_reconciled['delta_f1']:+.2f} |",
        f"| Selective-oracle pointers | {q_selective_reconciled['baseline']['n']} | {100*q_selective_reconciled['baseline']['f1']:.2f}% | {100*q_selective_reconciled['oracle']['f1']:.2f}% | {100*q_selective_reconciled['delta_f1']:+.2f} |",
        "",
        "These figures compare the unchanged baseline COREF IDs with the applied orphan-reconciliation IDs; the second row additionally uses the selective-oracle quote pointers. The named-cluster links and occurrence-level splits are reference/manual informed.",
        "",
        "## First-person pronouns inside aligned quotes",
        "",
        f"- Mention count: {fp['baseline']['n']}",
        f"- Baseline B-cubed F1: {100*fp['baseline']['f1']:.2f}%",
        f"- Oracle B-cubed F1: {100*fp['oracle']['f1']:.2f}%",
        f"- Delta: {100*fp['delta_f1']:+.2f} percentage points",
        "",
        "The standard Book.entities / Book.quotes / Book.book files are the predicted-speaker baseline. The Book.oracle.* files contain the full oracle pass; Book.selective_oracle.* contains the selective pass. See both alignment CSVs for per-quote decisions.",
        "",
        "The selective pass preserves a baseline speaker pointer when the mention or its cluster is positively identified as the correct reference speaker; it corrects only positively wrong, abstaining or explicitly adjudicated cases. Reference-history mapping is oracle-only evidence.",
        "",
        "orphan_cluster_reconciliation.json attempts to link every baseline PER cluster without a PROP_PER member to an existing named cluster. The separate Book.reconciled_orphan.* outputs apply those links and allocate a distinct numeric COREF ID plus UNKNOWN_n label to each unresolved orphan. Reviewed mention occurrences can be split from polluted global clusters; Book.selective_reconciled_orphan.quotes combines these repaired IDs with the selective speaker pointers.",
        "",
        f"Case-forensic quote IDs: {', '.join(map(str, sorted(case_quote_indices))) if case_quote_indices else 'disabled'}.",
        "case_candidate_audit.jsonl contains full per-context candidate lists, scores/logits, mention spans and context text. Book.case_replay.pt stores the paired contextual embeddings and trained scoring head for future-window replays.",
    ]
    (output_dir / "oracle_speaker_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Results: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
