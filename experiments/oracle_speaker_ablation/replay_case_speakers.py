#!/usr/bin/env python3
"""Replay selected ModernQA speaker cases under alternate future-candidate windows.

This uses captured ModernBERT quote/mention representations and the trained
ModernQA projection head. It exactly re-scores the same quote/mention pairs,
then masks future mentions beyond each requested horizon. It does not rerun the
ModernBERT encoder or change the underlying N=2000/S=512 token context windows.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from oracle_speaker_ablation import (  # noqa: E402
    build_identity_aliases,
    entity_alias_keys,
    entity_fields,
)


DEFAULT_FUTURE_WINDOWS = "0,1,2,5,10,20,50,100,200,500,unbounded"


def parse_future_windows(value: str) -> list[int | None]:
    windows: set[int | None] = set()
    for raw in str(value or "").split(","):
        item = raw.strip().casefold()
        if not item:
            continue
        if item in {"unbounded", "all", "inf", "infinity"}:
            windows.add(None)
            continue
        try:
            window = int(item)
        except ValueError as exc:
            raise ValueError(
                f"Invalid future window {raw!r}; use non-negative integers or 'unbounded'"
            ) from exc
        if window < 0:
            raise ValueError("Future windows must be non-negative")
        windows.add(window)
    if not windows:
        raise ValueError("At least one future window is required")
    return sorted((item for item in windows if item is not None)) + (
        [None] if None in windows else []
    )


def future_candidate_allowed(
    entity_start: int,
    quote_end: int,
    future_window: int | None,
) -> bool:
    """All past candidates remain eligible; future candidates obey the horizon."""
    distance = int(entity_start) - int(quote_end)
    return distance <= 0 or future_window is None or distance <= future_window


def make_projection(hidden_size: int, state_dict: dict[str, Any]) -> nn.Module:
    projection = nn.Sequential(
        nn.Linear(hidden_size * 4, hidden_size * 2),
        nn.BatchNorm1d(hidden_size * 2),
        nn.GELU(),
        nn.Linear(hidden_size * 2, 1),
    )
    projection.load_state_dict(state_dict, strict=True)
    projection.eval()
    return projection


def _reference_cluster_maps(
    entities: list[list[Any]],
    assignments: list[Any],
    reference_rows: list[dict[str, Any]],
    manual_mention_identity_map: dict[str, str] | None = None,
    manual_cluster_links: dict[str, str] | None = None,
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Map name-bearing mentions/clusters to reference identities without guessing."""
    _aliases, alias_to_ids = build_identity_aliases(reference_rows)
    cluster_to_ids: dict[str, set[str]] = collections.defaultdict(set)
    mention_to_ids: dict[str, set[str]] = {}
    for entity_index, entity in enumerate(entities):
        start, end, prop, ner_type, text = entity_fields(tuple(entity))
        matched: set[str] = set()
        manual_identity = (manual_mention_identity_map or {}).get(str(entity_index))
        if manual_identity:
            # An occurrence-level adjudication overrides an unreliable mixed
            # COREF cluster for this mention only.
            matched.add(str(manual_identity))
        elif ner_type == "PER" and prop != "PRON":
            for alias in entity_alias_keys(text):
                matched.update(alias_to_ids.get(alias, set()))
        mention_to_ids[str(entity_index)] = matched
        if matched and entity_index < len(assignments):
            cluster = assignments[entity_index]
            if cluster is not None:
                cluster_to_ids[str(cluster)].update(matched)

    # Reviewed orphan links apply to all mentions in the orphan chain, including
    # pronouns that cannot be mapped by surface form alone.
    for orphan_cluster, named_cluster in (manual_cluster_links or {}).items():
        target_ids = cluster_to_ids.get(str(named_cluster), set())
        if len(target_ids) == 1:
            cluster_to_ids[str(orphan_cluster)].update(target_ids)
            for entity_index, assignment in enumerate(assignments):
                if str(assignment) == str(orphan_cluster):
                    mention_to_ids[str(entity_index)].update(target_ids)
    return mention_to_ids, cluster_to_ids


def _softmax(values: list[float]) -> list[float]:
    if not values:
        return []
    maximum = max(values)
    exp_values = [math.exp(value - maximum) for value in values]
    denominator = sum(exp_values)
    return [value / denominator for value in exp_values]


def _quote_embedding_lookup(records: list[dict[str, Any]]) -> dict[tuple[int, int], torch.Tensor]:
    lookup: dict[tuple[int, int], torch.Tensor] = {}
    for record in records:
        context_index = int(record["context_graph_index"])
        quote_ids = list(record["quote_indices"])
        vectors = record["quote_embeddings"]
        if len(quote_ids) != len(vectors):
            raise ValueError(
                f"Embedding quote IDs/vectors mismatch in context {context_index}"
            )
        for index, vector in zip(quote_ids, vectors):
            lookup[(context_index, int(index))] = vector.detach().float().cpu()
    return lookup


def _mention_embedding_lookup(records: list[dict[str, Any]]) -> dict[tuple[int, int], torch.Tensor]:
    lookup: dict[tuple[int, int], torch.Tensor] = {}
    for record in records:
        context_index = int(record["context_graph_index"])
        ids = list(record["mention_indices"])
        vectors = record["mention_embeddings"]
        if len(ids) != len(vectors):
            raise ValueError(
                f"Embedding mention IDs/vectors mismatch in context {context_index}"
            )
        for index, vector in zip(ids, vectors):
            lookup[(context_index, int(index))] = vector.detach().float().cpu()
    return lookup


def _target_identity(row: dict[str, Any]) -> str | None:
    if row.get("reference_overlap_status") != "aligned":
        return None
    value = str(row.get("reference_identity") or "").strip()
    return value or None


def replay_case(
    quote_index: int,
    bundle: dict[str, Any],
    projection: nn.Module,
    quote_embeddings: dict[tuple[int, int], torch.Tensor],
    mention_embeddings: dict[tuple[int, int], torch.Tensor],
    future_windows: list[int | None],
    logit_bias_scale: float = 1.0,
    include_critical_breakpoints: bool = False,
) -> dict[str, Any]:
    entities = bundle["entities"]
    quotes = bundle["quotes"]
    q_start, q_end = map(int, quotes[quote_index])
    tokens = bundle["tokens"]
    quote_text = " ".join(
        str(token.get("text", ""))
        for token in tokens[q_start:q_end + 1]
    )
    alignment_by_quote = {
        int(row["quote_index"]): row for row in bundle["alignment"]
    }
    reference_row = alignment_by_quote.get(quote_index, {})
    reference_identity = _target_identity(reference_row)
    mention_to_ids, cluster_to_ids = _reference_cluster_maps(
        entities,
        bundle["baseline_assignments"],
        bundle["reference_rows"],
        manual_mention_identity_map=bundle.get("manual_mention_identity_map", {}),
        manual_cluster_links=bundle.get("manual_cluster_links", {}),
    )

    score_rows = [
        row for row in bundle["candidate_score_audit"]
        if int(row["quote_index"]) == quote_index
    ]
    score_rows.sort(key=lambda row: int(row["context_graph_index"]))
    if not score_rows:
        return {
            "quote_index": quote_index,
            "quote_text": quote_text,
            "reference_identity": reference_identity,
            "error": "no candidate-score records captured for this quote",
        }

    context_cache: list[dict[str, Any]] = []
    max_logit_reconstruction_error = 0.0
    reconstructed_logit_count = 0
    for row in score_rows:
        context_index = int(row["context_graph_index"])
        quote_vector = quote_embeddings.get((context_index, quote_index))
        if quote_vector is None:
            context_cache.append({
                "context_graph_index": context_index,
                "error": "quote embedding missing for this context",
                "candidates": [],
            })
            continue

        candidate_ids = list(row.get("candidate_entity_indices", []))
        candidate_features = list(row.get("candidate_features", []))
        candidate_vectors = []
        candidate_details = []
        candidate_source_positions = []
        pair_features = []
        for local_index, entity_index in enumerate(candidate_ids):
            if entity_index is None:
                continue
            entity_index = int(entity_index)
            candidate_vector = mention_embeddings.get((context_index, entity_index))
            if candidate_vector is None:
                continue
            start, end, prop, ner_type, phrase = entity_fields(
                tuple(entities[entity_index])
            )
            feature = (
                dict(candidate_features[local_index])
                if local_index < len(candidate_features) else {}
            )
            distance = start - q_end if start > q_end else 0
            bias = (
                float(feature.get("logit_bias", 0.0))
                if bundle.get("ranking_mode") == "dialogue_context" else 0.0
            )
            pair_features.append(torch.cat((quote_vector, candidate_vector)))
            candidate_vectors.append(candidate_vector)
            candidate_source_positions.append(local_index)
            candidate_details.append({
                "entity_index": entity_index,
                "start_token": start,
                "end_token": end,
                "prop": prop,
                "category": ner_type,
                "text": phrase,
                "distance_after_quote_tokens": distance,
                "is_future": bool(start > q_end),
                "is_quoted": bool(feature.get("is_unquoted") is False),
                "context_features": feature,
                "context_logit_bias": bias,
                "reference_identity_ids": sorted(
                    mention_to_ids.get(str(entity_index), set())
                    or (
                        cluster_to_ids.get(
                            str(bundle["baseline_assignments"][entity_index]), set()
                        )
                        if entity_index < len(bundle["baseline_assignments"])
                        else set()
                    )
                ),
            })

        if not pair_features:
            context_cache.append({
                "context_graph_index": context_index,
                "context_start_token": row.get("context_start_token"),
                "context_end_token": row.get("context_end_token"),
                "candidate_count": 0,
                "error": "no candidate embeddings matched this context",
                "candidates": [],
            })
            continue

        pair_batch = torch.stack(pair_features).float()
        with torch.no_grad():
            model_logits = projection(pair_batch).squeeze(-1).cpu().tolist()
        stored_logits = list(row.get("model_candidate_logits", []))
        aligned_errors = [
            abs(float(model_logit) - float(stored_logits[source_index]))
            for model_logit, source_index in zip(
                model_logits, candidate_source_positions
            )
            if source_index < len(stored_logits)
        ]
        if aligned_errors:
            max_logit_reconstruction_error = max(
                max_logit_reconstruction_error, max(aligned_errors)
            )
            reconstructed_logit_count += len(aligned_errors)
        for detail, model_logit in zip(candidate_details, model_logits):
            detail["model_logit"] = float(model_logit)
            detail["adjusted_logit"] = (
                float(model_logit)
                + float(logit_bias_scale) * detail["context_logit_bias"]
            )
        context_cache.append({
            "context_graph_index": context_index,
            "context_start_token": row.get("context_start_token"),
            "context_end_token": row.get("context_end_token"),
            "candidate_count": len(candidate_details),
            "candidates": candidate_details,
        })

    requested_window_keys = {
        "unbounded" if window is None else int(window)
        for window in future_windows
    }
    critical_windows = set()
    if include_critical_breakpoints:
        critical_windows = {
            int(candidate["distance_after_quote_tokens"])
            for context in context_cache
            for candidate in context.get("candidates", [])
            if candidate["is_future"]
        }
    extra_critical_windows = sorted(
        window for window in critical_windows
        if window not in requested_window_keys
    )
    all_windows = list(future_windows) + extra_critical_windows
    results_by_window: list[dict[str, Any]] = []
    critical_breakpoint_results: list[dict[str, Any]] = []
    for window in all_windows:
        window_key = "unbounded" if window is None else int(window)
        include_candidate_details = window_key in requested_window_keys
        context_results = []
        for context in context_cache:
            if context.get("error"):
                context_results.append({
                    "context_graph_index": context["context_graph_index"],
                    "error": context["error"],
                    "candidate_count": 0,
                })
                continue
            eligible = [
                dict(candidate) for candidate in context["candidates"]
                if future_candidate_allowed(
                    candidate["start_token"], q_end, window
                )
            ]
            eligible.sort(
                key=lambda candidate: candidate["adjusted_logit"],
                reverse=True,
            )
            logits = [candidate["adjusted_logit"] for candidate in eligible]
            probabilities = _softmax(logits)
            for rank, (candidate, probability) in enumerate(
                zip(eligible, probabilities), start=1
            ):
                candidate["rank_in_context"] = rank
                candidate["probability_in_context"] = probability
            if eligible:
                target_rank = next(
                    (
                        rank for rank, candidate in enumerate(eligible, start=1)
                        if reference_identity is not None
                        and reference_identity in candidate["reference_identity_ids"]
                    ),
                    None,
                )
                context_result = {
                    "context_graph_index": context["context_graph_index"],
                    "context_start_token": context.get("context_start_token"),
                    "context_end_token": context.get("context_end_token"),
                    "candidate_count": len(eligible),
                    "top1_entity_index": eligible[0]["entity_index"],
                    "top1_entity_text": eligible[0]["text"],
                    "top1_identity_reference_ids": eligible[0]["reference_identity_ids"],
                    "top1_probability": probabilities[0],
                    "second_probability": (
                        probabilities[1] if len(probabilities) > 1 else 0.0
                    ),
                    "probability_margin": (
                        probabilities[0] - probabilities[1]
                        if len(probabilities) > 1 else probabilities[0]
                    ),
                    "target_candidate_rank": target_rank,
                    "target_candidate_present": target_rank is not None,
                }
                if include_candidate_details:
                    context_result["candidates"] = eligible
                context_results.append(context_result)
            else:
                context_results.append({
                    "context_graph_index": context["context_graph_index"],
                    "context_start_token": context.get("context_start_token"),
                    "context_end_token": context.get("context_end_token"),
                    "candidate_count": 0,
                    "candidates": [],
                })

        usable_contexts = [
            context for context in context_results
            if context.get("candidate_count", 0) > 0
        ]
        winner = max(
            usable_contexts,
            key=lambda context: context["top1_probability"],
            default=None,
        )
        selected_candidate = (
            {
                "entity_index": winner["top1_entity_index"],
                "text": winner["top1_entity_text"],
                "reference_identity_ids": winner["top1_identity_reference_ids"],
            }
            if winner is not None else None
        )
        all_candidates = [
            candidate
            for context in context_cache
            for candidate in context.get("candidates", [])
        ]
        target_candidates = [
            candidate for candidate in all_candidates
            if reference_identity is not None
            and reference_identity in candidate["reference_identity_ids"]
        ]
        target_present_in_eligible_context = any(
            context.get("target_candidate_present", False)
            for context in context_results
        )
        min_target_future_distance = min(
            (
                candidate["distance_after_quote_tokens"]
                for candidate in target_candidates
                if candidate["is_future"]
            ),
            default=None,
        )
        selected_ids = (
            selected_candidate["reference_identity_ids"]
            if selected_candidate is not None else []
        )
        selected_correct = (
            selected_ids == [reference_identity]
            if reference_identity is not None else None
        )
        winning_target_rank = (
            winner.get("target_candidate_rank")
            if winner is not None else None
        )

        window_result = {
            "future_window_tokens": (
                "unbounded" if window is None else int(window)
            ),
            "candidate_target_present_any_context": target_present_in_eligible_context,
            "minimum_future_distance_to_target_candidate": min_target_future_distance,
            "winning_context_graph_index": (
                winner["context_graph_index"] if winner is not None else None
            ),
            "selected_entity_index": (
                selected_candidate["entity_index"]
                if selected_candidate is not None else None
            ),
            "selected_entity_text": (
                selected_candidate["text"] if selected_candidate is not None else None
            ),
            "selected_top1_probability": (
                winner["top1_probability"] if winner is not None else None
            ),
            "selected_probability_margin": (
                winner["probability_margin"] if winner is not None else None
            ),
            "selected_candidate_count": (
                winner["candidate_count"] if winner is not None else 0
            ),
            "selected_identity_reference_ids": selected_ids,
            "reference_speaker_top1_correct": selected_correct,
            "reference_speaker_candidate_rank_in_winner": winning_target_rank,
        }
        if include_candidate_details:
            window_result["context_results"] = context_results
            window_result["winning_context_candidates"] = (
                winner.get("candidates", []) if winner is not None else []
            )
            results_by_window.append(window_result)
        else:
            critical_breakpoint_results.append(window_result)

    all_evaluated_windows = results_by_window + critical_breakpoint_results
    successful_windows = [
        result["future_window_tokens"] for result in all_evaluated_windows
        if result["reference_speaker_top1_correct"] is True
    ]
    candidate_enter_windows = [
        result["future_window_tokens"] for result in all_evaluated_windows
        if result["candidate_target_present_any_context"]
    ]
    return {
        "quote_index": quote_index,
        "quote_start_token": q_start,
        "quote_end_token": q_end,
        "quote_text": quote_text,
        "reference_identity": reference_identity,
        "reference_row": reference_row,
        "baseline_selected_mention": (
            bundle["baseline_mentions"][quote_index]
            if quote_index < len(bundle["baseline_mentions"]) else None
        ),
        "baseline_selected_coref": (
            bundle["baseline_assignments"][
                bundle["baseline_mentions"][quote_index]
            ]
            if quote_index < len(bundle["baseline_mentions"])
            and bundle["baseline_mentions"][quote_index] is not None
            and 0 <= int(bundle["baseline_mentions"][quote_index]) < len(bundle["baseline_assignments"])
            else None
        ),
        "candidate_context_count": len(context_cache),
        "projection_logit_reconstruction": {
            "compared_candidate_count": reconstructed_logit_count,
            "max_absolute_error_vs_original_model_logits": (
                max_logit_reconstruction_error
            ),
        },
        "minimum_tested_future_window_with_target_candidate": (
            min(
                (window for window in candidate_enter_windows if isinstance(window, int)),
                default=("unbounded" if "unbounded" in candidate_enter_windows else None),
            )
        ),
        "minimum_tested_future_window_where_top1_is_correct": (
            min(
                (window for window in successful_windows if isinstance(window, int)),
                default=("unbounded" if "unbounded" in successful_windows else None),
            )
        ),
        "future_window_results": results_by_window,
        "critical_breakpoint_results": critical_breakpoint_results,
        "critical_breakpoint_result_count": len(critical_breakpoint_results),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--future-windows",
        default=DEFAULT_FUTURE_WINDOWS,
        help="Comma-separated future token horizons; use 'unbounded' for the original candidate set.",
    )
    parser.add_argument(
        "--logit-bias-scale",
        type=float,
        default=1.0,
        help="Scale stored dialogue-context logit bias (ignored in ordinary model ranking mode).",
    )
    parser.add_argument(
        "--critical-breakpoints",
        action="store_true",
        help=(
            "Also evaluate every exact future-candidate start-distance breakpoint "
            "for each case, using compact results. This finds the smallest "
            "candidate horizon that makes the correct speaker top-1."
        ),
    )
    args = parser.parse_args()

    bundle_path = args.bundle.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not bundle_path.is_file():
        raise FileNotFoundError(bundle_path)
    try:
        future_windows = parse_future_windows(args.future_windows)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    except TypeError:
        bundle = torch.load(bundle_path, map_location="cpu")
    if bundle.get("schema_version") != 1:
        raise ValueError(f"Unsupported replay bundle schema: {bundle.get('schema_version')}")

    embedding_records = bundle.get("candidate_embedding_audit", [])
    quote_embeddings = _quote_embedding_lookup(embedding_records)
    mention_embeddings = _mention_embedding_lookup(embedding_records)
    if not quote_embeddings or not mention_embeddings:
        raise ValueError(
            "The replay bundle has no usable quote/mention embeddings. "
            "Rerun the oracle experiment with --case-quotes enabled."
        )

    first_vector = next(iter(quote_embeddings.values()))
    projection = make_projection(
        int(first_vector.shape[-1]),
        bundle["projection_state_dict"],
    )
    quote_ids = sorted(set(int(value) for value in bundle["case_quote_indices"]))
    missing_score_ids = sorted(
        quote_id for quote_id in quote_ids
        if not any(
            int(row["quote_index"]) == quote_id
            for row in bundle["candidate_score_audit"]
        )
    )
    cases = []
    for quote_id in quote_ids:
        if quote_id >= len(bundle["quotes"]):
            raise ValueError(f"Quote index {quote_id} is outside this book")
        cases.append(
            replay_case(
                quote_id,
                bundle,
                projection,
                quote_embeddings,
                mention_embeddings,
                future_windows,
                logit_bias_scale=args.logit_bias_scale,
                include_critical_breakpoints=args.critical_breakpoints,
            )
        )

    summary_rows = []
    for window in future_windows:
        matching = [
            next(
                result for result in case.get("future_window_results", [])
                if result["future_window_tokens"] == (
                    "unbounded" if window is None else int(window)
                )
            )
            for case in cases
            if "future_window_results" in case
        ]
        evaluable = [
            result for result in matching
            if result.get("reference_speaker_top1_correct") is not None
        ]
        summary_rows.append({
            "future_window_tokens": "unbounded" if window is None else int(window),
            "case_count": len(matching),
            "cases_with_reference_candidate": sum(
                bool(row["candidate_target_present_any_context"])
                for row in matching
            ),
            "cases_top1_correct": sum(
                bool(row["reference_speaker_top1_correct"])
                for row in evaluable
            ),
            "top1_accuracy": (
                sum(bool(row["reference_speaker_top1_correct"]) for row in evaluable)
                / len(evaluable) if evaluable else None
            ),
        })

    output = {
        "schema_version": 1,
        "bundle": str(bundle_path),
        "ranking_mode": bundle.get("ranking_mode"),
        "logit_bias_scale": args.logit_bias_scale,
        "critical_breakpoints_enabled": args.critical_breakpoints,
        "replay_methodology": (
            "The saved trained ModernQA projection head re-scores captured "
            "contextual quote/mention embeddings; the output reports the "
            "maximum absolute logit reconstruction error against the original "
            "ModernQA per-context model logits. When --critical-breakpoints is "
            "set, every unique future-mention start distance is evaluated using "
            "compact per-case outputs. Each future window masks "
            "candidate mentions whose start token is more than that many tokens "
            "after the quote end; all prior candidates remain eligible. Each "
            "context uses its own softmax and the original cross-context rule "
            "selects the context with the greatest top-1 probability. ModernBERT "
            "contextual embeddings are not recomputed, so this isolates candidate "
            "future eligibility rather than changing encoder window boundaries."
        ),
        "future_window_summary": summary_rows,
        "missing_candidate_score_quote_indices": missing_score_ids,
        "cases": cases,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(output_path),
        "case_count": len(cases),
        "future_window_summary": summary_rows,
        "missing_candidate_score_quote_indices": missing_score_ids,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
