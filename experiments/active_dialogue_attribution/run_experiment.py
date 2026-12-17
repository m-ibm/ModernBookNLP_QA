#!/usr/bin/env python3
"""Leakage-free A/B/C experiments for active literary dialogue attribution."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from active_dialogue import (
    build_candidate_pools, build_character_identities, build_participant_states,
    build_quote_runs, extract_quote_evidence, rank_by_evidence, write_jsonl,
)
from run_experiment_helpers import (
    aligned_reference_targets, anonymous_identity, build_oracle_alternation,
    build_oracle_run_participants, build_run_quote_lists, candidate_source_only, chapter_metric_rows,
    evaluate_participant_detection, evaluate_retrieval, get_alignment,
    identity_score_map, is_named_target, load_book_dir, load_qa_audit,
    load_reference, make_ranker_predictions, map_quote_baseline, prediction_metrics,
    reference_identity_map, tune_viterbi_loco,
)
from active_dialogue import consolidate_qa_audit


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book-dir", type=Path, required=True,
                        help="Directory containing Book.tokens, Book.entities and Book.quotes")
    parser.add_argument("--reference-csv", type=Path, required=True,
                        help="Maintained book.csv; used only after A/B inference for evaluation")
    parser.add_argument("--qa-audit", type=Path, default=None,
                        help="Optional ModernQA qa_audit.jsonl with top-k scored candidates")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--local-radius", type=int, default=200)
    parser.add_argument("--reporting-window", type=int, default=20)
    parser.add_argument("--max-run-gap", type=int, default=250)
    parser.add_argument("--max-paragraph-gap", type=int, default=4)
    parser.add_argument("--history-quotes", type=int, default=6)
    parser.add_argument("--top-k", type=int, default=10,
                        help="Maximum stored QA candidates to consider per quote")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for path in (
        args.book_dir / "Book.tokens", args.book_dir / "Book.entities",
        args.book_dir / "Book.quotes", args.reference_csv,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    # A/B are built before the reference CSV is opened. This ordering is a
    # deliberate leakage barrier: reference labels cannot seed candidate pools,
    # participants, state, dialogue segmentation, or ranker features.
    tokens, token_objects, entities, entity_tuples, quotes = load_book_dir(args.book_dir)
    identity_by_entity, identity_labels, identity_diagnostics = build_character_identities(entities)
    evidence = extract_quote_evidence(
        tokens, entities, quotes, identity_by_entity,
        reporting_window=args.reporting_window,
        local_radius=args.local_radius,
    )
    run_ids = build_quote_runs(
        tokens, quotes,
        max_gap_tokens=args.max_run_gap,
        max_paragraph_gap=args.max_paragraph_gap,
    )
    qa_candidates, qa_context_diagnostics = load_qa_audit(args.qa_audit, consolidate_qa_audit)
    if args.top_k > 0:
        qa_candidates = {qi: rows[:args.top_k] for qi, rows in qa_candidates.items()}

    baseline_speakers = map_quote_baseline(quotes, entities, identity_by_entity)
    participant_states = build_participant_states(
        quotes, evidence, baseline_speakers, run_ids,
        history_quotes=args.history_quotes,
    )
    pools = build_candidate_pools(
        len(quotes), evidence, participant_states, qa_candidates, identity_by_entity
    )
    text_pools = candidate_source_only(pools, include_prediction_state=False)

    # Score aggregation and model top-1 use only the retained QA-audit logits.
    qa_scores, qa_top1 = identity_score_map(qa_candidates, identity_by_entity)
    quotes_by_run = build_run_quote_lists(run_ids)
    baseline_by_quote = {qi: identity for qi, identity in enumerate(baseline_speakers)}
    predictions, ranker_details = make_ranker_predictions(
        qa_scores, text_pools, participant_states, quotes_by_run, baseline_by_quote,
    )

    # Reference is read only now, after candidate retrieval and participant-state
    # construction are complete. All subsequent uses are explicitly evaluation.
    reference_rows = load_reference(args.reference_csv)
    alignment, alignment_summary = get_alignment(
        token_objects, entity_tuples, quotes, reference_rows,
    )
    target_rows = aligned_reference_targets(alignment)
    identity_to_reference, ambiguous_inferred, identity_map_diagnostics = reference_identity_map(
        entities, identity_by_entity, reference_rows,
    )

    chapters_by_quote = {
        qi: str(target_rows[qi].get("chapter") or "")
        for qi in target_rows
    }
    text_score_maps = {
        qi: {
            identity: float(item["model_logit"])
            for identity, item in pool.items()
            if item.get("model_logit") is not None
        }
        for qi, pool in enumerate(text_pools)
    }
    addressee_ids = {
        qi: set(state.get("current_addressees", []))
        for qi, state in enumerate(participant_states)
    }
    sequence_predictions, sequence_tuning = tune_viterbi_loco(
        quotes_by_run, text_score_maps, addressee_ids,
        target_rows, chapters_by_quote, identity_to_reference, reference_rows,
    )
    predictions["sequential_viterbi_chapter_heldout"] = sequence_predictions

    # An oracle-first-speaker baseline isolates the value of the initial turn
    # while keeping the prediction-derived participant pair unchanged.
    for run_id, qids in quotes_by_run.items():
        participants = set()
        for qi in qids:
            participants.update(participant_states[qi].get("text_participants", []))
        first_gold = target_rows.get(qids[0], {}).get("identity") if qids else None
        unique = sorted(x for x in participants if x)
        matching_first_ids = [
            identity for identity in unique
            if identity_to_reference.get(identity) == first_gold
        ]
        if len(unique) == 2 and matching_first_ids:
            # Oracle supplies the initial character; the actual prediction-side
            # identity representation is selected only among identities already
            # present in the prediction-derived participant pair.
            first_identity = matching_first_ids[0]
            other = unique[1] if unique[0] == first_identity else unique[0]
            for pos, qi in enumerate(qids):
                predictions.setdefault(
                    "alternation_oracle_first_predicted_participants", {}
                )[qi] = first_identity if pos % 2 == 0 else other
        else:
            predictions.setdefault(
                "alternation_oracle_first_predicted_participants", {}
            ).update({qi: None for qi in qids})

    oracle_run_participants = build_oracle_run_participants(
        run_ids, target_rows, reference_rows
    )
    predictions["alternation_oracle_participants_and_first"] = build_oracle_alternation(
        quotes_by_run, oracle_run_participants, target_rows
    )

    # A, B, C are now evaluated separately against the maintained reference.
    retrieval = evaluate_retrieval(pools, target_rows, identity_to_reference, reference_rows)
    participants = evaluate_participant_detection(
        participant_states, run_ids, target_rows, identity_to_reference, reference_rows,
    )
    prediction_summaries = {
        name: prediction_metrics(name, pred, target_rows, identity_to_reference, reference_rows)
        for name, pred in predictions.items()
    }
    chapter_rows = chapter_metric_rows(
        predictions, target_rows, chapters_by_quote, identity_to_reference, reference_rows,
    )

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Compact per-quote evidence audit. Include top 20 evidence-ranked entries
    # per quote; the complete candidate counts remain in summary metrics.
    audit_rows = []
    errors = []
    for qi, quote in enumerate(quotes):
        pool = pools[qi] if qi < len(pools) else {}
        ranked = rank_by_evidence(pool)
        state = participant_states[qi] if qi < len(participant_states) else {}
        target = target_rows.get(qi, {})
        target_identity = (
            target.get("identity")
            if target.get("status") == "aligned"
            and not anonymous_identity(target.get("identity", ""), reference_rows)
            else None
        )
        candidate_details = []
        for identity in ranked[:20]:
            item = pool[identity]
            candidate_details.append({
                "identity_id": identity,
                "display_label": identity_labels.get(identity, identity),
                "sources": sorted(item.get("sources", [])),
                "model_logit": item.get("model_logit"),
                "model_rank": item.get("model_rank"),
                "reference_identity_evaluation_only": identity_to_reference.get(identity),
                "evidence": item.get("evidence", [])[:5],
            })
        row = {
            "quote_index": qi,
            "run_id": run_ids[qi] if qi < len(run_ids) else None,
            "quote_start_token": quote["start"],
            "quote_end_token": quote["end"],
            "quote_text": quote.get("quote_text", ""),
            "candidate_count_all_sources": len(pool),
            "candidate_count_text_retrieved": sum(
                "modernbert_topk" not in item.get("sources", []) for item in pool.values()
            ),
            "participant_roles_and_state": state,
            "evidence_ranked_candidates_top20": candidate_details,
            "modernbert_top1_identity": qa_top1.get(qi),
            "book_quotes_baseline_identity": baseline_speakers[qi] if qi < len(baseline_speakers) else None,
            "predictions": {name: pred.get(qi) for name, pred in predictions.items()},
            "reference_alignment_status": target.get("status", "unmatched"),
            "reference_identity_evaluation_only": target_identity,
        }
        audit_rows.append(row)
        if target_identity:
            for method, pred in predictions.items():
                predicted_ref = identity_to_reference.get(pred.get(qi), "") if pred.get(qi) else ""
                if predicted_ref != target_identity and len(errors) < 500:
                    errors.append({
                        "quote_index": qi, "method": method,
                        "quote_text": quote.get("quote_text", ""),
                        "reference_identity": target_identity,
                        "predicted_identity": pred.get(qi),
                        "predicted_reference_identity": predicted_ref,
                    })

    write_jsonl(output_dir / "active_dialogue_quote_audit.jsonl", audit_rows)
    with (output_dir / "active_dialogue_metrics_by_chapter.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        if chapter_rows:
            writer = csv.DictWriter(fh, fieldnames=list(chapter_rows[0]))
            writer.writeheader()
            writer.writerows(chapter_rows)
    with (output_dir / "active_dialogue_method_errors.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        if errors:
            writer = csv.DictWriter(fh, fieldnames=list(errors[0]))
            writer.writeheader()
            writer.writerows(errors)

    summary = {
        "experiment": "active dialogue attribution A/B/C",
        "reference_is_evaluation_only": True,
        "reference_limitation": (
            "The maintained book.csv is a project reference, not independently "
            "adjudicated gold; results are within-book diagnostics."
        ),
        "inputs": {
            "book_dir": str(args.book_dir), "reference_csv": str(args.reference_csv),
            "qa_audit": str(args.qa_audit) if args.qa_audit else None,
            "token_count": len(tokens), "entity_count": len(entities),
            "quote_count": len(quotes), "quotes_with_qa_audit": len(qa_candidates),
        },
        "configuration": {
            "local_radius_tokens": args.local_radius,
            "reporting_window_tokens": args.reporting_window,
            "structure_only_run_max_gap_tokens": args.max_run_gap,
            "structure_only_run_max_paragraph_gap": args.max_paragraph_gap,
            "participant_history_quotes": args.history_quotes,
            "qa_top_k_limit": args.top_k,
        },
        "leakage_controls": {
            "candidate_and_participant_features_built_before_reference_loaded": True,
            "reference_used_in_candidate_construction": False,
            "reference_used_in_participant_state": False,
            "reference_used_in_ranker_features": False,
            "reference_used_for_transition_hyperparameter_selection_only_on_training_chapters": True,
        },
        "identity_diagnostics": identity_diagnostics,
        "identity_evaluation_mapping": identity_map_diagnostics,
        "alignment": alignment_summary,
        "A_candidate_retrieval": retrieval,
        "B_active_participant_detection": participants,
        "C_speaker_selection": {
            "methods": prediction_summaries,
            "transition_tuning": sequence_tuning,
            "alternation_definitions": {
                "prediction_seeded": "first quote's saved ModernBERT top-1 prediction seeds strict alternation between the two prediction-derived participants",
                "oracle_first_predicted_participants": "reference identity for first quote only; participants remain prediction-derived",
                "oracle_participants_and_first": "reference-derived two-speaker participant set and reference first speaker; upper bound only",
            },
            "model_score_scope": (
                "ModernBERT ranking uses the winning context from the supplied top-k QA audit. "
                "Candidates outside that stored top-k are not scored or assigned fabricated logits."
            ),
        },
        "artifacts": {
            "active_dialogue_quote_audit.jsonl": "Compact quote-level candidate, provenance, participant and decision audit.",
            "active_dialogue_metrics_by_chapter.csv": "Per-method chapter metrics.",
            "active_dialogue_method_errors.csv": "Up to 500 quote-level prediction errors.",
        },
        "limitations": [
            "The QA audit includes only its stored top-k candidates; retrieval outside that set is measured for A but cannot be scored by ModernBERT in C.",
            "Quote runs are structure-only approximations using chapter, gap and paragraph boundaries, not manually annotated conversation boundaries.",
            "The oracle participant set and oracle-first-speaker method are upper bounds and must not be interpreted as deployable predictions.",
            "The maintained reference contains no independent addressee labels; addressee detection is audited by provenance and separation, not gold addressee accuracy.",
            "Character identity clustering is conservative: unanchored and conflicted mentions remain mention-local.",
        ],
    }
    (output_dir / "active_dialogue_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Active dialogue attribution experiments (A/B/C)", "",
        f"- Quotes: {len(quotes):,}; aligned reference quotes: {alignment_summary.get('aligned_reference_quotes', 0):,}.",
        f"- Quotes with saved ModernQA top-k scores: {len(qa_candidates):,}.",
        "",
        "The maintained reference is used only for evaluation and is not independently adjudicated gold.",
        "",
        "## A — Candidate retrieval", "",
        "| Candidate pool | n | Speaker recall | Recall@1 | Recall@5 | Mean candidates | Median | P95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metric in retrieval["overall"].items():
        lines.append(
            f"| {name} | {metric['named_aligned_quotes']} "
            f"| {100*metric['speaker_in_pool_recall']:.2f}% "
            f"| {100*metric['recall_at_k']['1']:.2f}% "
            f"| {100*metric['recall_at_k']['5']:.2f}% "
            f"| {metric['candidate_count_mean']:.1f} "
            f"| {metric['candidate_count_median']} "
            f"| {metric['candidate_count_p95']} |"
        )
    lines.extend([
        "", "Recall@K is based on transparent evidence-source ranking, not ModernBERT scoring.",
        "", "## B — Active-participant detection", "",
        "| Method | Quotes | Precision | Recall | F1 | Exact set | Current speaker included |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for label, metric in (
        ("Text-derived", participants["text_derived"]),
        ("Prediction-seeded", participants["prediction_seeded"]),
    ):
        lines.append(
            f"| {label} | {metric['quotes_evaluated']} "
            f"| {100*metric['participant_precision_micro']:.2f}% "
            f"| {100*metric['participant_recall_micro']:.2f}% "
            f"| {100*metric['participant_f1_micro']:.2f}% "
            f"| {100*metric['participant_exact_set_accuracy']:.2f}% "
            f"| {100*metric['current_speaker_in_predicted_set']:.2f}% |"
        )
    lines.extend([
        "", "Participant-set reference is an oracle ceiling: distinct named reference speakers within structure-only quote runs. There are no independently labelled addressees.",
        "", "## C — Speaker selection", "",
        "| Method | Quotes | Coverage | Accuracy (all) | Accuracy (covered) | B³ F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, metric in prediction_summaries.items():
        lines.append(
            f"| {name} | {metric['named_aligned_quotes']} "
            f"| {100*metric['coverage']:.2f}% "
            f"| {100*metric['speaker_accuracy_all_aligned']:.2f}% "
            f"| {100*metric['speaker_accuracy_when_covered']:.2f}% "
            f"| {100*metric['b3_f1']:.2f}% |"
        )
    lines.extend([
        "",
        "Prediction-seeded alternation starts with ModernBERT's top-1 prediction. Oracle-first alternation uses the reference first speaker but keeps predicted participants. Oracle-participants-and-first uses both reference-derived participants and first speaker; this is an explicit upper bound.",
        "",
        "## Limitations", "",
        "- Candidate and participant construction is reference-blind.",
        "- ModernBERT scores are limited to the top-k candidates present in the supplied audit; no missing scores are imputed.",
        "- Structural quote runs are approximate, not manually verified scenes.",
        "- Results are within-book diagnostics and do not establish cross-book generalization.",
        "",
        "See active_dialogue_quote_audit.jsonl for provenance and active_dialogue_summary.json for the full machine-readable report.",
    ])
    (output_dir / "active_dialogue_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "output_dir": str(output_dir),
        "aligned_quotes": alignment_summary.get("aligned_reference_quotes", 0),
        "candidate_retrieval": retrieval["overall"],
        "participant_detection": {
            "text_derived": participants["text_derived"],
            "prediction_seeded": participants["prediction_seeded"],
        },
        "speaker_methods": prediction_summaries,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
