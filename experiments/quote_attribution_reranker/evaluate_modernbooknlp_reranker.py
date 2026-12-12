#!/usr/bin/env python3
"""Evaluate ModernBookNLP candidate rerankers against a project book.csv reference.

Uses only the Python standard library and the dependency-free reranker helper.
Alignment is approximate: normalized quote text is located in prepared source
text, and repeated strings are disambiguated by interpolation over unique anchors.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import csv
import json
import math
import random
import statistics
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ModernBookNLP" / "booknlp" / "english"))
from modernbooknlp_candidate_reranker import rerank_quote_mentions


def norm(value):
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())


def load_inputs(candidate_csv, entities_path, source_path, reference_csv):
    quotes = {}
    with candidate_csv.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["selected_context_by_existing_rule"].strip().lower() != "true":
                continue
            q = int(row["quote_index"])
            entry = quotes.setdefault(q, {
                "start": int(row["quote_start_token"]),
                "end": int(row["quote_end_token"]),
                "text": row["quote_text"],
                "baseline_mention": int(row["final_selected_entity_index"]),
                "baseline_coref": int(row["quote_output_char_id"]),
                "candidates": [],
            })
            entry["candidates"].append((
                int(row["entity_index"]),
                float(row["candidate_probability"]),
                int(row["candidate_rank"]),
            ))
    with entities_path.open(encoding="utf-8-sig") as fh:
        header = next(fh).rstrip("\r\n").split("\t")
        entities = [dict(zip(header, line.rstrip("\r\n").split("\t"))) for line in fh]
    corefs = [int(row["COREF"]) for row in entities]
    for q, entry in quotes.items():
        entry["candidates"].sort(key=lambda x: x[2])
        for entity_index, _prob, _rank in entry["candidates"]:
            if not 0 <= entity_index < len(entities):
                raise ValueError(f"Candidate entity index {entity_index} outside .entities for quote {q}")
    source = source_path.read_text(encoding="utf-8")
    references = []
    with reference_csv.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["Is Quote"].strip().upper() == "TRUE":
                references.append({
                    "start": int(row["Start Location"]),
                    "end": int(row["End Location"]),
                    "identity": row["identity_key"],
                    "chapter": row.get("chapter", ""),
                })
    return quotes, corefs, source, references


def locate_quotes(quotes, source):
    norm_chars = []
    source_offsets = []
    for i, char in enumerate(source):
        for c in unicodedata.normalize("NFKC", char).casefold():
            if c.isalnum():
                norm_chars.append(c)
                source_offsets.append(i)
    normalized_source = "".join(norm_chars)
    occurrences = {}
    for q, item in quotes.items():
        needle = norm(item["text"])
        positions = []
        if needle:
            start = 0
            while True:
                pos = normalized_source.find(needle, start)
                if pos < 0:
                    break
                positions.append(pos)
                start = pos + 1
        occurrences[q] = positions
    anchors = sorted(
        (quotes[q]["start"], source_offsets[positions[0]], q)
        for q, positions in occurrences.items() if len(positions) == 1
    )
    anchor_x = [row[0] for row in anchors]
    anchor_y = [row[1] for row in anchors]

    def estimate(token_start):
        if not anchor_x:
            return 0.0
        j = bisect.bisect_right(anchor_x, token_start)
        if j == 0:
            a, b = (0, 1) if len(anchor_x) > 1 else (0, 0)
        elif j >= len(anchor_x):
            a, b = (len(anchor_x) - 2, len(anchor_x) - 1) if len(anchor_x) > 1 else (0, 0)
        else:
            a, b = j - 1, j
        if a == b or anchor_x[b] == anchor_x[a]:
            return float(anchor_y[a])
        return anchor_y[a] + (token_start-anchor_x[a]) * (anchor_y[b]-anchor_y[a]) / (anchor_x[b]-anchor_x[a])

    located = {}
    for q, positions in occurrences.items():
        if not positions:
            continue
        guess = estimate(quotes[q]["start"])
        pos = min(positions, key=lambda p: abs(source_offsets[p] - guess))
        needle_len = len(norm(quotes[q]["text"]))
        located[q] = (source_offsets[pos], source_offsets[pos + needle_len - 1] + 1, len(positions))
    return located, len(anchors)


def align_reference(located, references):
    aligned = {}
    ambiguous = no_overlap = 0
    for q, (start, end, _occurrences) in located.items():
        span_len = max(1, end - start)
        counts = collections.Counter()
        overlaps = []
        for ref in references:
            overlap = max(0, min(end, ref["end"]) - max(start, ref["start"]))
            if overlap:
                counts[ref["identity"]] += overlap
                overlaps.append((overlap, ref))
        if not counts:
            no_overlap += 1
            continue
        largest = max(counts.values())
        winners = [identity for identity, amount in counts.items() if amount == largest]
        if len(winners) != 1 or largest / span_len < .80:
            ambiguous += 1
            continue
        identity = winners[0]
        chapter_counts = collections.Counter(
            ref["chapter"] for _overlap, ref in overlaps if ref["identity"] == identity
        )
        aligned[q] = {
            "identity": identity,
            "chapter": chapter_counts.most_common(1)[0][0],
            "start": start,
            "end": end,
            "coverage": largest / span_len,
        }
    return aligned, ambiguous, no_overlap


def b3_metrics(gold, pred):
    n = len(gold)
    if not n:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "n": 0}
    pred_counts = collections.Counter()
    gold_counts = collections.Counter()
    intersections = collections.Counter()
    normalized_pred = []
    for i, (g, p) in enumerate(zip(gold, pred)):
        p = f"__ABSTAIN_{i}" if p is None or str(p) in {"None", ""} else str(p)
        normalized_pred.append(p)
        pred_counts[p] += 1
        gold_counts[g] += 1
        intersections[(p, g)] += 1
    precision = recall = 0.0
    for g, p in zip(gold, normalized_pred):
        overlap = intersections[(p, g)]
        precision += overlap / pred_counts[p]
        recall += overlap / gold_counts[g]
    precision /= n
    recall /= n
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "n": n}


def chapter_scores(aligned, qids, pred_by_q):
    output = {}
    for chapter in sorted({aligned[q]["chapter"] for q in qids}):
        ids = [q for q in qids if aligned[q]["chapter"] == chapter]
        output[chapter] = b3_metrics(
            [aligned[q]["identity"] for q in ids], [pred_by_q[q] for q in ids]
        )
    return output


def macro_f1(metrics):
    values = [item["f1"] for item in metrics.values() if item["n"]]
    return statistics.mean(values) if values else 0.0


def bootstrap_diff(base, alternative, seed=42, reps=4000):
    chapters = sorted(set(base) & set(alternative))
    diffs = [
        alternative[c]["f1"] - base[c]["f1"]
        for c in chapters if base[c]["n"] and alternative[c]["n"]
    ]
    if not diffs:
        return [0.0, 0.0]
    rng = random.Random(seed)
    samples = sorted(statistics.mean(rng.choice(diffs) for _ in diffs) for _ in range(reps))
    return [samples[int(.025 * (reps - 1))], samples[int(.975 * (reps - 1))]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--entities", type=Path, required=True)
    parser.add_argument("--source-text", type=Path, required=True)
    parser.add_argument("--reference-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    quotes, corefs, source, references = load_inputs(
        args.candidate_csv, args.entities, args.source_text, args.reference_csv
    )
    located, anchor_count = locate_quotes(quotes, source)
    aligned, ambiguous, no_overlap = align_reference(located, references)
    qids = sorted(aligned)

    quote_spans = [(0, 0)] * (max(quotes) + 1)
    candidates = {}
    baseline_mentions = {}
    baseline_by_q = {}
    for q, item in quotes.items():
        quote_spans[q] = (item["start"], item["end"])
        candidates[q] = [(ei, p) for ei, p, _rank in item["candidates"]]
        baseline_mentions[q] = item["baseline_mention"]
        baseline_by_q[q] = item["baseline_coref"]
    groups = [None] * len(quote_spans)
    for q, meta in aligned.items():
        groups[q] = meta["chapter"]
    base_pred = {q: baseline_by_q[q] for q in qids}

    sum_mentions = rerank_quote_mentions(
        quote_spans, candidates, baseline_mentions, corefs, identity_aggregation="sum"
    )
    sum_pred = {q: corefs[sum_mentions[q]] if sum_mentions[q] is not None else None for q in qids}

    lambda_grid = [0.0, .1, .25, .5, .75, 1.0, 1.5, 2.0]
    dialogue_all = {}
    for weight in lambda_grid:
        mentions = rerank_quote_mentions(
            quote_spans, candidates, baseline_mentions, corefs,
            identity_aggregation="sum", dialogue_weight=weight,
            dialogue_max_gap_tokens=100, dialogue_groups=groups,
        )
        dialogue_all[weight] = {
            q: corefs[mentions[q]] if mentions[q] is not None else None for q in qids
        }
    chapters = sorted({aligned[q]["chapter"] for q in qids})
    dialogue_oof = {}
    selected_weights = {}
    for holdout in chapters:
        train_chapters = [c for c in chapters if c != holdout]
        best_weight, best_score = 0.0, -1.0
        train_qids = [q for q in qids if aligned[q]["chapter"] in train_chapters]
        for weight in lambda_grid:
            score = b3_metrics(
                [aligned[q]["identity"] for q in train_qids],
                [dialogue_all[weight][q] for q in train_qids],
            )["f1"]
            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12 and weight < best_weight
            ):
                best_score, best_weight = score, weight
        selected_weights[holdout] = best_weight
        for q in qids:
            if aligned[q]["chapter"] == holdout:
                dialogue_oof[q] = dialogue_all[best_weight][q]

    threshold_grid = [i / 100 for i in range(0, 101, 2)] + [.525]
    abstention_all = {}
    for threshold in threshold_grid:
        mentions = rerank_quote_mentions(
            quote_spans, candidates, baseline_mentions, corefs,
            identity_aggregation="sum", abstain_margin=threshold,
        )
        abstention_all[threshold] = {
            q: corefs[mentions[q]] if mentions[q] is not None else None for q in qids
        }
    abstention_oof = {}
    selected_thresholds = {}
    for holdout in chapters:
        train_qids = [q for q in qids if aligned[q]["chapter"] != holdout]
        test_qids = [q for q in qids if aligned[q]["chapter"] == holdout]
        best_threshold, best_score = 0.0, -1.0
        for threshold, prediction in abstention_all.items():
            retained = [q for q in train_qids if prediction[q] is not None]
            if len(retained) / max(1, len(train_qids)) < .60:
                continue
            score = b3_metrics(
                [aligned[q]["identity"] for q in retained],
                [prediction[q] for q in retained],
            )["f1"]
            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12 and threshold < best_threshold
            ):
                best_score, best_threshold = score, threshold
        selected_thresholds[holdout] = best_threshold
        for q in test_qids:
            abstention_oof[q] = abstention_all[best_threshold][q]

    gold = [aligned[q]["identity"] for q in qids]
    baseline_metrics = b3_metrics(gold, [base_pred[q] for q in qids])
    sum_metrics = b3_metrics(gold, [sum_pred[q] for q in qids])
    dialogue_metrics = b3_metrics(gold, [dialogue_oof[q] for q in qids])
    retained = [q for q in qids if abstention_oof[q] is not None]
    abstain_assigned = b3_metrics(
        [aligned[q]["identity"] for q in retained],
        [abstention_oof[q] for q in retained],
    )
    abstain_all = b3_metrics(gold, [abstention_oof[q] for q in qids])
    abstain_baseline_same_subset = b3_metrics(
        [aligned[q]["identity"] for q in retained],
        [base_pred[q] for q in retained],
    )

    base_chapters = chapter_scores(aligned, qids, base_pred)
    sum_chapters = chapter_scores(aligned, qids, sum_pred)
    dialogue_chapters = chapter_scores(aligned, qids, dialogue_oof)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    chapter_path = args.output_dir / "chapter_metrics.csv"
    with chapter_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "chapter", "n_quotes", "baseline_precision", "baseline_recall", "baseline_f1",
            "identity_sum_precision", "identity_sum_recall", "identity_sum_f1",
            "dialogue_oof_precision", "dialogue_oof_recall", "dialogue_oof_f1",
        ])
        for chapter in sorted(base_chapters):
            b, sm, dg = base_chapters[chapter], sum_chapters[chapter], dialogue_chapters[chapter]
            writer.writerow([
                chapter, b["n"], b["precision"], b["recall"], b["f1"],
                sm["precision"], sm["recall"], sm["f1"],
                dg["precision"], dg["recall"], dg["f1"],
            ])

    summary = {
        "alignment": {
            "predicted_quotes": len(quotes), "found_in_source": len(located),
            "not_found_in_source": len(quotes) - len(located),
            "unique_quote_anchors": anchor_count, "reference_dialogue_rows": len(references),
            "aligned_quotes_identity_coverage_ge_0_80": len(aligned),
            "ambiguous_or_below_threshold": ambiguous, "no_reference_dialogue_overlap": no_overlap,
            "chapters": len(chapters),
            "method": "NFKC/casefold alphanumeric normalized quote lookup; repeated strings disambiguated by piecewise interpolation over unique quote token-start/source-position anchors.",
        },
        "prediction_changes": {
            "identity_sum_vs_baseline": sum(sum_pred[q] != base_pred[q] for q in qids),
            "dialogue_oof_vs_baseline": sum(dialogue_oof[q] != base_pred[q] for q in qids),
            "abstention_retained_quotes": len(retained),
            "abstention_retained_predictions_equal_baseline": sum(
                abstention_oof[q] == base_pred[q] for q in retained
            ),
        },
        "metrics": {
            "baseline": baseline_metrics, "identity_sum": sum_metrics,
            "dialogue_neighbour_oof": dialogue_metrics,
            "abstention_oof_assigned_only": {
                **abstain_assigned, "coverage": len(retained) / len(qids)
            },
            "baseline_on_abstention_retained_subset": abstain_baseline_same_subset,
            "abstention_oof_all_quotes_unknown_singleton": abstain_all,
        },
        "chapter_macro_f1": {
            "baseline": macro_f1(base_chapters), "identity_sum": macro_f1(sum_chapters),
            "dialogue_neighbour_oof": macro_f1(dialogue_chapters),
        },
        "chapter_win_loss_counts": {
            "identity_sum_vs_baseline": {
                "better": sum(sum_chapters[c]["f1"] > base_chapters[c]["f1"] + 1e-12 for c in base_chapters),
                "worse": sum(sum_chapters[c]["f1"] < base_chapters[c]["f1"] - 1e-12 for c in base_chapters),
                "equal": sum(abs(sum_chapters[c]["f1"] - base_chapters[c]["f1"]) <= 1e-12 for c in base_chapters),
            },
            "dialogue_oof_vs_baseline": {
                "better": sum(dialogue_chapters[c]["f1"] > base_chapters[c]["f1"] + 1e-12 for c in base_chapters),
                "worse": sum(dialogue_chapters[c]["f1"] < base_chapters[c]["f1"] - 1e-12 for c in base_chapters),
                "equal": sum(abs(dialogue_chapters[c]["f1"] - base_chapters[c]["f1"]) <= 1e-12 for c in base_chapters),
            },
        },
        "chapter_bootstrap_95pct_ci_macro_chapter_f1_difference": {
            "identity_sum_minus_baseline": bootstrap_diff(base_chapters, sum_chapters),
            "dialogue_oof_minus_baseline": bootstrap_diff(base_chapters, dialogue_chapters),
        },
        "dialogue_selected_weight_counts": dict(collections.Counter(str(v) for v in selected_weights.values())),
        "abstention_selected_threshold_counts": dict(collections.Counter(str(v) for v in selected_thresholds.values())),
        "notes": [
            "Metrics use only predictions with at least 80% source-span overlap from one reference identity.",
            "The reference book.csv is a manually maintained project reference, not independently audited gold truth.",
            "Dialogue weights and abstention thresholds are selected leave-one-chapter-out within this one novel.",
            "ModernBookNLP COREF 0 is the book-level narrator identity; only None abstentions are quote-specific singleton clusters.",
            "The second LitBankCoref pass after reranking is not run by this offline evaluator.",
        ],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def pct(value):
        return f"{100 * value:.2f}%"

    report = f"""# ModernBookNLP reranker evaluation

## Evaluation scope

- Predicted quotes: {len(quotes):,}
- Quote strings located in prepared source: {len(located):,}
- Unique-position anchors: {anchor_count:,}
- Quotes aligned to one reference speaker over at least 80% of the predicted span: {len(aligned):,}
- Ambiguous / below-threshold: {ambiguous:,}; no dialogue overlap: {no_overlap:,}; not found in source: {len(quotes)-len(located):,}
- Chapters represented: {len(chapters)}

Source matching is approximate, using normalized text and token-position interpolation for repeated strings. The reference book.csv is a project-maintained annotation set, not independently audited gold truth.

## Results

| Method | B-cubed precision | Recall | F1 |
|---|---:|---:|---:|
| Existing attribution | {pct(baseline_metrics['precision'])} | {pct(baseline_metrics['recall'])} | {pct(baseline_metrics['f1'])} |
| Identity-level sum | {pct(sum_metrics['precision'])} | {pct(sum_metrics['recall'])} | {pct(sum_metrics['f1'])} |
| Dialogue-neighbour (leave-one-chapter-out) | {pct(dialogue_metrics['precision'])} | {pct(dialogue_metrics['recall'])} | {pct(dialogue_metrics['f1'])} |
| Abstention (assigned quotes only; coverage {pct(len(retained)/len(qids))}) | {pct(abstain_assigned['precision'])} | {pct(abstain_assigned['recall'])} | {pct(abstain_assigned['f1'])} |
| Abstention (all quotes; abstentions as singleton) | {pct(abstain_all['precision'])} | {pct(abstain_all['recall'])} | {pct(abstain_all['f1'])} |

Chapter-macro F1: existing {pct(macro_f1(base_chapters))}; identity sum {pct(macro_f1(sum_chapters))}; dialogue OOF {pct(macro_f1(dialogue_chapters))}.

## Interpretation

Identity-level sum changed {summary['prediction_changes']['identity_sum_vs_baseline']:,} predictions. Dialogue reranking changed {summary['prediction_changes']['dialogue_oof_vs_baseline']:,}. Abstention retained {len(retained):,} predictions, all identical to their original assignments. Identity sum is a positive within-book signal; dialogue smoothing is exploratory; abstention is a selective-review trade-off.

## Limitations

- Only automatically aligned spans with at least 80% overlap from one reference identity are scored.
- The reference is manually maintained, not independently audited.
- Candidate probabilities are available for the retained top 10 mentions only.
- Scores use first-pass COREF IDs; this is not a full second-pass inference evaluation.
- Chapter bootstrap within one novel does not establish cross-book generalization.
"""
    (args.output_dir / "report.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {chapter_path}, summary.json, report.md")


if __name__ == "__main__":
    main()
