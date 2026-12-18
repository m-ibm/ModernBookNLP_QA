"""Input and evaluation helpers for active-dialogue attribution experiments."""
from __future__ import annotations

import csv
import itertools
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from oracle_speaker_ablation import (
    build_identity_aliases, build_oracle_speaker_map, entity_alias_keys, load_reference,
)
from active_dialogue import (
    alternation_predictions, clean_coref, norm, rank_by_evidence, viterbi_sequence,
)


def read_tsv(path: Path) -> list[dict[str, str]]:
    # BookNLP TSV fields may contain literal ASCII quote tokens (for example
    # a standalone double-quote token). Treating those as CSV quoting syntax can make
    # DictReader consume tabs/newlines inside a field and silently merge rows,
    # which looks like large gaps in token_ID_within_document. These exports
    # are tab-delimited records, not CSV-quoted records.
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def first_value(row: Mapping[str, Any], names: Sequence[str], default: Any = "") -> Any:
    for name in names:
        if name in row and row[name] not in (None, ""):
            return row[name]
    return default


def as_int(value: Any, default: int | None = None) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def load_book_dir(book_dir: Path):
    token_rows = read_tsv(book_dir / "Book.tokens")
    entity_rows = read_tsv(book_dir / "Book.entities")
    quote_rows = read_tsv(book_dir / "Book.quotes")
    tokens = []
    chapter = 0
    for row in token_rows:
        token_id = as_int(first_value(row, ("token_ID_within_document", "token_id", "token_ID")))
        if token_id is None:
            raise ValueError("Book.tokens is missing a recognised token-ID column")
        text = str(first_value(row, ("word", "text", "token")))
        if text == "NEWCHAPTERABC" or text.startswith("NEWCHAPTERABC"):
            chapter += 1
        tokens.append({
            "token_id": token_id, "text": text,
            "lemma": str(first_value(row, ("lemma",), text)).casefold(),
            "pos": str(first_value(row, ("POS_tag", "pos", "upos"))).upper(),
            "deprel": str(first_value(row, ("dependency_relation", "deprel"))).casefold(),
            "dephead": as_int(first_value(row, ("syntactic_head_ID", "dephead", "head")), token_id),
            "sentence_id": as_int(first_value(row, ("sentence_ID", "sentence_id")), 0),
            "paragraph_id": as_int(first_value(row, ("paragraph_ID", "paragraph_id")), 0),
            "startByte": as_int(first_value(row, ("byte_onset", "startByte", "start_char")), 0),
            "endByte": as_int(first_value(row, ("byte_offset", "endByte", "end_char")), 0),
            "chapter": chapter, "inQuote": False,
        })
    # Source token IDs are normally contiguous, but some valid BookNLP/
    # ModernBookNLP exports start at a nonzero offset. Normalize the entire
    # coordinate system together because the oracle alignment helper indexes
    # token objects by token ID and quote/entity spans use the same IDs.
    source_ids = [x["token_id"] for x in tokens]
    if not source_ids:
        raise ValueError(f"No token rows found in {book_dir / 'Book.tokens'}")
    duplicate_ids = sorted(
        token_id for token_id, count in Counter(source_ids).items() if count > 1
    )
    if duplicate_ids:
        raise ValueError(
            "Book.tokens contains duplicate token IDs; examples: "
            + ", ".join(map(str, duplicate_ids[:10]))
        )
    source_ids = sorted(source_ids)
    source_min, source_max = source_ids[0], source_ids[-1]
    expected_count = source_max - source_min + 1
    if len(source_ids) != expected_count:
        present = set(source_ids)
        missing_ids = [
            value for value in range(source_min, source_max + 1)
            if value not in present
        ][:10]
        raise ValueError(
            "Book.tokens token IDs are not contiguous. "
            f"Observed {len(source_ids)} IDs from {source_min} to {source_max}; "
            f"missing examples: {missing_ids}. Refusing to silently lose or "
            "misalign token spans."
        )

    token_id_map = {source_id: source_id - source_min for source_id in source_ids}
    for token in tokens:
        original_id = token["token_id"]
        original_head = token["dephead"]
        token["token_id"] = token_id_map[original_id]
        # A self-headed root and all ordinary dependency heads are remapped.
        # Unknown/sentinel heads are made self-headed rather than accidentally
        # pointing at a real token after the coordinate shift.
        token["dephead"] = token_id_map.get(original_head, token["token_id"])
    tokens.sort(key=lambda x: x["token_id"])
    token_by_id = {x["token_id"]: x for x in tokens}

    entities = []
    for row in entity_rows:
        start = as_int(first_value(row, ("start_token", "start", "start_token_id")))
        end = as_int(first_value(row, ("end_token", "end", "end_token_id")))
        if (
            start is None or end is None or end < start
            or start not in token_id_map or end not in token_id_map
        ):
            continue
        start, end = token_id_map[start], token_id_map[end]
        prop = str(first_value(row, ("prop", "proper"))).upper()
        cat = str(first_value(row, ("cat", "ner_cat", "category"))).upper()
        if not cat:
            category = str(first_value(row, ("category", "type"))).upper()
            if "_" in category:
                prop, cat = category.split("_", 1)
        entities.append({
            "start": start, "end": end, "prop": prop, "cat": cat,
            "text": str(first_value(row, ("text", "mention", "mention_phrase"))),
            "coref": clean_coref(first_value(row, ("COREF", "coref", "entity_id"))),
            "is_quoted": False,
        })

    quotes = []
    for row in quote_rows:
        start = as_int(first_value(row, ("quote_start", "start_token", "start")))
        end = as_int(first_value(row, ("quote_end", "end_token", "end")))
        if start is None or end is None or end < start:
            continue
        if start not in token_id_map or end not in token_id_map:
            raise ValueError(
                f"Book.quotes span {start}:{end} references token IDs absent "
                "from Book.tokens"
            )
        mention_start = as_int(first_value(row, ("mention_start",)))
        mention_end = as_int(first_value(row, ("mention_end",)))
        quotes.append({
            "start": token_id_map[start], "end": token_id_map[end],
            "quote_text": str(first_value(row, ("quote", "quote_text", "text"))),
            "mention_start": token_id_map.get(mention_start),
            "mention_end": token_id_map.get(mention_end),
            "mention_phrase": str(first_value(row, ("mention_phrase",))),
            "char_id": clean_coref(first_value(row, ("char_id",))),
        })
    quotes.sort(key=lambda x: (x["start"], x["end"]))
    for q in quotes:
        if q["start"] not in token_by_id or q["end"] not in token_by_id:
            raise ValueError(f"Quote span {q['start']}:{q['end']} missing from Book.tokens")
        for ti in range(q["start"], q["end"] + 1):
            token_by_id[ti]["inQuote"] = True
    for e in entities:
        e["is_quoted"] = any(e["start"] <= q["end"] and e["end"] >= q["start"] for q in quotes)

    token_objects = [
        SimpleNamespace(
            token_id=t["token_id"], startByte=t["startByte"], endByte=t["endByte"],
            inQuote=t["inQuote"], text=t["text"], sentence_id=t["sentence_id"],
            paragraph_id=t["paragraph_id"], lemma=t["lemma"], pos=t["pos"],
            deprel=t["deprel"], dephead=t["dephead"],
        )
        for t in tokens
    ]
    entity_tuples = [
        (e["start"], e["end"], f'{e["prop"]}_{e["cat"]}'.strip("_"), e["text"])
        for e in entities
    ]
    return tokens, token_objects, entities, entity_tuples, quotes


def load_qa_audit(path: Path | None, consolidate):
    if path is None:
        return {}, {}
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid QA audit JSONL at {path}:{line_no}: {exc}") from exc
    return consolidate(rows)


def map_quote_baseline(quotes, entities, identity_by_entity):
    by_span = defaultdict(list)
    for i, e in enumerate(entities):
        by_span[(int(e["start"]), int(e["end"]))].append(i)
    result = []
    for q in quotes:
        matches = by_span.get((q.get("mention_start"), q.get("mention_end")), [])
        result.append(identity_by_entity[matches[0]] if len(matches) == 1 else None)
    return result


def get_alignment(token_objects, entity_tuples, quotes, reference_rows):
    spans = [(int(q["start"]), int(q["end"])) for q in quotes]
    _oracle, alignment, summary = build_oracle_speaker_map(
        list(token_objects), list(entity_tuples), spans,
        list(reference_rows), [None] * len(spans),
    )
    return alignment, summary


def aligned_reference_targets(alignment):
    return {
        int(r["quote_index"]): {
            "identity": str(r.get("reference_identity") or ""),
            "chapter": str(r.get("chapter") or ""),
            "status": str(r.get("reference_overlap_status") or ""),
        }
        for r in alignment
    }


def anonymous_identity(identity, reference_rows):
    key = norm(identity)
    if not key or key.startswith(("anonymous", "unknown", "unidentified", "narrator")):
        return True
    rows = [r for r in reference_rows if str(r.get("identity")) == identity]
    return any(norm(r.get("expected_speaker")) in {"anonymous", "unknown", "unidentified"} for r in rows)


def reference_identity_map(entities, identity_by_entity, reference_rows):
    _aliases, alias_to_ids = build_identity_aliases(list(reference_rows))
    by_inferred = defaultdict(set)
    ambiguous_mentions = 0
    for i, entity in enumerate(entities):
        if str(entity.get("cat", "")).upper() != "PER":
            continue
        inferred = identity_by_entity[i] if i < len(identity_by_entity) else ""
        if not inferred:
            continue
        matches = set()
        for alias in entity_alias_keys(entity.get("text", "")):
            matches.update(alias_to_ids.get(alias, set()))
        if len(matches) == 1:
            by_inferred[inferred].update(matches)
        elif len(matches) > 1:
            ambiguous_mentions += 1
    unique = {k: next(iter(v)) for k, v in by_inferred.items() if len(v) == 1}
    ambiguous = {k for k, v in by_inferred.items() if len(v) > 1}
    return unique, ambiguous, {
        "uniquely_mapped_inferred_identities": len(unique),
        "ambiguous_inferred_identities": len(ambiguous),
        "ambiguous_entity_alias_mentions": ambiguous_mentions,
        "mapping_rule": "unique exact/article-stripped reference alias; evaluation only",
    }


def identity_score_map(qa_candidates, identity_by_entity):
    scores, top1 = {}, {}
    for qi, candidates in qa_candidates.items():
        by_identity = {}
        for candidate in sorted(candidates, key=lambda c: int(c.get("rank", 10**9))):
            ei = as_int(candidate.get("entity_index"))
            if ei is None or not (0 <= ei < len(identity_by_entity)):
                continue
            identity = identity_by_entity[ei]
            if not identity:
                continue
            try:
                value = float(candidate.get("model_logit", candidate.get("logit")))
            except (TypeError, ValueError):
                continue
            by_identity[identity] = max(value, by_identity.get(identity, -math.inf))
        if by_identity:
            scores[qi] = by_identity
            top1[qi] = max(by_identity, key=by_identity.get)
    return scores, top1


def candidate_source_only(pools, include_prediction_state=True):
    output = []
    excluded = {"modernbert_topk", "current_addressee"}
    if not include_prediction_state:
        excluded.add("prediction_only_state")
    for pool in pools:
        filtered = {}
        for identity, item in pool.items():
            sources = set(item.get("sources", [])) - excluded
            # Do not let a post-quote vocative/recipient become the speaker
            # candidate of that same quote. Prior addressees remain in state.
            sources = {
                source for source in sources
                if source != "local_narrative_mention" or any(
                    e.get("position") == "before" for e in item.get("evidence", [])
                )
            }
            if sources:
                filtered[identity] = {**item, "sources": sorted(sources)}
        output.append(filtered)
    return output


def is_named_target(qi, target_rows, reference_rows):
    row = target_rows.get(qi)
    return bool(row and row["status"] == "aligned" and not anonymous_identity(row["identity"], reference_rows))


def evaluate_retrieval(pools, target_rows, identity_to_reference, reference_rows):
    named = [qi for qi in target_rows if is_named_target(qi, target_rows, reference_rows)]
    sources = [
        "reporting_subject", "narrative_interaction", "local_narrative_mention",
        "text_participant_state", "prediction_only_state", "modernbert_topk",
    ]
    specs = {
        "text_sources_only": set(sources) - {"modernbert_topk", "prediction_only_state"},
        "with_modernbert_topk": set(sources),
        **{s: {s} for s in sources},
    }
    results, quote_results = {}, {}
    for name, allowed in specs.items():
        hits, at_k, counts = 0, Counter(), []
        for qi in named:
            target, pool = target_rows[qi]["identity"], pools[qi] if qi < len(pools) else {}
            ids = [x for x, item in pool.items() if allowed.intersection(item.get("sources", []))]
            counts.append(len(ids))
            ranked = rank_by_evidence({x: pool[x] for x in ids})
            ranks = [i + 1 for i, x in enumerate(ranked) if identity_to_reference.get(x) == target]
            hits += bool(ranks)
            for k in (1, 2, 5, 10):
                at_k[k] += bool(ranks and ranks[0] <= k)
            quote_results.setdefault(qi, {})[name] = {
                "candidate_count": len(ids), "speaker_retrieved": bool(ranks),
                "retrieval_rank": ranks[0] if ranks else None,
            }
        n = len(named)
        counts.sort()
        results[name] = {
            "named_aligned_quotes": n,
            "speaker_retrieval_hits": hits,
            "speaker_in_pool_recall": hits / n if n else 0.0,
            "recall_at_k": {str(k): at_k[k] / n if n else 0.0 for k in (1,2,5,10)},
            "candidate_count_mean": sum(counts) / n if n else 0.0,
            "candidate_count_median": statistics.median(counts) if counts else 0.0,
            "candidate_count_p95": counts[min(len(counts)-1, math.ceil(.95*len(counts))-1)] if counts else 0,
        }
    return {"overall": results, "per_quote": quote_results}


def _map_set(values, mapping):
    return {mapping[x] for x in values if x in mapping}


def evaluate_participant_detection(
    participant_states, run_ids, target_rows, identity_to_reference, reference_rows,
):
    oracle = build_oracle_run_participants(run_ids, target_rows, reference_rows)
    gold_by_quote = {qi: oracle.get(run_ids[qi], set()) for qi in range(len(run_ids))}
    named = [qi for qi in target_rows if is_named_target(qi, target_rows, reference_rows)]

    def score(field):
        tp = fp = fn = exact = speaker_hit = 0
        sizes = []
        for qi in named:
            raw = set(participant_states[qi].get(field, []))
            predicted = _map_set(raw, identity_to_reference)
            gold = gold_by_quote.get(qi, set())
            tp += len(predicted & gold)
            fp += len(predicted - gold)
            fn += len(gold - predicted)
            exact += predicted == gold
            speaker_hit += target_rows[qi]["identity"] in predicted
            sizes.append(len(raw))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        n = len(named)
        return {
            "quotes_evaluated": n,
            "participant_precision_micro": precision,
            "participant_recall_micro": recall,
            "participant_f1_micro": 2*precision*recall/(precision+recall) if precision+recall else 0.0,
            "participant_exact_set_accuracy": exact / n if n else 0.0,
            "current_speaker_in_predicted_set": speaker_hit / n if n else 0.0,
            "predicted_set_mean_size": sum(sizes) / n if n else 0.0,
        }

    return {
        "oracle_definition": "Upper bound only: all distinct named reference speakers observed in each structure-only quote run; book.csv has no independent addressee labels.",
        "text_derived": score("text_participants"),
        "prediction_seeded": score("prediction_only_participants"),
        "oracle_run_count": len(oracle),
        "oracle_two_speaker_run_count": sum(len(v) == 2 for v in oracle.values()),
        "oracle_three_plus_speaker_run_count": sum(len(v) >= 3 for v in oracle.values()),
        "oracle_participant_count_mean": statistics.mean([len(v) for v in oracle.values()]) if oracle else 0.0,
    }


def prediction_metrics(name, predictions, target_rows, identity_to_reference, reference_rows):
    gold, predicted = [], []
    covered = correct = 0
    reference_identity_values = {
        str(row.get("identity") or "") for row in target_rows.values()
        if row.get("status") == "aligned"
    }
    for qi, target in target_rows.items():
        if not is_named_target(qi, target_rows, reference_rows):
            continue
        gold.append(target["identity"])
        inferred = predictions.get(qi)
        # Oracle-only methods intentionally emit reference identity keys;
        # ordinary methods emit inferred identity IDs resolved through aliases.
        ref_id = (
            identity_to_reference.get(inferred, "")
            if inferred else ""
        ) or (
            inferred if inferred in reference_identity_values else ""
        )
        predicted.append(ref_id or f"__MISSING_{qi}")
        covered += bool(ref_id)
        correct += ref_id == target["identity"]
    n = len(gold)
    pc, gc, inter = Counter(), Counter(), Counter()
    for g, p in zip(gold, predicted):
        pc[p] += 1; gc[g] += 1; inter[(p,g)] += 1
    psum = rsum = 0.0
    for g, p in zip(gold, predicted):
        amount = inter[(p,g)]
        psum += amount / pc[p]
        rsum += amount / gc[g]
    precision, recall = psum/n if n else 0.0, rsum/n if n else 0.0
    return {
        "method": name, "named_aligned_quotes": n,
        "predictions_covered": covered, "coverage": covered/n if n else 0.0,
        "speaker_accuracy_all_aligned": correct/n if n else 0.0,
        "speaker_accuracy_when_covered": correct/covered if covered else 0.0,
        "b3_precision": precision, "b3_recall": recall,
        "b3_f1": 2*precision*recall/(precision+recall) if precision+recall else 0.0,
    }


def build_oracle_run_participants(run_ids, target_rows, reference_rows):
    """Evaluation-only participant ceiling: unique named reference speakers per structural run."""
    grouped = defaultdict(set)
    for qi, run_id in enumerate(run_ids):
        target = target_rows.get(qi)
        if not target or target.get("status") != "aligned":
            continue
        if anonymous_identity(str(target.get("identity") or ""), reference_rows):
            continue
        grouped[int(run_id)].add(str(target["identity"]))
    return {run_id: participants for run_id, participants in grouped.items()}


def build_run_quote_lists(run_ids):
    grouped = defaultdict(list)
    for qi, run_id in enumerate(run_ids):
        grouped[int(run_id)].append(qi)
    return dict(grouped)


def make_ranker_predictions(qa_scores, text_pools, participant_states, quotes_by_run, baseline_top1):
    predictions = {
        "modernbert_top1": dict(baseline_top1),
        "modernbert_retrieval_restricted": {},
        "modernbert_text_participant_restricted": {},
        "modernbert_prediction_participant_restricted": {},
        "alternation_prediction_seeded": {},
    }
    for qi, scores in qa_scores.items():
        retrieved = set(text_pools[qi]) if qi < len(text_pools) else set()
        state = participant_states[qi] if qi < len(participant_states) else {}
        text_candidates = set(state.get("text_speaker_candidates", []))
        prediction_candidates = set(state.get("prediction_speaker_candidates", []))
        retrieved_scores = {x:s for x,s in scores.items() if x in retrieved}
        text_scores = {x:s for x,s in scores.items() if x in text_candidates}
        prediction_scores = {x:s for x,s in scores.items() if x in prediction_candidates}
        predictions["modernbert_retrieval_restricted"][qi] = (
            max(retrieved_scores, key=retrieved_scores.get) if retrieved_scores else None
        )
        predictions["modernbert_text_participant_restricted"][qi] = (
            max(text_scores, key=text_scores.get) if text_scores else None
        )
        predictions["modernbert_prediction_participant_restricted"][qi] = (
            max(prediction_scores, key=prediction_scores.get) if prediction_scores else None
        )

    counts = Counter()
    for run_id, qids in quotes_by_run.items():
        participants = set()
        for qi in qids:
            if qi < len(participant_states):
                participants.update(participant_states[qi].get("text_participants", []))
        first = baseline_top1.get(qids[0]) if qids else None
        predictions["alternation_prediction_seeded"].update(
            alternation_predictions(qids, sorted(participants), first)
        )
        counts["two_participant_runs"] += len(participants) == 2
        counts["runs_with_predicted_seed_in_pair"] += len(participants) == 2 and first in participants
    return predictions, {"alternation_run_counts": dict(counts)}


def contiguous_scored_chunks(qids, scores):
    chunks, current = [], []
    for qi in qids:
        if scores.get(qi):
            current.append(qi)
        elif current:
            chunks.append(current); current = []
    if current:
        chunks.append(current)
    return chunks


def tune_viterbi_loco(
    quotes_by_run, scores, addressees, target_rows,
    chapters_by_quote, identity_to_reference, reference_rows,
):
    grid = list(itertools.product(
        (0.0, 0.5, 1.0, 2.0), (-0.5, 0.0, 0.25, 0.5), (-0.5, 0.0, 0.25)
    ))
    chapters = sorted({
        chapters_by_quote[q] for q in target_rows
        if is_named_target(q, target_rows, reference_rows) and chapters_by_quote.get(q)
    })
    all_predictions = {}
    for params in grid:
        response, repeat, switch = params
        pred = {}
        for qids in quotes_by_run.values():
            for chunk in contiguous_scored_chunks(qids, scores):
                pred.update(viterbi_sequence(
                    chunk, scores, addressees,
                    response_bonus=response, repeat_bonus=repeat, switch_penalty=switch,
                ))
        all_predictions[params] = pred

    output, chosen = {}, {}
    for holdout in chapters:
        train = [
            qi for qi in target_rows
            if is_named_target(qi, target_rows, reference_rows)
            and chapters_by_quote.get(qi) != holdout
        ]
        best_params, best_accuracy = grid[0], -1.0
        for params in grid:
            pred = all_predictions[params]
            correct = sum(
                identity_to_reference.get(pred.get(qi), "") == target_rows[qi]["identity"]
                for qi in train
            )
            accuracy = correct/len(train) if train else 0.0
            if accuracy > best_accuracy + 1e-12:
                best_accuracy, best_params = accuracy, params
        for qi, chapter in chapters_by_quote.items():
            if chapter == holdout:
                output[qi] = all_predictions[best_params].get(qi)
        chosen[holdout] = {
            "response_bonus": best_params[0], "repeat_bonus": best_params[1],
            "switch_penalty": best_params[2], "training_accuracy": best_accuracy,
        }
    return output, {"parameter_selection": "leave-one-chapter-out; non-held-out chapters only",
                    "grid_size": len(grid), "selected_parameters_by_holdout_chapter": chosen}


def chapter_metric_rows(predictions, target_rows, chapters_by_quote, identity_to_reference, reference_rows):
    rows = []
    for method, pred in predictions.items():
        for chapter in sorted(set(chapters_by_quote.values()) - {""}):
            subset = {qi:r for qi,r in target_rows.items() if chapters_by_quote.get(qi) == chapter}
            metric = prediction_metrics(method, pred, subset, identity_to_reference, reference_rows)
            rows.append({
                "method": method, "chapter": chapter,
                **{k:v for k,v in metric.items() if k != "method"},
            })
    return rows


def build_oracle_alternation(qids_by_run, oracle_participants, target_rows):
    output = {}
    for run_id, qids in qids_by_run.items():
        participants = sorted(oracle_participants.get(run_id, set()))
        first = target_rows.get(qids[0], {}).get("identity") if qids else None
        if len(participants) != 2 or first not in participants:
            output.update({qi: None for qi in qids})
        else:
            other = participants[1] if participants[0] == first else participants[0]
            output.update({qi: first if i % 2 == 0 else other for i, qi in enumerate(qids)})
    return output
