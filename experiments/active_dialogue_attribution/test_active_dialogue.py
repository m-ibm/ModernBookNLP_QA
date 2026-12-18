import csv
import tempfile
import unittest
from pathlib import Path

from run_experiment_helpers import load_book_dir

from active_dialogue import (
    alternation_predictions,
    build_character_identities,
    build_candidate_pools,
    build_participant_states,
    build_quote_runs,
    consolidate_qa_audit,
    extract_quote_evidence,
    viterbi_sequence,
)


def make_token(i, text, *, lemma=None, pos="NOUN", dep="dep", head=None,
               sentence=0, paragraph=0, chapter=0):
    return {
        "token_id": i, "text": text, "lemma": lemma or text.casefold(),
        "pos": pos, "deprel": dep, "dephead": i if head is None else head,
        "sentence_id": sentence, "paragraph_id": paragraph,
        "chapter": chapter, "inQuote": False,
    }


class ActiveDialogueAttributionTests(unittest.TestCase):
    def test_name_seeded_identity_rejects_conflicted_clusters_and_generic_roles(self):
        entities = [
            {"start": 0, "end": 1, "prop": "PROP", "cat": "PER",
             "text": "Inspector Borlu", "coref": "1", "is_quoted": False},
            {"start": 5, "end": 5, "prop": "PROP", "cat": "PER",
             "text": "Borlú", "coref": "1", "is_quoted": False},
            {"start": 8, "end": 8, "prop": "NOM", "cat": "PER",
             "text": "the inspector", "coref": "1", "is_quoted": False},
            {"start": 10, "end": 10, "prop": "PROP", "cat": "PER",
             "text": "Corwi", "coref": "2", "is_quoted": False},
            {"start": 12, "end": 12, "prop": "PROP", "cat": "PER",
             "text": "Dhatt", "coref": "2", "is_quoted": False},
            {"start": 15, "end": 16, "prop": "NOM", "cat": "PER",
             "text": "the boss", "coref": "3", "is_quoted": False},
        ]
        ids, labels, diagnostics = build_character_identities(entities)
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(ids[1], ids[2])
        self.assertNotEqual(ids[3], ids[4])
        self.assertNotEqual(ids[5], "COREF:3")
        self.assertEqual(diagnostics["conflicted_coref_cluster_count"], 1)
        self.assertEqual(diagnostics["named_coref_identity_count"], 1)

    def test_pronoun_participant_evidence_requires_a_name_seed(self):
        entities = [
            {"start": 0, "end": 0, "prop": "PROP", "cat": "PER",
             "text": "Corwi", "coref": "1", "is_quoted": False},
            {"start": 3, "end": 3, "prop": "PRON", "cat": "PER",
             "text": "him", "coref": "2", "is_quoted": False},
            {"start": 8, "end": 8, "prop": "PROP", "cat": "PER",
             "text": "Borlú", "coref": "2", "is_quoted": False},
            {"start": 9, "end": 9, "prop": "PRON", "cat": "PER",
             "text": "her", "coref": "99", "is_quoted": False},
        ]
        identity_ids, _labels, diagnostics = build_character_identities(entities)
        self.assertEqual(identity_ids[1], identity_ids[2])
        self.assertEqual(identity_ids[3], "")
        self.assertEqual(diagnostics["resolved_pronoun_mention_count"], 1)

        tokens = [
            make_token(0, "Corwi", pos="PROPN", dep="nsubj", head=1),
            make_token(1, "looked", lemma="look", pos="VERB", dep="ROOT", head=1),
            make_token(2, "at", pos="ADP", dep="prep", head=1),
            make_token(3, "him", pos="PRON", dep="pobj", head=2),
            make_token(4, ".", dep="punct"),
            make_token(5, "“", sentence=1),
            make_token(6, "Yes", sentence=1),
            make_token(7, "”", sentence=1),
            make_token(8, "Borlú", pos="PROPN", dep="ROOT", head=8, sentence=2),
            make_token(9, "her", pos="PRON", dep="obj", head=8, sentence=2),
        ]
        evidence = extract_quote_evidence(
            tokens, entities[:3], [{"start": 5, "end": 7}], identity_ids[:3],
        )
        self.assertIn(identity_ids[1], evidence["interactions"][0])

    def test_reporting_subject_after_quote_links_to_preceding_quote(self):
        tokens = [
            make_token(0, "“", sentence=0), make_token(1, "Hello", sentence=0),
            make_token(2, "”", sentence=0), make_token(3, "said", lemma="say",
                pos="VERB", dep="ROOT", head=3, sentence=0),
            make_token(4, "Corwi", pos="PROPN", dep="nsubj", head=3, sentence=0),
        ]
        entities = [{
            "start": 4, "end": 4, "prop": "PROP", "cat": "PER",
            "text": "Corwi", "coref": "7", "is_quoted": False,
        }]
        evidence = extract_quote_evidence(
            tokens, entities, [{"start": 0, "end": 2}], ["COREF:7"],
        )
        self.assertIn("COREF:7", evidence["reporting"][0])
        self.assertEqual(
            evidence["reporting"][0]["COREF:7"]["evidence"][0]["verb"], "say"
        )

    def test_reporting_subject_before_quote_links_to_following_quote(self):
        tokens = [
            make_token(0, "Corwi", pos="PROPN", dep="nsubj", head=1, sentence=0),
            make_token(1, "said", lemma="say", pos="VERB", dep="ROOT", head=1, sentence=0),
            make_token(2, ",", sentence=0),
            make_token(3, "“", sentence=0), make_token(4, "Hello", sentence=0),
            make_token(5, "”", sentence=0),
        ]
        entities = [{
            "start": 0, "end": 0, "prop": "PROP", "cat": "PER",
            "text": "Corwi", "coref": "7", "is_quoted": False,
        }]
        evidence = extract_quote_evidence(
            tokens, entities, [{"start": 3, "end": 5}], ["COREF:7"],
        )
        self.assertIn("COREF:7", evidence["reporting"][0])

    def test_vocative_is_addressee_not_reporting_speaker(self):
        tokens = [
            make_token(0, "“", sentence=0),
            make_token(1, "Borlu", pos="PROPN", dep="vocative", head=3, sentence=0),
            make_token(2, ",", sentence=0), make_token(3, "listen", pos="VERB", sentence=0),
            make_token(4, "”", sentence=0),
        ]
        entities = [{
            "start": 1, "end": 1, "prop": "PROP", "cat": "PER",
            "text": "Borlu", "coref": "1", "is_quoted": True,
        }]
        evidence = extract_quote_evidence(
            tokens, entities, [{"start": 0, "end": 4}], ["COREF:1"],
        )
        self.assertIn("COREF:1", evidence["addressees"][0])
        self.assertNotIn(0, evidence["reporting"])

    def test_previous_addressee_is_available_on_next_turn_not_current_speaker(self):
        quotes = [{"start": 0, "end": 2}, {"start": 5, "end": 7}]
        evidence = {
            "reporting": {1: {"MARY": {"identity_id": "MARY"}}},
            "addressees": {0: {"MARY": {"identity_id": "MARY"}}},
            "interactions": {},
        }
        states = build_participant_states(
            quotes, evidence, [None, None], [0, 0], history_quotes=4,
        )
        self.assertIn("MARY", states[0]["current_addressees"])
        self.assertIn("MARY", states[1]["previous_addressees"])
        self.assertIn("MARY", states[1]["text_participants"])

    def test_current_quote_addressee_is_not_same_quote_speaker_candidate(self):
        evidence = {
            "reporting": {},
            "addressees": {0: {"BORLU": {
                "identity_id": "BORLU",
                "evidence": [{"mention": "Borlú", "dependency": "vocative"}],
            }}},
            "interactions": {},
            "local_mentions": {},
        }
        states = [
            {
                "text_participants": ["BORLU"],
                "prediction_only_participants": ["BORLU"],
                "previous_text_speakers": [],
                "previous_addressees": [],
                "previous_narrative_interaction_participants": [],
                "previous_predicted_speakers": [],
            },
            {
                "text_participants": ["BORLU"],
                "prediction_only_participants": ["BORLU"],
                "previous_text_speakers": [],
                "previous_addressees": ["BORLU"],
                "previous_narrative_interaction_participants": [],
                "previous_predicted_speakers": [],
            },
        ]
        pools = build_candidate_pools(2, evidence, states, {}, ["BORLU"])
        self.assertNotIn("BORLU", pools[0])
        self.assertIn("BORLU", pools[1])
        self.assertIn("text_participant_state", pools[1]["BORLU"]["sources"])

    def test_quote_runs_reset_on_gap_and_chapter_change(self):
        tokens = [
            make_token(i, f"t{i}", paragraph=0, chapter=0) for i in range(20)
        ]
        tokens[10]["chapter"] = 1
        quotes = [
            {"start": 0, "end": 1},
            {"start": 3, "end": 4},
            {"start": 10, "end": 11},
            {"start": 19, "end": 19},
        ]
        runs = build_quote_runs(tokens, quotes, max_gap_tokens=5, max_paragraph_gap=3)
        self.assertEqual(runs[0], runs[1])
        self.assertNotEqual(runs[1], runs[2])
        self.assertNotEqual(runs[2], runs[3])

    def test_alternation_only_accepts_exactly_two_participants(self):
        qids = [1, 2, 3, 4]
        self.assertEqual(
            alternation_predictions(qids, ["A", "B"], "A"),
            {1: "A", 2: "B", 3: "A", 4: "B"},
        )
        self.assertEqual(
            alternation_predictions(qids, ["A", "B", "C"], "A"),
            {1: None, 2: None, 3: None, 4: None},
        )

    def test_sequence_ranker_allows_repeated_speaker_turns(self):
        qids = [0, 1, 2]
        scores = {
            0: {"A": 3.0, "B": 0.0},
            1: {"A": 2.5, "B": 2.0},
            2: {"A": 0.0, "B": 3.0},
        }
        predicted = viterbi_sequence(
            qids, scores, {},
            response_bonus=0.0, repeat_bonus=1.0, switch_penalty=-0.5,
        )
        self.assertEqual(predicted[0], "A")
        self.assertEqual(predicted[1], "A")
        self.assertEqual(predicted[2], "B")

    def test_qa_audit_uses_best_context_and_preserves_ranked_mentions(self):
        rows = [
            {"quote_index": 2, "context_graph_index": 1, "top1_probability": .70,
             "candidates": [{"rank": 1, "entity_index": 4, "model_logit": 3.0}]},
            {"quote_index": 2, "context_graph_index": 3, "top1_probability": .91,
             "candidates": [
                 {"rank": 1, "entity_index": 8, "model_logit": 4.0},
                 {"rank": 2, "entity_index": 4, "model_logit": 2.0},
             ]},
        ]
        candidates, diagnostics = consolidate_qa_audit(rows)
        self.assertEqual(diagnostics[2]["context_graph_index"], 3)
        self.assertEqual([x["entity_index"] for x in candidates[2]], [8, 4])


class BookDirectoryLoadingTests(unittest.TestCase):
    def test_nonzero_contiguous_token_ids_are_normalized_with_all_spans(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            book_dir = Path(temp_dir)
            token_rows = [
                {
                    "token_ID_within_document": "10", "word": "“",
                    "lemma": "“", "POS_tag": "PUNCT",
                    "dependency_relation": "ROOT", "syntactic_head_ID": "10",
                    "sentence_ID": "0", "paragraph_ID": "0",
                    "byte_onset": "0", "byte_offset": "1",
                },
                {
                    "token_ID_within_document": "11", "word": "Hello",
                    "lemma": "hello", "POS_tag": "INTJ",
                    "dependency_relation": "ROOT", "syntactic_head_ID": "11",
                    "sentence_ID": "0", "paragraph_ID": "0",
                    "byte_onset": "1", "byte_offset": "6",
                },
                {
                    "token_ID_within_document": "12", "word": "”",
                    "lemma": "”", "POS_tag": "PUNCT",
                    "dependency_relation": "ROOT", "syntactic_head_ID": "12",
                    "sentence_ID": "0", "paragraph_ID": "0",
                    "byte_onset": "6", "byte_offset": "7",
                },
            ]
            entity_rows = [{
                "start_token": "11", "end_token": "11",
                "prop": "PROP", "cat": "PER", "text": "Corwi", "COREF": "7",
            }]
            quote_rows = [{
                "quote_start": "10", "quote_end": "12",
                "quote": "“Hello”", "mention_start": "11",
                "mention_end": "11", "mention_phrase": "Corwi", "char_id": "7",
            }]

            for filename, rows in (
                ("Book.tokens", token_rows),
                ("Book.entities", entity_rows),
                ("Book.quotes", quote_rows),
            ):
                with (book_dir / filename).open("w", encoding="utf-8", newline="") as fh:
                    writer = csv.DictWriter(
                        fh, fieldnames=list(rows[0]), delimiter="\t",
                        lineterminator="\n",
                    )
                    writer.writeheader()
                    writer.writerows(rows)

            tokens, token_objects, entities, entity_tuples, quotes = load_book_dir(book_dir)
            self.assertEqual([t["token_id"] for t in tokens], [0, 1, 2])
            self.assertEqual([t.dephead for t in token_objects], [0, 1, 2])
            self.assertEqual((entities[0]["start"], entities[0]["end"]), (1, 1))
            self.assertEqual(entity_tuples[0][:2], (1, 1))
            self.assertEqual(
                (quotes[0]["start"], quotes[0]["end"]), (0, 2)
            )
            self.assertEqual(
                (quotes[0]["mention_start"], quotes[0]["mention_end"]), (1, 1)
            )
            self.assertTrue(all(t["inQuote"] for t in tokens))


    def test_ascii_quote_tokens_are_preserved_as_tsv_fields(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            book_dir = Path(temp_dir)
            token_rows = [
                {
                    "token_ID_within_document": "0", "word": '"',
                    "lemma": '"', "POS_tag": "PUNCT",
                    "dependency_relation": "ROOT", "syntactic_head_ID": "0",
                    "sentence_ID": "0", "paragraph_ID": "0",
                    "byte_onset": "0", "byte_offset": "1",
                },
                {
                    "token_ID_within_document": "1", "word": "Hello",
                    "lemma": "hello", "POS_tag": "INTJ",
                    "dependency_relation": "ROOT", "syntactic_head_ID": "1",
                    "sentence_ID": "0", "paragraph_ID": "0",
                    "byte_onset": "1", "byte_offset": "6",
                },
                {
                    "token_ID_within_document": "2", "word": '"',
                    "lemma": '"', "POS_tag": "PUNCT",
                    "dependency_relation": "ROOT", "syntactic_head_ID": "2",
                    "sentence_ID": "0", "paragraph_ID": "0",
                    "byte_onset": "6", "byte_offset": "7",
                },
            ]
            entity_rows = [{
                "start_token": "1", "end_token": "1",
                "prop": "PROP", "cat": "PER", "text": "Corwi", "COREF": "7",
            }]
            quote_rows = [{
                "quote_start": "0", "quote_end": "2",
                "quote": '"Hello"', "mention_start": "1",
                "mention_end": "1", "mention_phrase": "Corwi", "char_id": "7",
            }]

            for filename, rows in (
                ("Book.tokens", token_rows),
                ("Book.entities", entity_rows),
                ("Book.quotes", quote_rows),
            ):
                with (book_dir / filename).open("w", encoding="utf-8", newline="") as fh:
                    writer = csv.DictWriter(
                        fh, fieldnames=list(rows[0]), delimiter="\t",
                        lineterminator="\n", quoting=csv.QUOTE_NONE,
                    )
                    writer.writeheader()
                    writer.writerows(rows)

            tokens, _objects, _entities, _tuples, quotes = load_book_dir(book_dir)
            self.assertEqual([t["token_id"] for t in tokens], [0, 1, 2])
            self.assertEqual([t["text"] for t in tokens], ['"', "Hello", '"'])
            self.assertEqual((quotes[0]["start"], quotes[0]["end"]), (0, 2))


if __name__ == "__main__":
    unittest.main()
