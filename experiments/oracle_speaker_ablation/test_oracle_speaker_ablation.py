import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from booknlp.english.character_identity import build_character_identity_registry
from oracle_speaker_ablation import (
    b3_metrics,
    apply_orphan_cluster_reconciliation,
    build_identity_aliases,
    build_oracle_speaker_map,
    build_orphan_cluster_reconciliation,
    build_selective_oracle_speaker_map,
    entity_alias_keys,
    evaluate_character_candidate_recall,
    norm,
    write_no_anchor_quote_audit,
)


class OracleSpeakerTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(norm("Inspector Borlú"), "inspectorborlu")

    def test_aliases_keep_shared_surname_ambiguous(self):
        rows = [
            {"identity": "Mrs. Geary", "speaker": "Mrs. Geary", "expected_speaker": "Mrs. Geary"},
            {"identity": "Mr. Geary", "speaker": "Mr. Geary", "expected_speaker": "Mr. Geary"},
        ]
        aliases, inverse = build_identity_aliases(rows)
        self.assertIn("geary", aliases["Mrs. Geary"])
        self.assertEqual(inverse["geary"], {"Mrs. Geary", "Mr. Geary"})

    def test_aliases_include_unique_given_name_component(self):
        identity = "Taskin Cerush"
        rows = [{
            "identity": identity,
            "speaker": identity,
            "expected_speaker": identity,
        }]
        aliases, inverse = build_identity_aliases(rows)
        self.assertIn("taskin", aliases[identity])
        self.assertEqual(inverse["taskin"], {identity})

    def test_article_prefixed_mentions_match_identity_descriptions(self):
        self.assertEqual(
            entity_alias_keys("The office assistant"),
            ["theofficeassistant", "officeassistant"],
        )
        rows = [{
            "identity": "Former office assistant",
            "speaker": "Former office assistant",
            "expected_speaker": "Former office assistant",
        }]
        _aliases, inverse = build_identity_aliases(rows)
        self.assertEqual(inverse["officeassistant"], {"Former office assistant"})

    def test_article_stripping_does_not_resolve_ambiguous_alias(self):
        rows = [
            {"identity": "The older man", "speaker": "The older man", "expected_speaker": "The older man"},
            {"identity": "An older man", "speaker": "An older man", "expected_speaker": "An older man"},
        ]
        _aliases, inverse = build_identity_aliases(rows)
        matched = set()
        for alias in entity_alias_keys("the older man"):
            matched.update(inverse.get(alias, set()))
        self.assertEqual(matched, {"The older man", "An older man"})

    def test_shared_given_name_component_remains_ambiguous(self):
        rows = [
            {"identity": "John Adams", "speaker": "John Adams", "expected_speaker": "John Adams"},
            {"identity": "John Smith", "speaker": "John Smith", "expected_speaker": "John Smith"},
        ]
        _aliases, inverse = build_identity_aliases(rows)
        self.assertEqual(inverse["john"], {"John Adams", "John Smith"})

    def test_b3_perfect_and_abstention(self):
        perfect = b3_metrics(["a", "a", "b"], [1, 1, 2])
        self.assertAlmostEqual(perfect["f1"], 1.0)
        abstaining = b3_metrics(["a", "a"], [1, None])
        self.assertLess(abstaining["f1"], 1.0)

    def test_oracle_uses_existing_unquoted_anchor(self):
        tokens = [
            SimpleNamespace(token_id=i, startByte=i * 10, endByte=i * 10 + 5,
                            inQuote=(i in {2, 3}))
            for i in range(6)
        ]
        entities = [
            (0, 0, "PROP_PER", "Borlú"),
            (2, 2, "PROP_PER", "Borlú"),  # quoted, so ineligible
        ]
        quotes = [(2, 3)]
        refs = [{
            "row_no": 2, "start": 20, "end": 35, "identity": "Inspector Borlú",
            "speaker": "Inspector Borlú", "expected_speaker": "Inspector Borlú",
            "chapter": "1",
        }]
        oracle, rows, summary = build_oracle_speaker_map(tokens, entities, quotes, refs, [None])
        self.assertEqual(oracle, [0])
        self.assertTrue(rows[0]["oracle_override"])
        self.assertEqual(rows[0]["anchor_entity_text"], "Borlú")
        self.assertEqual(summary["oracle_overrides"], 1)

    def test_oracle_can_anchor_by_unique_given_name(self):
        tokens = [
            SimpleNamespace(token_id=i, startByte=i * 10, endByte=i * 10 + 5,
                            inQuote=(i == 2))
            for i in range(4)
        ]
        identity = "Taskin Cerush"
        entities = [(0, 0, "PROP_PER", "Taskin")]
        quotes = [(2, 2)]
        refs = [{
            "row_no": 2, "start": 20, "end": 25, "identity": identity,
            "speaker": identity, "expected_speaker": identity, "chapter": "1",
        }]
        oracle, rows, summary = build_oracle_speaker_map(
            tokens, entities, quotes, refs, [None]
        )
        self.assertEqual(oracle, [0])
        self.assertTrue(rows[0]["oracle_override"])
        self.assertEqual(rows[0]["anchor_entity_text"], "Taskin")
        self.assertEqual(summary["oracle_overrides"], 1)

    def test_no_anchor_audit_lists_nearby_per_and_nom_mentions(self):
        tokens = [
            SimpleNamespace(
                token_id=i,
                text=f"t{i}",
                inQuote=(i in {4, 5}),
            )
            for i in range(10)
        ]
        entities = [
            (1, 1, "PROP_PER", "Taskin"),
            (6, 6, "NOM_PER", "the inspector"),
            (3, 3, "NOM_LOC", "the station"),  # excluded: not a person
            (9, 9, "PROP_PER", "Faraway"),
        ]
        quotes = [(4, 5)]
        alignment = [{
            "quote_index": 0,
            "quote_start_token": 4,
            "quote_end_token": 5,
            "reference_overlap_status": "aligned",
            "reference_identity": "Taskin Cerush",
            "reference_speaker": "Taskin Cerush",
            "chapter": "1",
            "fallback_reason": "no_unambiguous_unquoted_PER_anchor",
            "baseline_entity_index": 0,
        }]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "no_anchor_quote_audit.csv"
            quote_count, row_count = write_no_anchor_quote_audit(
                path, tokens, entities, quotes, alignment,
                context_window_tokens=2,
            )
            with path.open(encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))

        self.assertEqual(quote_count, 1)
        self.assertEqual(row_count, 1)
        self.assertEqual({row["candidate_text"] for row in rows}, {"Taskin"})
        self.assertEqual(rows[0]["candidate_is_potential_speaker"], "True")
        self.assertEqual({row["reference_identity"] for row in rows}, {"Taskin Cerush"})
        self.assertEqual({row["quote_text"] for row in rows}, {"t4 t5"})

    def test_anonymous_reference_is_not_forced(self):
        tokens = [SimpleNamespace(token_id=i, startByte=i * 10, endByte=i * 10 + 5, inQuote=(i == 1)) for i in range(3)]
        entities = [(0, 0, "PROP_PER", "Borlú")]
        quotes = [(1, 1)]
        refs = [{
            "row_no": 2, "start": 10, "end": 15,
            "identity": "anonymous_person_q0001", "speaker": "Unidentified person",
            "expected_speaker": "anonymous", "chapter": "1",
        }]
        oracle, rows, summary = build_oracle_speaker_map(tokens, entities, quotes, refs, [None])
        self.assertEqual(oracle, [None])
        self.assertFalse(rows[0]["oracle_override"])
        self.assertEqual(summary.get("oracle_overrides", 0), 0)


    def test_candidate_recall_uses_the_context_selected_for_the_quote(self):
        tokens = [
            SimpleNamespace(
                token_id=i,
                startByte=i * 10,
                endByte=i * 10 + 5,
                inQuote=(i in {5, 6, 7}),
                pos="PROPN",
                dephead=i,
            )
            for i in range(20)
        ]
        entities = [
            (0, 0, "PROP_PER", "Borlú"),
            (2, 3, "NOM_PER", "the boss"),
            (10, 10, "PROP_PER", "Gadlem"),
        ]
        registry = build_character_identity_registry(
            entities, [31, 31, 44], tokens, [(5, 7)]
        )
        reference_rows = [
            {
                "identity": "Inspector Borlú",
                "speaker": "Inspector Borlú",
                "expected_speaker": "Inspector Borlú",
            },
            {
                "identity": "Commissar Gadlem",
                "speaker": "Commissar Gadlem",
                "expected_speaker": "Commissar Gadlem",
            },
        ]
        alignment = [{
            "quote_index": 0,
            "reference_overlap_status": "aligned",
            "reference_identity": "Inspector Borlú",
            "chapter": "1",
        }]
        candidate_audits = [{
            "quote_index": 0,
            "contexts": [
                {
                    "context_graph_index": 0,
                    "candidate_rows": [{"identity_id": "coref:31"}],
                },
                {
                    "context_graph_index": 1,
                    "candidate_rows": [{"identity_id": "coref:44"}],
                },
            ],
        }]

        selected_alternate_context = [{
            "quote_index": 0,
            "context_graph_index": 1,
            "selected_identity_id": "coref:44",
        }]
        missed = evaluate_character_candidate_recall(
            reference_rows, alignment, entities, registry,
            candidate_audits, selected_alternate_context,
        )
        self.assertEqual(
            missed["quotes"][0]["candidate_recall_status"],
            "correct_identity_not_in_selected_candidate_pool",
        )
        self.assertFalse(
            missed["quotes"][0]["candidate_pool_contains_reference_identity"]
        )
        self.assertEqual(
            missed["overall"]["candidate_recall_given_identity_detected"], 0.0
        )
        self.assertEqual(missed["overall"]["end_to_end_candidate_recall"], 0.0)
        self.assertFalse(missed["quotes"][0]["selected_identity_correct"])
        self.assertEqual(
            missed["overall"]["selected_identity_top1_accuracy"], 0.0
        )

        selected_matching_context = [{
            "quote_index": 0,
            "context_graph_index": 0,
            "selected_identity_id": "coref:31",
        }]
        hit = evaluate_character_candidate_recall(
            reference_rows, alignment, entities, registry,
            candidate_audits, selected_matching_context,
        )
        self.assertTrue(
            hit["quotes"][0]["candidate_pool_contains_reference_identity"]
        )
        self.assertEqual(
            hit["overall"]["candidate_recall_given_identity_detected"], 1.0
        )
        self.assertEqual(hit["overall"]["end_to_end_candidate_recall"], 1.0)
        self.assertTrue(hit["quotes"][0]["selected_identity_correct"])
        self.assertEqual(hit["overall"]["selected_identity_top1_accuracy"], 1.0)
        self.assertEqual(
            hit["quotes"][0]["reference_matching_identity_ids"], ["coref:31"]
        )
        self.assertNotIn("candidate_pool_identity_ids", hit["quotes"][0])
        self.assertEqual(
            hit["quotes"][0]["reference_matching_entity_count"], 1
        )
        self.assertEqual(
            hit["quotes"][0]["reference_registry_identity_count"], 1
        )

    def test_candidate_recall_does_not_credit_ambiguous_reference_alias(self):
        tokens = [
            SimpleNamespace(
                token_id=i, startByte=i * 10, endByte=i * 10 + 5,
                inQuote=(i == 2), pos="PROPN", dephead=i,
            )
            for i in range(5)
        ]
        entities = [(0, 0, "PROP_PER", "John")]
        registry = build_character_identity_registry(
            entities, [9], tokens, [(2, 2)]
        )
        reference_rows = [
            {
                "identity": "John Adams",
                "speaker": "John Adams",
                "expected_speaker": "John Adams",
            },
            {
                "identity": "John Smith",
                "speaker": "John Smith",
                "expected_speaker": "John Smith",
            },
        ]
        alignment = [{
            "quote_index": 0,
            "reference_overlap_status": "aligned",
            "reference_identity": "John Adams",
            "chapter": "1",
        }]
        candidate_audits = [{
            "quote_index": 0,
            "contexts": [{
                "context_graph_index": 0,
                "candidate_rows": [{"identity_id": "coref:9"}],
            }],
        }]
        quote_audits = [{
            "quote_index": 0,
            "context_graph_index": 0,
            "selected_identity_id": "coref:9",
        }]
        result = evaluate_character_candidate_recall(
            reference_rows, alignment, entities, registry,
            candidate_audits, quote_audits,
        )
        self.assertFalse(result["quotes"][0]["reference_identity_detected"])
        self.assertFalse(result["quotes"][0]["selected_identity_correct"])
        self.assertEqual(result["overall"]["selected_identity_top1_accuracy"], 0.0)
        self.assertEqual(
            result["quotes"][0]["candidate_recall_status"],
            "reference_identity_mapping_ambiguous",
        )
        self.assertEqual(result["overall"]["ambiguous_alias_mention_count"], 1)
        self.assertEqual(
            result["overall"]["candidate_recall_given_identity_detected"], 0.0
        )


    def test_selective_oracle_preserves_correct_pointer_and_repairs_wrong_pointer(self):
        tokens = [
            SimpleNamespace(
                token_id=i,
                startByte=i * 10,
                endByte=i * 10 + 10,
                inQuote=(i in {2, 3}),
            )
            for i in range(4)
        ]
        entities = [
            (0, 0, "PROP_PER", "Borlú"),
            (1, 1, "PROP_PER", "Gadlem"),
        ]
        quotes = [(2, 3)]
        refs = [
            {
                "row_no": 2,
                "start": 20,
                "end": 40,
                "identity": "Inspector Borlú",
                "speaker": "Inspector Borlú",
                "expected_speaker": "Inspector Borlú",
                "chapter": "1",
            },
            {
                "row_no": 3,
                "start": 100,
                "end": 110,
                "identity": "Commissar Gadlem",
                "speaker": "Commissar Gadlem",
                "expected_speaker": "Commissar Gadlem",
                "chapter": "1",
            },
        ]

        preserved, preserved_rows, preserved_summary = (
            build_selective_oracle_speaker_map(
                tokens, entities, quotes, refs,
                baseline_mentions=[0],
                baseline_assignments=[10, 20],
            )
        )
        self.assertEqual(preserved, [0])
        self.assertFalse(preserved_rows[0]["selective_oracle_override"])
        self.assertEqual(
            preserved_rows[0]["selective_action"],
            "preserved_baseline_already_correct",
        )
        self.assertEqual(
            preserved_summary["selective_oracle_overrides"], 0
        )

        corrected, corrected_rows, corrected_summary = (
            build_selective_oracle_speaker_map(
                tokens, entities, quotes, refs,
                baseline_mentions=[1],
                baseline_assignments=[10, 20],
            )
        )
        self.assertEqual(corrected, [0])
        self.assertTrue(corrected_rows[0]["selective_oracle_override"])
        self.assertEqual(
            corrected_rows[0]["selective_action"],
            "corrected_mapped_wrong_identity",
        )
        self.assertEqual(
            corrected_summary["selective_oracle_overrides"], 1
        )

    def test_manual_orphan_link_preserves_correct_speaker_pointer(self):
        tokens = [
            SimpleNamespace(
                token_id=i,
                startByte=i * 10,
                endByte=i * 10 + 5,
                inQuote=(i in {1, 2}),
            )
            for i in range(4)
        ]
        entities = [
            (0, 0, "PRON_PER", "your"),
            (3, 3, "PROP_PER", "Vilyem Barichi"),
        ]
        quotes = [(1, 2)]
        refs = [{
            "row_no": 2,
            "start": 10,
            "end": 25,
            "identity": "Vilyem Barichi",
            "speaker": "Vilyem Barichi",
            "expected_speaker": "Vilyem Barichi",
            "chapter": "1",
        }]
        mentions, rows, summary = build_selective_oracle_speaker_map(
            tokens,
            entities,
            quotes,
            refs,
            baseline_mentions=[0],
            baseline_assignments=[574, 229],
            manual_cluster_links={"574": "229"},
        )
        self.assertEqual(mentions, [0])
        self.assertFalse(rows[0]["selective_oracle_override"])
        self.assertEqual(
            rows[0]["baseline_cluster_mapping_source"],
            "manual_reviewed_orphan_to_PROP_PER_cluster",
        )
        self.assertEqual(summary["selective_oracle_overrides"], 0)

    def test_manual_mention_identity_preserves_correct_quote_and_fixes_wrong_quote(self):
        tokens = [
            SimpleNamespace(
                token_id=i,
                startByte=i * 10,
                endByte=i * 10 + 5,
                inQuote=(i in {1, 3}),
            )
            for i in range(7)
        ]
        entities = [
            (0, 0, "NOM_PER", "sir"),
            (5, 5, "PROP_PER", "Borlú"),
            (6, 6, "PROP_PER", "Corwi"),
        ]
        quotes = [(1, 1), (3, 3)]
        refs = [
            {
                "row_no": 2, "start": 10, "end": 15,
                "identity": "Inspector Borlú",
                "speaker": "Inspector Borlú",
                "expected_speaker": "Inspector Borlú",
                "chapter": "1",
            },
            {
                "row_no": 3, "start": 30, "end": 35,
                "identity": "Lizbyet Corwi",
                "speaker": "Lizbyet Corwi",
                "expected_speaker": "Lizbyet Corwi",
                "chapter": "1",
            },
        ]
        mentions, rows, _summary = build_selective_oracle_speaker_map(
            tokens,
            entities,
            quotes,
            refs,
            baseline_mentions=[0, 0],
            baseline_assignments=[99, 10, 20],
            manual_mention_identity_map={"0": "Inspector Borlú"},
        )
        self.assertEqual(mentions, [0, 2])
        self.assertFalse(rows[0]["selective_oracle_override"])
        self.assertEqual(
            rows[0]["selective_action"],
            "preserved_baseline_by_manual_mention_identity",
        )
        self.assertTrue(rows[1]["selective_oracle_override"])
        self.assertEqual(
            rows[1]["selective_action"],
            "corrected_by_manual_mention_identity",
        )

    def test_selective_oracle_does_not_claim_generic_sir_is_named_identity(self):
        tokens = [
            SimpleNamespace(
                token_id=i,
                startByte=i * 10,
                endByte=i * 10 + 5,
                inQuote=(i == 2),
            )
            for i in range(4)
        ]
        entities = [
            (0, 0, "NOM_PER", "sir"),
            (1, 1, "PROP_PER", "Borlú"),
        ]
        quotes = [(2, 2)]
        refs = [{
            "row_no": 2, "start": 20, "end": 25,
            "identity": "Inspector Borlú",
            "speaker": "Inspector Borlú",
            "expected_speaker": "Inspector Borlú",
            "chapter": "1",
        }]
        # With a single observation, the generic "sir" cluster does not
        # establish which person this occurrence refers to; keep it unchanged.
        result, rows, _summary = build_selective_oracle_speaker_map(
            tokens, entities, quotes, refs,
            baseline_mentions=[0],
            baseline_assignments=[99, 10],
        )
        self.assertEqual(result, [0])
        self.assertFalse(rows[0]["selective_oracle_override"])
        self.assertEqual(
            rows[0]["selective_action"],
            "baseline_identity_uncertain_preserved",
        )
        self.assertNotEqual(
            rows[0]["baseline_cluster_mapping_source"],
            "unique_member_name_or_role_alias",
        )


    def test_manual_mention_identity_splits_contaminated_orphan_cluster(self):
        entities = [
            (0, 0, "PROP_PER", "Borlú"),
            (1, 1, "PROP_PER", "Gadlem"),
            (2, 2, "NOM_PER", "sir"),
            (3, 3, "NOM_PER", "sir"),
            (4, 4, "NOM_PER", "a boy"),
        ]
        assignments = [228, 230, 3994, 3994, 583]
        references = [
            {
                "identity": "Inspector Borlú",
                "speaker": "Inspector Borlú",
                "expected_speaker": "Inspector Borlú",
            },
            {
                "identity": "Commissar Gadlem",
                "speaker": "Commissar Gadlem",
                "expected_speaker": "Commissar Gadlem",
            },
        ]
        report = build_orphan_cluster_reconciliation(
            entities,
            assignments,
            alignment=[],
            reference_rows=references,
            manual_mention_identity_map={
                "2": "Inspector Borlú",
                "3": "Commissar Gadlem",
            },
        )
        reconciled, report = apply_orphan_cluster_reconciliation(
            assignments, report
        )
        self.assertEqual(reconciled[2], 228)
        self.assertEqual(reconciled[3], 230)
        self.assertNotEqual(reconciled[4], reconciled[2])
        self.assertEqual(
            len(report["applied_mention_overrides"]), 2
        )
        self.assertEqual(assignments, [228, 230, 3994, 3994, 583])

    def test_apply_orphan_reconciliation_merges_named_and_assigns_unique_unknown_ids(self):
        baseline = [228, 3929, 229, 574, 583, 584]
        report = {
            "clusters": [
                {
                    "orphan_coref_id": "3929",
                    "assigned_identity": "coref:228",
                    "status": "linked",
                    "target_named_coref_id": "228",
                    "suggested_reference_identity": "Inspector Borlú",
                },
                {
                    "orphan_coref_id": "574",
                    "assigned_identity": "coref:229",
                    "status": "linked",
                    "target_named_coref_id": "229",
                    "suggested_reference_identity": "Vilyem Barichi",
                },
                {
                    "orphan_coref_id": "583",
                    "assigned_identity": "UNKNOWN_1",
                    "status": "unresolved_no_named_link",
                    "target_named_coref_id": "",
                    "suggested_reference_identity": "",
                },
                {
                    "orphan_coref_id": "584",
                    "assigned_identity": "UNKNOWN_2",
                    "status": "unresolved_no_named_link",
                    "target_named_coref_id": "",
                    "suggested_reference_identity": "",
                },
            ]
        }
        reconciled, updated = apply_orphan_cluster_reconciliation(
            baseline, report
        )
        self.assertEqual(reconciled[:4], [228, 228, 229, 229])
        self.assertNotEqual(reconciled[4], reconciled[5])
        self.assertGreater(reconciled[4], max(baseline))
        self.assertGreater(reconciled[5], max(baseline))
        self.assertEqual(
            updated["reconciled_identity_labels"][str(reconciled[4])],
            "UNKNOWN_1",
        )
        self.assertEqual(
            updated["reconciled_identity_labels"][str(reconciled[5])],
            "UNKNOWN_2",
        )
        self.assertEqual(
            updated["reconciled_identity_labels"]["228"],
            "Inspector Borlú",
        )
        self.assertEqual(baseline, [228, 3929, 229, 574, 583, 584])
        self.assertTrue(updated["reconciliation_applied"])

    def test_orphan_reconciliation_links_named_clusters_and_numbers_unknowns(self):
        entities = [
            (0, 0, "PROP_PER", "Borlú"),
            (1, 1, "NOM_PER", "Inspector Borlú"),
            (2, 2, "PROP_PER", "Vilyem Barichi"),
            (3, 3, "NOM_PER", "the boy"),
            (4, 4, "NOM_PER", "a man"),
            (5, 5, "NOM_PER", "a woman"),
        ]
        assignments = [228, 3929, 229, 574, 583, 584]
        reference_rows = [
            {
                "identity": "Inspector Borlú",
                "speaker": "Inspector Borlú",
                "expected_speaker": "Inspector Borlú",
            },
            {
                "identity": "Vilyem Barichi",
                "speaker": "Vilyem Barichi",
                "expected_speaker": "Vilyem Barichi",
            },
        ]
        result = build_orphan_cluster_reconciliation(
            entities,
            assignments,
            alignment=[],
            reference_rows=reference_rows,
            manual_links={"574": "229"},
        )
        rows = {
            row["orphan_coref_id"]: row
            for row in result["clusters"]
        }
        self.assertEqual(rows["3929"]["assigned_identity"], "coref:228")
        self.assertEqual(rows["3929"]["link_method"], "unique_member_name_or_role_alias")
        self.assertEqual(rows["574"]["assigned_identity"], "coref:229")
        self.assertEqual(rows["574"]["link_method"], "manual_reviewed_orphan_to_PROP_PER_cluster")
        self.assertEqual(rows["583"]["assigned_identity"], "UNKNOWN_1")
        self.assertEqual(rows["584"]["assigned_identity"], "UNKNOWN_2")


if __name__ == "__main__":
    unittest.main()
