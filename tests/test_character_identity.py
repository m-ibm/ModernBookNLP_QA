import unittest
from types import SimpleNamespace

from booknlp.english.character_identity import (
    aggregate_mention_scores_by_identity,
    build_character_identity_registry,
    build_global_character_anchor_scores,
    candidate_metadata,
    candidate_policy_decision,
    run_character_identity_variant,
    apply_conservative_vocative_turn_state,
)


def make_tokens(count=40):
    return [
        SimpleNamespace(inQuote=False, pos="NOUN", dephead=i, deprel="ROOT")
        for i in range(count)
    ]


class CharacterIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tokens = make_tokens(60)
        self.quotes = [(20, 24)]

    def test_coreference_clusters_mentions_and_promotes_descriptive_label(self):
        entities = [
            (1, 1, "PROP_PER", "Borlú"),
            (5, 5, "NOM_PER", "the boss"),
            (8, 8, "PRON_PER", "he"),
            (12, 13, "NOM_PER", "The Beast"),
            (16, 17, "NOM_PER", "The Beast"),
        ]
        registry = build_character_identity_registry(
            entities, [3, 3, 3, 8, 8], self.tokens, self.quotes
        )
        boss = registry.identity_for_mention(1)
        beast = registry.identity_for_mention(3)
        self.assertEqual(boss.identity_id, "coref:3")
        self.assertEqual(boss.label, "Borlú")
        self.assertEqual(boss.label_kind, "proper")
        self.assertEqual(beast.label, "The Beast")
        self.assertEqual(beast.label_kind, "descriptive")
        self.assertEqual(beast.label_evidence_count, 2)
        self.assertNotEqual(boss.identity_id, beast.identity_id)

    def test_unassigned_mentions_remain_separate_anonymous_identities(self):
        entities = [
            (1, 1, "NOM_PER", "the woman"),
            (4, 4, "NOM_PER", "the woman"),
        ]
        registry = build_character_identity_registry(
            entities, [-1, None], self.tokens, self.quotes
        )
        self.assertNotEqual(
            registry.identity_by_mention[0], registry.identity_by_mention[1]
        )
        self.assertIsNone(registry.identities["anonymous:0"].label)
        self.assertIsNone(registry.identities["anonymous:1"].label)

    def test_same_nominal_surface_does_not_merge_distinct_identity_clusters(self):
        entities = [
            (1, 2, "NOM_PER", "the boss"),
            (10, 11, "NOM_PER", "the boss"),
        ]
        registry = build_character_identity_registry(
            entities, [21, 22], self.tokens, self.quotes
        )
        first = registry.identity_for_mention(0)
        second = registry.identity_for_mention(1)
        self.assertNotEqual(first.identity_id, second.identity_id)
        self.assertIsNone(first.label)
        self.assertIsNone(second.label)

    def test_coref_zero_is_narrator_not_unknown(self):
        entities = [(1, 1, "PRON_PER", "I")]
        registry = build_character_identity_registry(
            entities, [0], self.tokens, self.quotes
        )
        narrator = registry.identities["coref:0"]
        self.assertTrue(narrator.is_narrator)
        self.assertEqual(narrator.label, "Narrator")

    def test_strict_excludes_pronouns_and_downweighted_keeps_them(self):
        self.tokens[4].inQuote = True
        entities = [
            (4, 4, "PRON_PER", "he"),
            (21, 21, "PROP_PER", "Corwi"),
        ]
        registry = build_character_identity_registry(
            entities, [9, 10], self.tokens, self.quotes
        )
        metadata = candidate_metadata(
            0, 0, entities, self.tokens, self.quotes, registry
        )
        strict = candidate_policy_decision(metadata, "strict_exclusion", "A")
        soft = candidate_policy_decision(metadata, "downweighted", "A")
        self.assertFalse(strict["included"])
        self.assertIn("pronominal_mention_excluded", strict["decision_reasons"])
        self.assertIn("quoted_mention_excluded", strict["decision_reasons"])
        self.assertTrue(soft["included"])
        self.assertLess(soft["priority_penalty"], 0)

    def test_nominal_candidate_requires_identity_or_reporting_evidence(self):
        entities = [(2, 3, "NOM_PER", "the officer")]
        registry = build_character_identity_registry(
            entities, [-1], self.tokens, self.quotes
        )
        metadata = candidate_metadata(
            0, 0, entities, self.tokens, self.quotes, registry
        )
        rejected = candidate_policy_decision(
            metadata, "strict_exclusion", "A"
        )
        self.assertFalse(rejected["included"])
        metadata["has_reporting_link"] = True
        accepted = candidate_policy_decision(
            metadata, "strict_exclusion", "A"
        )
        self.assertTrue(accepted["included"])

    def test_tier_b_uses_global_canonical_anchor_not_locality(self):
        entities = [(1, 1, "PROP_PER", "Gadlem")]
        registry = build_character_identity_registry(
            entities, [4], self.tokens, self.quotes
        )
        metadata = candidate_metadata(
            0, 0, entities, self.tokens, self.quotes, registry,
            local_radius=5,
        )
        self.assertFalse(metadata["is_local"])
        decision = candidate_policy_decision(
            metadata, "strict_exclusion", "A+B"
        )
        self.assertTrue(decision["included"])
        self.assertIn("canonical_character_anchor", decision["decision_reasons"])

    def test_identity_aggregation_uses_max_not_frequency_sum(self):
        entities = [
            (1, 1, "PROP_PER", "Borlú"),
            (5, 5, "PROP_PER", "Inspector Borlú"),
            (8, 8, "PROP_PER", "Gadlem"),
        ]
        registry = build_character_identity_registry(
            entities, [3, 3, 4], self.tokens, self.quotes
        )
        result = aggregate_mention_scores_by_identity(
            {0: 2.0, 1: 1.5, 2: 2.25}, registry
        )
        self.assertEqual(result["coref:3"]["score"], 2.0)
        self.assertEqual(result["coref:3"]["member_candidate_count"], 2)
        self.assertEqual(result["coref:3"]["canonical_mention_index"], 0)


    def test_identity_variant_compares_tiers_and_returns_canonical_mention(self):
        entities = [
            (1, 1, "PROP_PER", "Borlú"),
            (4, 4, "PRON_PER", "he"),
            (40, 40, "PROP_PER", "Gadlem"),
            (10, 10, "PRON_PER", "you"),
        ]
        assignments = [3, 3, 4, 5]
        score_audit = [{
            "quote_index": 0,
            "context_graph_index": 0,
            "candidate_entity_indices": [0, 1, 2, 3],
            "candidate_logits": [1.5, 2.5, 0.8, 4.0],
            "model_candidate_logits": [1.5, 2.5, 0.8, 4.0],
            "candidate_features": [
                {"has_local_reporting_relation": False},
                {"has_local_reporting_relation": False},
                {"has_local_reporting_relation": False},
                {"has_local_reporting_relation": False},
            ],
        }]
        variant_quotes = [(5, 8)]
        registry = build_character_identity_registry(
            entities, assignments, self.tokens, variant_quotes
        )
        embedding_audit = [
            {
                "context_graph_index": 0,
                "quote_indices": [0],
                "quote_embeddings": [[1.0, 0.0]],
                "mention_indices": [0],
                "mention_embeddings": [[1.0, 0.0]],
            },
            {
                "context_graph_index": 1,
                "quote_indices": [1],
                "quote_embeddings": [[0.0, 1.0]],
                "mention_indices": [2],
                "mention_embeddings": [[0.0, 1.0]],
            },
        ]
        global_anchor_scores = build_global_character_anchor_scores(
            registry,
            embedding_audit,
            lambda q_vectors, m_vectors: [
                sum(a * b for a, b in zip(q, m))
                for q, m in zip(q_vectors, m_vectors)
            ],
        )
        strict_a = run_character_identity_variant(
            entities, assignments, self.tokens, variant_quotes,
            score_audit, "strict_exclusion", "A", local_radius=5,
            global_anchor_scores=global_anchor_scores,
        )
        strict_ab = run_character_identity_variant(
            entities, assignments, self.tokens, variant_quotes,
            score_audit, "strict_exclusion", "A+B", local_radius=5,
            global_anchor_scores=global_anchor_scores,
        )
        self.assertEqual(strict_a["predictions"], [0])
        self.assertEqual(strict_ab["predictions"], [0])
        self.assertEqual(strict_a["quote_audits"][0]["selected_identity_id"], "coref:3")
        # The remote, established identity enters A+B but not A.
        self.assertEqual(strict_a["quote_audits"][0]["candidate_count"], 1)
        self.assertEqual(strict_ab["quote_audits"][0]["candidate_count"], 2)

    def test_unique_reporting_subject_overrides_model_ranking(self):
        entities = [
            (1, 1, "PROP_PER", "Borlú"),
            (8, 8, "PROP_PER", "Gadlem"),
        ]
        score_audit = [{
            "quote_index": 0,
            "context_graph_index": 0,
            "candidate_entity_indices": [0, 1],
            "candidate_logits": [0.1, 5.0],
            "model_candidate_logits": [0.1, 5.0],
            "candidate_features": [
                {"has_local_reporting_relation": True,
                 "reporting_verb": "say", "reporting_verb_index": 12},
                {"has_local_reporting_relation": False},
            ],
        }]
        result = run_character_identity_variant(
            entities, [3, 4], self.tokens, self.quotes,
            score_audit, "strict_exclusion", "A", local_radius=20,
        )
        self.assertEqual(result["predictions"], [0])
        self.assertEqual(
            result["quote_audits"][0]["selection_reason"],
            "unique_syntactic_reporting_subject",
        )

    def test_vocative_turn_state_only_fills_unresolved_immediate_response(self):
        tokens = make_tokens(24)
        tokens[2].deprel = "vocative"
        tokens[3].text = "?"
        tokens[6].text = "Yes"
        quotes = [(0, 3), (6, 8)]
        entities = [
            (10, 10, "PROP_PER", "Borlú"),
            (2, 2, "PROP_PER", "Gadlem"),
            (14, 14, "PROP_PER", "Gadlem"),
        ]
        registry = build_character_identity_registry(
            entities, [3, 4, 4], tokens, quotes
        )
        predictions, audit = apply_conservative_vocative_turn_state(
            [0, None], entities, tokens, quotes, registry
        )
        self.assertEqual(predictions, [0, 2])
        self.assertEqual(len(audit), 1)
        self.assertEqual(
            audit[0]["reason"],
            "unresolved_immediate_response_to_unique_vocative",
        )

    def test_vocative_turn_state_does_not_override_existing_prediction(self):
        tokens = make_tokens(24)
        tokens[2].deprel = "vocative"
        tokens[3].text = "?"
        quotes = [(0, 3), (6, 8)]
        entities = [
            (10, 10, "PROP_PER", "Borlú"),
            (2, 2, "PROP_PER", "Gadlem"),
            (14, 14, "PROP_PER", "Gadlem"),
        ]
        registry = build_character_identity_registry(
            entities, [3, 4, 4], tokens, quotes
        )
        predictions, audit = apply_conservative_vocative_turn_state(
            [0, 2], entities, tokens, quotes, registry
        )
        self.assertEqual(predictions, [0, 2])
        self.assertEqual(audit, [])


    def test_single_proper_noun_nominal_can_name_character_but_generic_description_cannot(self):
        entities = [
            (1, 2, "NOM_PER", "The Beast"),
            (5, 6, "NOM_PER", "the boss"),
        ]
        self.tokens[2].pos = "PROPN"
        registry = build_character_identity_registry(
            entities, [7, -1], self.tokens, self.quotes
        )
        beast = registry.identity_for_mention(0)
        boss = registry.identity_for_mention(1)
        self.assertEqual(beast.label, "The Beast")
        self.assertEqual(beast.label_kind, "descriptive")
        self.assertIsNone(boss.label)


    def test_global_anchor_scoring_uses_remote_context_embedding(self):
        entities = [
            (1, 1, "PROP_PER", "Borlú"),
            (40, 40, "PROP_PER", "Gadlem"),
        ]
        registry = build_character_identity_registry(
            entities, [3, 4], self.tokens, [(20, 24)]
        )
        embedding_audit = [
            {
                "context_graph_index": 0,
                "quote_indices": [0],
                "quote_embeddings": [[1.0, 0.0]],
                "mention_indices": [0],
                "mention_embeddings": [[1.0, 0.0]],
            },
            {
                "context_graph_index": 1,
                "quote_indices": [1],
                "quote_embeddings": [[0.0, 1.0]],
                "mention_indices": [1],
                "mention_embeddings": [[0.0, 1.0]],
            },
        ]
        scores = build_global_character_anchor_scores(
            registry,
            embedding_audit,
            lambda q_vectors, m_vectors: [
                sum(a * b for a, b in zip(q, m))
                for q, m in zip(q_vectors, m_vectors)
            ],
        )
        remote = scores[0][0]["coref:4"]
        self.assertEqual(remote["raw_score"], 0.0)
        self.assertEqual(remote["anchor_embedding_context_index"], 1)
        self.assertEqual(remote["score_source"], "cross_context_canonical_anchor")



    def test_downweighted_policy_keeps_mentions_inside_target_quote(self):
        entities = [
            (1, 1, "PROP_PER", "Borlú"),
            (21, 21, "PRON_PER", "you"),
        ]
        registry = build_character_identity_registry(
            entities, [3, 3], self.tokens, self.quotes
        )
        metadata = candidate_metadata(
            0, 1, entities, self.tokens, self.quotes, registry
        )
        strict = candidate_policy_decision(metadata, "strict_exclusion", "A")
        downweighted = candidate_policy_decision(metadata, "downweighted", "A")
        self.assertFalse(strict["included"])
        self.assertIn("inside_target_quote", strict["decision_reasons"])
        self.assertTrue(downweighted["included"])
        self.assertAlmostEqual(downweighted["priority_penalty"], -7.0)
        self.assertIn(
            "inside_target_quote_lower_priority",
            downweighted["decision_reasons"],
        )


if __name__ == "__main__":
    unittest.main()
