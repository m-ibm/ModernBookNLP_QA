import unittest
from types import SimpleNamespace

from booknlp.english.character_identity import (
    aggregate_mention_scores_by_identity,
    build_character_identity_registry,
    candidate_metadata,
    candidate_policy_decision,
)


def make_tokens(count=40):
    return [
        SimpleNamespace(inQuote=False, pos="NOUN", dephead=i, deprel="ROOT")
        for i in range(count)
    ]


class CharacterIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tokens = make_tokens()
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


if __name__ == "__main__":
    unittest.main()
