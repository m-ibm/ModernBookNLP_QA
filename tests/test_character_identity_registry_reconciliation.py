import unittest
from types import SimpleNamespace

from booknlp.english.character_identity import (
    build_character_identity_registry,
    candidate_metadata,
    candidate_policy_decision,
)


def make_tokens(count=80):
    return [
        SimpleNamespace(
            inQuote=False, pos="NOUN", dephead=i, deprel="ROOT",
            text=f"w{i}",
        )
        for i in range(count)
    ]


class CharacterIdentityRegistryReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.tokens = make_tokens()
        self.quotes = [(40, 44)]

    def _build(self, entities, corefs, names, narrator_name=None):
        return build_character_identity_registry(
            entities, corefs, self.tokens, self.quotes,
            name_assignments=names,
            narrator_name=narrator_name,
        )

    def test_unique_component_alias_merges_to_one_full_name(self):
        entities = [
            (1, 1, "PROP_PER", "Borlú"),
            (20, 21, "PROP_PER", "Tyador Borlú"),
        ]
        self.tokens[1].pos = "PROPN"
        self.tokens[20].pos = "PROPN"
        self.tokens[21].pos = "PROPN"
        registry = self._build(entities, [11, 12], [101, 102])
        first = registry.identity_for_mention(0)
        second = registry.identity_for_mention(1)
        self.assertIs(first, second)
        self.assertTrue(first.has_clean_named_anchor)
        self.assertEqual(first.label, "Tyador Borlú")
        self.assertEqual(first.canonical_mention_index, 1)

    def test_shorter_full_name_is_not_merged_into_suffix_name(self):
        entities = [
            (1, 2, "PROP_PER", "John Smith"),
            (10, 12, "PROP_PER", "John Smith Jr"),
        ]
        for index in (1, 2, 10, 11, 12):
            self.tokens[index].pos = "PROPN"
        registry = self._build(entities, [11, 12], [101, 101])
        self.assertNotEqual(
            registry.identity_for_mention(0).identity_id,
            registry.identity_for_mention(1).identity_id,
        )

    def test_coreference_does_not_merge_suffix_namesakes(self):
        entities = [
            (1, 2, "PROP_PER", "John Smith"),
            (10, 12, "PROP_PER", "John Smith Jr"),
            (20, 20, "PRON_PER", "he"),
        ]
        for index in (1, 2, 10, 11, 12):
            self.tokens[index].pos = "PROPN"
        registry = self._build(entities, [11, 11, 11], [101, 101, -1])
        first = registry.identity_for_mention(0)
        second = registry.identity_for_mention(1)
        pronoun = registry.identity_for_mention(2)
        self.assertNotEqual(first.identity_id, second.identity_id)
        self.assertTrue(pronoun.identity_conflict)
        self.assertNotEqual(pronoun.identity_id, first.identity_id)
        self.assertNotEqual(pronoun.identity_id, second.identity_id)

    def test_identical_names_in_distinct_clusters_are_not_auto_merged(self):
        entities = [
            (1, 2, "PROP_PER", "John Smith"),
            (10, 11, "PROP_PER", "John Smith"),
        ]
        for index in (1, 2, 10, 11):
            self.tokens[index].pos = "PROPN"
        registry = self._build(entities, [11, 12], [101, 102])
        self.assertNotEqual(
            registry.identity_for_mention(0).identity_id,
            registry.identity_for_mention(1).identity_id,
        )

    def test_repeated_distinctive_nominal_can_be_local_candidate(self):
        entities = [
            (1, 2, "NOM_PER", "the crop-haired one"),
            (10, 11, "NOM_PER", "the crop-haired one"),
        ]
        registry = self._build(entities, [11, 11], [-1, -1])
        identity = registry.identity_for_mention(0)
        self.assertEqual(identity.label, "the crop-haired one")
        self.assertTrue(identity.is_established)
        self.assertFalse(identity.has_clean_named_anchor)
        metadata = candidate_metadata(
            0, 0, entities, self.tokens, self.quotes, registry
        )
        decision = candidate_policy_decision(metadata, "strict_exclusion", "A")
        self.assertTrue(decision["included"])
        global_decision = candidate_policy_decision(
            metadata, "strict_exclusion", "A+B"
        )
        self.assertFalse(global_decision["included"])

    def test_shared_given_name_is_not_used_as_unique_alias(self):
        entities = [
            (1, 2, "PROP_PER", "John Smith"),
            (10, 11, "PROP_PER", "John Doe"),
            (20, 20, "PROP_PER", "John"),
        ]
        for index in (1, 2, 10, 11, 20):
            self.tokens[index].pos = "PROPN"
        registry = self._build(entities, [11, 12, 13], [101, 102, 103])
        ids = {
            registry.identity_for_mention(index).identity_id
            for index in range(3)
        }
        self.assertEqual(len(ids), 3)

    def test_coreference_cluster_with_two_named_people_is_split(self):
        entities = [
            (1, 1, "PROP_PER", "Borlú"),
            (10, 10, "PROP_PER", "Gadlem"),
            (20, 20, "PRON_PER", "he"),
        ]
        self.tokens[1].pos = "PROPN"
        self.tokens[10].pos = "PROPN"
        registry = self._build(entities, [55, 55, 55], [101, 102, -1])
        borlu = registry.identity_for_mention(0)
        gadlem = registry.identity_for_mention(1)
        pronoun = registry.identity_for_mention(2)
        self.assertNotEqual(borlu.identity_id, gadlem.identity_id)
        self.assertNotEqual(pronoun.identity_id, borlu.identity_id)
        self.assertNotEqual(pronoun.identity_id, gadlem.identity_id)
        self.assertTrue(pronoun.identity_conflict)
        self.assertEqual(registry.conflicted_coref_cluster_count, 1)
        metadata = candidate_metadata(
            0, 2, entities, self.tokens, self.quotes, registry
        )
        decision = candidate_policy_decision(metadata, "downweighted", "A")
        self.assertFalse(decision["included"])
        self.assertIn(
            "conflicted_coreference_identity", decision["decision_reasons"]
        )

    def test_person_and_place_mentions_do_not_share_character_identity(self):
        entities = [
            (1, 1, "PROP_PER", "Borlú"),
            (5, 5, "PROP_GPE", "Besźel"),
        ]
        self.tokens[1].pos = "PROPN"
        registry = self._build(entities, [8, 8], [101, 101])
        person = registry.identity_for_mention(0)
        self.assertIsNotNone(person)
        self.assertEqual(person.member_mention_indices, [0])
        self.assertIsNone(registry.identity_for_mention(1))
        self.assertEqual(registry.ignored_non_person_mention_count, 1)

    def test_generic_roles_do_not_establish_or_become_global_anchors(self):
        entities = [
            (1, 1, "PROP_PER", "sir"),
            (5, 5, "NOM_PER", "the boss"),
            (10, 10, "NOM_PER", "Inspector"),
        ]
        self.tokens[10].pos = "PROPN"
        registry = self._build(entities, [7, 7, 7], [101, -1, -1])
        identity = registry.identity_for_mention(0)
        self.assertEqual(identity.identity_id, registry.identity_for_mention(1).identity_id)
        self.assertIsNone(identity.label)
        self.assertFalse(identity.is_established)
        self.assertFalse(identity.has_clean_named_anchor)
        metadata = candidate_metadata(
            0, 0, entities, self.tokens, self.quotes, registry
        )
        decision = candidate_policy_decision(metadata, "strict_exclusion", "A+B")
        self.assertFalse(decision["included"])
        self.assertIn("identity_not_established", decision["decision_reasons"])

    def test_narrator_coref_zero_can_resolve_to_named_character(self):
        entities = [
            (1, 1, "PROP_PER", "Borlú"),
            (10, 10, "PRON_PER", "I"),
            (20, 23, "NOM_PER", "one of the writers"),
        ]
        self.tokens[1].pos = "PROPN"
        registry = self._build(entities, [0, 0, 0], [101, -1, -1])
        borlu = registry.identity_for_mention(0)
        self.assertIs(borlu, registry.identity_for_mention(1))
        self.assertIs(borlu, registry.identity_for_mention(2))
        self.assertTrue(borlu.is_narrator)
        self.assertTrue(borlu.has_clean_named_anchor)
        self.assertEqual(borlu.label, "Borlú")
        self.assertEqual(borlu.canonical_mention_index, 0)
        metadata = candidate_metadata(
            0, 0, entities, self.tokens, self.quotes, registry
        )
        decision = candidate_policy_decision(metadata, "strict_exclusion", "A+B")
        self.assertTrue(decision["included"])

    def test_explicit_narrator_name_links_unseeded_coref_zero(self):
        entities = [
            (1, 1, "PROP_PER", "Borlú"),
            (20, 20, "PRON_PER", "I"),
        ]
        self.tokens[1].pos = "PROPN"
        registry = self._build(
            entities, [12, 0], [101, -1], narrator_name="Inspector Borlú"
        )
        borlu = registry.identity_for_mention(0)
        narrator = registry.identity_for_mention(1)
        self.assertIs(borlu, narrator)
        self.assertTrue(borlu.is_narrator)
        self.assertTrue(borlu.has_clean_named_anchor)
        self.assertEqual(registry.narrator_resolution["status"], "resolved")
        self.assertEqual(
            registry.narrator_resolution["matched_identity_id"],
            borlu.identity_id,
        )

    def test_conflicting_narrator_hint_does_not_mark_wrong_name_as_narrator(self):
        entities = [
            (1, 1, "PROP_PER", "Borlú"),
            (10, 10, "PROP_PER", "Gadlem"),
            (20, 20, "PRON_PER", "I"),
        ]
        self.tokens[1].pos = "PROPN"
        self.tokens[10].pos = "PROPN"
        registry = self._build(
            entities, [11, 0, 0], [101, 102, -1], narrator_name="Borlú"
        )
        borlu = registry.identity_for_mention(0)
        gadlem = registry.identity_for_mention(1)
        narrator = registry.identity_for_mention(2)
        self.assertFalse(borlu.is_narrator)
        self.assertFalse(gadlem.is_narrator)
        self.assertTrue(narrator.is_narrator)
        self.assertTrue(narrator.identity_conflict)
        self.assertEqual(registry.narrator_resolution["status"], "coreference_conflict")

    def test_ambiguous_narrator_name_hint_does_not_force_a_match(self):
        entities = [
            (1, 2, "PROP_PER", "John Smith"),
            (10, 11, "PROP_PER", "John Doe"),
            (20, 20, "PRON_PER", "I"),
        ]
        for index in (1, 2, 10, 11):
            self.tokens[index].pos = "PROPN"
        registry = self._build(
            entities, [11, 12, 0], [101, 102, -1], narrator_name="John"
        )
        narrator = registry.identity_for_mention(2)
        self.assertTrue(narrator.is_narrator)
        self.assertFalse(narrator.has_clean_named_anchor)
        self.assertEqual(registry.narrator_resolution["status"], "ambiguous_name")
        self.assertNotEqual(
            narrator.identity_id, registry.identity_for_mention(0).identity_id
        )
        self.assertNotEqual(
            narrator.identity_id, registry.identity_for_mention(1).identity_id
        )

    def test_ambiguous_narrator_cluster_is_not_forced_onto_either_name(self):
        entities = [
            (1, 1, "PROP_PER", "Borlú"),
            (10, 10, "PROP_PER", "Gadlem"),
            (20, 20, "PRON_PER", "I"),
        ]
        self.tokens[1].pos = "PROPN"
        self.tokens[10].pos = "PROPN"
        registry = self._build(entities, [0, 0, 0], [101, 102, -1])
        borlu = registry.identity_for_mention(0)
        gadlem = registry.identity_for_mention(1)
        narrator_pronoun = registry.identity_for_mention(2)
        self.assertNotEqual(borlu.identity_id, gadlem.identity_id)
        self.assertNotEqual(narrator_pronoun.identity_id, borlu.identity_id)
        self.assertNotEqual(narrator_pronoun.identity_id, gadlem.identity_id)
        self.assertTrue(narrator_pronoun.is_narrator)
        self.assertFalse(narrator_pronoun.has_clean_named_anchor)
        metadata = candidate_metadata(
            0, 2, entities, self.tokens, self.quotes, registry
        )
        decision = candidate_policy_decision(metadata, "downweighted", "A")
        self.assertFalse(decision["included"])
        self.assertIn(
            "conflicted_coreference_identity", decision["decision_reasons"]
        )


if __name__ == "__main__":
    unittest.main()
