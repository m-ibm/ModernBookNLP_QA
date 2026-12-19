import unittest
from types import SimpleNamespace

from booknlp.english.dialogue_context_ranking import (
    build_quote_position_index,
    candidate_dialogue_features,
)


def make_tokens(size):
    return [
        SimpleNamespace(
            token_id=i, text=f"t{i}", inQuote=False, dephead=i,
            deprel="dep", lemma=f"t{i}", pos="NOUN",
            sentence_id=0, paragraph_id=0,
        )
        for i in range(size)
    ]


class DialogueContextRankingTests(unittest.TestCase):
    def test_precomputed_quote_index_matches_default_linkage(self):
        tokens = make_tokens(16)
        tokens[8].dephead = 10
        tokens[8].deprel = "nsubj"
        tokens[10].lemma = "say"
        tokens[10].pos = "VERB"
        quotes = [(4, 5), (12, 13)]
        entities = [(8, 8, "PROP_PER", "Corwi")]
        index = build_quote_position_index(quotes)
        ordinary = candidate_dialogue_features(1, 0, quotes, entities, tokens)
        indexed = candidate_dialogue_features(
            1, 0, quotes, entities, tokens, quote_position_index=index
        )
        self.assertEqual(ordinary, indexed)

    def test_prior_unquoted_per_mention_gets_small_positive_bias(self):
        tokens = make_tokens(12)
        quotes = [(5, 6)]
        entities = [(1, 1, "PROP_PER", "Borlú")]
        features = candidate_dialogue_features(0, 0, quotes, entities, tokens)
        self.assertEqual(features["position"], "before")
        self.assertTrue(features["is_prior_unquoted_per"])
        self.assertTrue(features["is_potential_speaker"])
        self.assertGreater(features["logit_bias"], 0)

    def test_post_quote_candidate_requires_local_reporting_subject_link(self):
        tokens = make_tokens(12)
        tokens[8].dephead = 10
        tokens[8].deprel = "nsubj"
        tokens[10].lemma = "say"
        tokens[10].pos = "VERB"
        quotes = [(4, 5)]
        entities = [(8, 8, "NOM_PER", "the woman")]
        features = candidate_dialogue_features(0, 0, quotes, entities, tokens)
        self.assertEqual(features["position"], "after")
        self.assertTrue(features["has_local_reporting_relation"])
        self.assertEqual(features["reporting_verb"], "say")
        self.assertTrue(features["is_potential_speaker"])
        self.assertEqual(features["logit_bias"], 3.0)

    def test_unrelated_future_introduction_is_not_a_candidate(self):
        tokens = make_tokens(12)
        quotes = [(4, 5)]
        entities = [(9, 9, "PROP_PER", "later character")]
        features = candidate_dialogue_features(0, 0, quotes, entities, tokens)
        self.assertEqual(features["position"], "after")
        self.assertFalse(features["has_local_reporting_relation"])
        self.assertFalse(features["is_potential_speaker"])
        self.assertLess(features["logit_bias"], 0)

    def test_mention_inside_dialogue_is_not_a_speaker_candidate(self):
        tokens = make_tokens(12)
        tokens[4].inQuote = True
        quotes = [(4, 5)]
        entities = [(4, 4, "PROP_PER", "Yohan")]
        features = candidate_dialogue_features(0, 0, quotes, entities, tokens)
        self.assertFalse(features["is_unquoted"])
        self.assertFalse(features["is_potential_speaker"])
        self.assertLess(features["logit_bias"], -4.0)

    def test_reporting_verb_can_belong_to_following_quote(self):
        tokens = make_tokens(16)
        tokens[8].dephead = 10
        tokens[8].deprel = "nsubj"
        tokens[10].lemma = "say"
        tokens[10].pos = "VERB"
        quotes = [(4, 5), (12, 13)]
        entities = [(8, 8, "PROP_PER", "Corwi")]
        previous_quote = candidate_dialogue_features(0, 0, quotes, entities, tokens)
        following_quote = candidate_dialogue_features(1, 0, quotes, entities, tokens)
        self.assertFalse(previous_quote["has_local_reporting_relation"])
        self.assertTrue(following_quote["has_local_reporting_relation"])

    def test_pronominal_nominal_is_not_a_stable_speaker_candidate(self):
        tokens = make_tokens(12)
        tokens[8].pos = "PRON"
        tokens[8].dephead = 10
        tokens[8].deprel = "nsubj"
        tokens[10].lemma = "say"
        tokens[10].pos = "VERB"
        quotes = [(4, 5)]
        entities = [(8, 8, "NOM_PER", "someone")]
        features = candidate_dialogue_features(0, 0, quotes, entities, tokens)
        self.assertTrue(features["is_pronominal_head"])
        self.assertFalse(features["is_potential_speaker"])
        self.assertIsNone(features["reporting_verb"])

    def test_reporting_verb_must_be_closest_to_target_quote(self):
        tokens = make_tokens(20)
        tokens[7].dephead = 9
        tokens[7].deprel = "nsubj"
        tokens[9].lemma = "say"
        tokens[9].pos = "VERB"
        quotes = [(2, 3), (10, 11)]
        tokens[10].sentence_id = 1  # the next quote is a new sentence
        entities = [(7, 7, "NOM_PER", "the woman")]
        previous_quote = candidate_dialogue_features(0, 0, quotes, entities, tokens)
        next_quote = candidate_dialogue_features(1, 0, quotes, entities, tokens)
        self.assertTrue(previous_quote["has_local_reporting_relation"])
        self.assertFalse(next_quote["has_local_reporting_relation"])


if __name__ == "__main__":
    unittest.main()
