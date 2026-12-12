import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ModernBookNLP" / "booknlp" / "english"))

from modernbooknlp_candidate_reranker import chapter_groups_from_tokens, rerank_quote_mentions


class Token:
    def __init__(self, text):
        self.text = text


class CandidateRerankerTests(unittest.TestCase):
    def test_sum_aggregates_mentions_by_identity(self):
        result = rerank_quote_mentions(
            [(10, 12)], {0: [(0, .20), (1, .25), (2, .25), (3, .30)]},
            [3], [1, 2, 2, 3],
        )
        self.assertEqual(result, [1])

    def test_coref_zero_is_narrator_identity(self):
        result = rerank_quote_mentions(
            [(10, 12)], {0: [(0, .35), (1, .30), (2, .25)]},
            [1], [0, 2, 3],
        )
        self.assertEqual(result, [0])

    def test_max_aggregation(self):
        result = rerank_quote_mentions(
            [(10, 12)], {0: [(0, .28), (1, .27), (2, .40)]},
            [0], [4, 4, 5], identity_aggregation="max",
        )
        self.assertEqual(result, [2])

    def test_dialogue_neighbour_prior(self):
        result = rerank_quote_mentions(
            [(10, 12), (20, 22)],
            {0: [(0, .8), (1, .2)], 1: [(2, .40), (3, .38)]},
            [0, 3], [7, 8, 8, 7],
            dialogue_weight=.5, dialogue_max_gap_tokens=20,
        )
        self.assertEqual(result, [0, 3])

    def test_dialogue_prior_stops_at_chapter_boundary(self):
        result = rerank_quote_mentions(
            [(10, 12), (20, 22)],
            {0: [(0, .8), (1, .2)], 1: [(2, .40), (3, .38)]},
            [0, 2], [7, 8, 8, 7],
            dialogue_weight=.5, dialogue_max_gap_tokens=20,
            dialogue_groups=[1, 2],
        )
        self.assertEqual(result, [0, 2])

    def test_abstention_by_identity_margin(self):
        result = rerank_quote_mentions(
            [(10, 12)], {0: [(0, .40), (1, .38)]},
            [0], [7, 8], abstain_margin=.05,
        )
        self.assertEqual(result, [None])

    def test_missing_candidate_scores_falls_back_to_baseline(self):
        result = rerank_quote_mentions(
            [(10, 12), (20, 22)], {0: [(0, .8)]},
            [0, 1], [0, 1],
        )
        self.assertEqual(result, [0, 1])

    def test_missing_coref_is_not_narrator_zero(self):
        result = rerank_quote_mentions(
            [(10, 12)], {0: [(0, .8), (1, .2)]},
            [0], [None, 0],
        )
        self.assertEqual(result, [1])

    def test_prepared_text_chapter_markers(self):
        tokens = [Token("before"), Token("NEWCHAPTERABC"), Token("after"), Token("NEWCHAPTERABC")]
        self.assertEqual(chapter_groups_from_tokens([(0, 0), (2, 2), (3, 3)], tokens), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
