import unittest

from replay_case_speakers import future_candidate_allowed, parse_future_windows


class FutureCandidateWindowTests(unittest.TestCase):
    def test_all_prior_candidates_remain_eligible(self):
        self.assertTrue(future_candidate_allowed(10, 20, 0))
        self.assertTrue(future_candidate_allowed(20, 20, 0))

    def test_future_candidates_obey_inclusive_distance(self):
        self.assertTrue(future_candidate_allowed(21, 20, 1))
        self.assertFalse(future_candidate_allowed(22, 20, 1))
        self.assertTrue(future_candidate_allowed(25, 20, 5))
        self.assertFalse(future_candidate_allowed(26, 20, 5))

    def test_unbounded_keeps_every_future_candidate(self):
        self.assertTrue(future_candidate_allowed(100000, 20, None))

    def test_future_window_parser_is_sorted_and_deduplicated(self):
        self.assertEqual(
            parse_future_windows("10,0,5,10,unbounded"),
            [0, 5, 10, None],
        )

    def test_future_window_parser_rejects_negative_values(self):
        with self.assertRaises(ValueError):
            parse_future_windows("0,-1,unbounded")


if __name__ == "__main__":
    unittest.main()
