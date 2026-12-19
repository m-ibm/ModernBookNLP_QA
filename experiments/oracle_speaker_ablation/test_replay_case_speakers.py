import unittest

from replay_case_speakers import (
    _reference_cluster_maps,
    future_candidate_allowed,
    parse_future_windows,
)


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


    def test_reference_mapping_uses_manual_mention_and_orphan_adjudications(self):
        entities = [
            (0, 0, "PROP_PER", "Vilyem Barichi"),
            (1, 1, "PRON_PER", "your"),
            (2, 2, "NOM_PER", "sir"),
        ]
        assignments = [229, 574, 3994]
        reference_rows = [
            {
                "identity": "Vilyem Barichi",
                "speaker": "Vilyem Barichi",
                "expected_speaker": "Vilyem Barichi",
            },
            {
                "identity": "Inspector Borlú",
                "speaker": "Inspector Borlú",
                "expected_speaker": "Inspector Borlú",
            },
        ]
        mention_map, cluster_map = _reference_cluster_maps(
            entities,
            assignments,
            reference_rows,
            manual_mention_identity_map={"2": "Inspector Borlú"},
            manual_cluster_links={"574": "229"},
        )
        self.assertEqual(mention_map["1"], {"Vilyem Barichi"})
        self.assertEqual(mention_map["2"], {"Inspector Borlú"})
        self.assertEqual(cluster_map["574"], {"Vilyem Barichi"})


if __name__ == "__main__":
    unittest.main()
