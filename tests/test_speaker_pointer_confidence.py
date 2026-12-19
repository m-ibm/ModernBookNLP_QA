import math
import unittest

from booknlp.english.speaker_pointer_confidence import (
    evaluate_speaker_pointer,
    validate_confidence_thresholds,
)


class SpeakerPointerConfidenceTests(unittest.TestCase):
    def test_zero_thresholds_preserve_legacy_candidate_selection(self):
        # A sole candidate is accepted with defaults, but receives no margin
        # credit from its mechanically certain one-item softmax.
        self.assertEqual(
            evaluate_speaker_pointer(1.0, 0.0, 1),
            (True, None),
        )

    def test_min_probability_can_abstain(self):
        self.assertEqual(
            evaluate_speaker_pointer(0.54, 0.20, 4, min_probability=0.60),
            (False, "below_min_probability"),
        )

    def test_min_margin_can_abstain(self):
        self.assertEqual(
            evaluate_speaker_pointer(0.72, 0.08, 4, min_margin=0.10),
            (False, "below_min_margin"),
        )

    def test_margin_accepts_clear_winner(self):
        self.assertEqual(
            evaluate_speaker_pointer(0.82, 0.61, 3, 0.70, 0.40),
            (True, None),
        )

    def test_single_candidate_has_zero_margin(self):
        self.assertEqual(
            evaluate_speaker_pointer(1.0, 0.0, 1, min_margin=0.01),
            (False, "below_min_margin"),
        )

    def test_no_candidate_is_not_a_speaker(self):
        self.assertEqual(
            evaluate_speaker_pointer(None, None, 0),
            (False, "no_candidates"),
        )

    def test_non_finite_confidence_is_rejected(self):
        self.assertEqual(
            evaluate_speaker_pointer(math.nan, 0.0, 2),
            (False, "invalid_confidence"),
        )

    def test_invalid_thresholds_fail_fast(self):
        for value in (-0.01, 1.01, math.inf, math.nan, "not-a-number"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_confidence_thresholds(value, 0.0)


if __name__ == "__main__":
    unittest.main()
