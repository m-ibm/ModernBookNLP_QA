import unittest
from types import SimpleNamespace

from oracle_speaker_ablation import (
    b3_metrics,
    build_identity_aliases,
    build_oracle_speaker_map,
    norm,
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


if __name__ == "__main__":
    unittest.main()
