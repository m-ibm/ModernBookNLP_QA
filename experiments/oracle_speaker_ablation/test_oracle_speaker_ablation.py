import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from oracle_speaker_ablation import (
    b3_metrics,
    build_identity_aliases,
    build_oracle_speaker_map,
    entity_alias_keys,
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
        self.assertEqual(row_count, 2)
        self.assertEqual({row["candidate_text"] for row in rows}, {"Taskin", "the inspector"})
        potential = {row["candidate_text"]: row["candidate_is_potential_speaker"] for row in rows}
        self.assertTrue(potential["Taskin"])
        self.assertFalse(potential["the inspector"])  # post-quote, no reporting-verb link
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


if __name__ == "__main__":
    unittest.main()
