import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ModernBookNLP"))
from booknlp.english.litbank_quote import QuoteTagger


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:['’][A-Za-z0-9_]+)*|[“”‘’\"']|[^\w\s]")


def make_tokens(text):
    """A small deterministic token fixture with the fields used by BookNLP."""
    tokens = []
    for match in TOKEN_RE.finditer(text):
        prefix = text[:match.start()]
        paragraph_id = len(re.findall(r"(?:\r?\n[ \t]*){2,}", prefix))
        word = match.group(0)
        pos = "NOUN" if word.lower() in {"dogs", "bowls", "owner", "says"} else "X"
        fine_pos = ""
        if word in {"'", "’"}:
            previous = tokens[-1] if tokens else None
            fine_pos = "POS" if previous and previous.text.lower() in {"dogs"} else ""
        tokens.append(SimpleNamespace(
            text=word,
            token_id=len(tokens),
            paragraph_id=paragraph_id,
            startByte=match.start(),
            pos=pos,
            fine_pos=fine_pos,
            inQuote=False,
        ))
    return tokens


class QuoteTaggerTests(unittest.TestCase):
    def setUp(self):
        self.tagger = QuoteTagger()

    def test_balanced_straight_quotes_toggle(self):
        text = 'He said "hello." Then he left.'
        tokens = make_tokens(text)
        self.assertEqual(self.tagger.tag(tokens), [(2, 5)])
        self.assertTrue(all(token.inQuote for token in tokens[2:6]))

    def test_balanced_curly_quotes(self):
        text = "He said “hello.” Then he left."
        tokens = make_tokens(text)
        spans = self.tagger.tag(tokens)
        self.assertEqual(len(spans), 1)
        self.assertEqual(tokens[spans[0][0]].text, "“")
        self.assertEqual(tokens[spans[0][1]].text, "”")

    def test_contractions_are_not_quote_delimiters(self):
        text = "Don't say it's theirs; we're ready."
        tokens = make_tokens(text)
        self.assertEqual(self.tagger.repair_text(text, tokens), text)
        self.assertEqual(self.tagger.tag(tokens), [])


    def test_single_quote_dialogue_after_reporting_verb(self):
        text = "He says 'hello'."
        tokens = make_tokens(text)
        self.assertEqual(self.tagger.repair_text(text, tokens), text)
        self.assertEqual(len(self.tagger.tag(tokens)), 1)

    def test_possessive_apostrophe_is_not_quote_delimiter(self):
        text = "The dogs' bowls are clean."
        tokens = make_tokens(text)
        self.assertEqual(self.tagger.repair_text(text, tokens), text)
        self.assertEqual(self.tagger.tag(tokens), [])

    def test_unmatched_straight_opening_is_closed_at_eof(self):
        text = 'He said "hello.'
        tokens = make_tokens(text)
        repaired = self.tagger.repair_text(text, tokens)
        self.assertEqual(repaired, 'He said "hello."')
        self.assertEqual(len(self.tagger.last_repairs), 1)
        self.assertEqual(self.tagger.last_repairs[0]["closing_mark"], '"')

    def test_unmatched_curly_opening_is_closed_at_eof(self):
        text = "He said “hello."
        repaired = self.tagger.repair_text(text, make_tokens(text))
        self.assertEqual(repaired, "He said “hello.”")

    def test_multi_paragraph_quotation_continues(self):
        text = "“First paragraph.\n\n“Second paragraph.”"
        tokens = make_tokens(text)
        repaired = self.tagger.repair_text(text, tokens)
        self.assertEqual(repaired, text)
        spans = self.tagger.tag(make_tokens(repaired))
        self.assertEqual(len(spans), 1)
        self.assertEqual(make_tokens(repaired)[spans[0][0]].text, "“")
        self.assertEqual(make_tokens(repaired)[spans[0][1]].text, "”")


    def test_straight_quote_continues_across_paragraphs(self):
        text = '"First paragraph.\n\n"Second paragraph."'
        self.assertEqual(self.tagger.repair_text(text, make_tokens(text)), text)
        self.assertEqual(len(self.tagger.tag(make_tokens(text))), 1)

    def test_apostrophes_are_ignored_in_later_chapter_too(self):
        text = 'Chapter 1\n\n"Speech."\n\nChapter 2\n\nThe dogs\' bowls are clean.'
        tokens = make_tokens(text)
        self.assertEqual(self.tagger.repair_text(text, tokens), text)

    def test_unmatched_quote_is_repaired_before_next_chapter(self):
        text = "Chapter 1\n\n“Speech without a closer.\n\nChapter 2\n\n“New speech.”"
        repaired = self.tagger.repair_text(text, make_tokens(text))
        self.assertIn("“Speech without a closer.”\n\nChapter 2", repaired)
        spans = self.tagger.tag(make_tokens(repaired))
        self.assertEqual(len(spans), 2)

    def test_heading_prefix_splits_shared_heading_and_body_paragraphs(self):
        text = "Chapter One “unfinished speech.\n\nChapter Two “new speech.”"
        tokens = make_tokens(text)

        segments = self.tagger._token_chapter_segments(tokens)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[1][0].text, "Chapter")

        # The repair pass must use the same token-derived chapter boundary.
        repaired = self.tagger.repair_text(text, tokens)
        self.assertEqual(
            repaired,
            "Chapter One “unfinished speech.”\n\nChapter Two “new speech.”",
        )
        spans = self.tagger.tag(make_tokens(repaired))
        self.assertEqual(len(spans), 2)

    def test_numeric_roman_and_compound_spelled_chapter_numbers(self):
        for heading in (
            "Chapter 3 First prose sentence.",
            "Chapter IV First prose sentence.",
            "Chapter Forty - Two First prose sentence.",
        ):
            with self.subTest(heading=heading):
                tokens = make_tokens("Previous prose.\n\n" + heading)
                self.assertEqual(len(self.tagger._token_chapter_segments(tokens)), 2)

    def test_word_chapter_in_ordinary_prose_is_not_a_boundary(self):
        text = "chapter was the word he used.\n\nThe next paragraph follows."
        tokens = make_tokens(text)
        self.assertEqual(len(self.tagger._token_chapter_segments(tokens)), 1)

    def test_heading_after_separator_paragraph_needs_no_separator_literal(self):
        for separator in ("* * *", "DIVIDER_MARKER"):
            with self.subTest(separator=separator):
                text = (
                    "Previous prose.\\n\\n"
                    + separator
                    + "\\n\\nChapter Three First prose sentence."
                )
                tokens = make_tokens(text)
                segments = self.tagger._token_chapter_segments(tokens)
                separator_token = next(
                    token for token in tokens if token.text == separator.split()[0]
                )
                self.assertEqual(len(segments), 2)
                self.assertEqual(segments[1][0].token_id, separator_token.token_id)

    def test_nested_alternate_delimiter_does_not_close_outer_quote(self):
        text = '"Outer speech with \'inner words\' still speaking."'
        repaired = self.tagger.repair_text(text, make_tokens(text))
        self.assertEqual(repaired, text)
        spans = self.tagger.tag(make_tokens(repaired))
        self.assertEqual(len(spans), 1)

    def test_multiple_quotes_in_one_paragraph(self):
        text = "“Hello.” “Goodbye.”"
        self.assertEqual(len(self.tagger.tag(make_tokens(text))), 2)

    def test_unmatched_closer_is_logged_not_repaired_with_new_opener(self):
        text = "A stray closer ” and ordinary text."
        repaired = self.tagger.repair_text(text, make_tokens(text))
        self.assertEqual(repaired, text)
        self.assertTrue(any(
            warning["type"] == "unmatched_closing_delimiter"
            for warning in self.tagger.last_warnings
        ))
        self.assertEqual(self.tagger.last_repairs, [])

    def test_tagging_resets_previous_quote_flags(self):
        tokens = make_tokens('“quoted”')
        self.tagger.tag(tokens)
        self.assertTrue(all(token.inQuote for token in tokens))
        plain = make_tokens("ordinary text.")
        self.tagger.tag(plain)
        self.assertFalse(any(token.inQuote for token in plain))


if __name__ == "__main__":
    unittest.main()
