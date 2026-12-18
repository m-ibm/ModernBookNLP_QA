import re


class QuoteTagger:
    """Tag quoted spans without resetting at ordinary paragraph boundaries.

    For continuous speech spanning several paragraphs, standard editorial
    practice repeats the opening mark at the start of each continuation
    paragraph and places the closing mark only at the end of the final
    paragraph. Such repeated paragraph-opening marks are treated as
    continuation markers.

    Missing closing marks are repaired in-memory by QuoteTagger.repair_text().
    The original input file is never modified.
    """

    # Stable order breaks ties in favour of double quotation marks.
    STYLES = (
        ("double_curly", "“", "”", False),
        ("double_straight", '"', '"', True),
        ("single_curly", "‘", "’", False),
        ("single_straight", "'", "'", True),
    )

    APOSTROPHE_SUFFIXES = {
        "s", "re", "ve", "ll", "d", "m", "t", "em",
        "tis", "twas", "cause", "bout", "round", "til",
        "gainst", "neath", "cept", "nuff", "n",
    }
    NOMINAL_POS = {"NOUN", "PROPN"}
    CHAPTER_NUMBER_WORDS = frozenset(
        "zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty "
        "thirty forty fifty sixty seventy eighty ninety hundred thousand million "
        "billion".split()
    )
    ROMAN_NUMERAL = re.compile(
        r"(?i)^(?=.+)(?:M{0,4}(?:CM|CD|D?C{0,3})"
        r"(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3}))$"
    )

    # Only explicit, conventional chapter headings are treated as boundaries.
    # For callers that already process one chapter per input file, EOF is the
    # chapter boundary.
    CHAPTER_HEADING = re.compile(
        r"^chapter\s+(?:\d+|[ivxlcdm]+|[a-z]+(?:[- ][a-z]+){0,2})"
        r"(?:\s*[:.\-–—]\s*.*)?$",
        re.IGNORECASE,
    )

    def __init__(self):
        self.last_repairs = []
        self.last_warnings = []

    @staticmethod
    def _word_char(char):
        return bool(char) and (char.isalnum() or char == "_")

    @classmethod
    def _text_apostrophe(cls, text, index, in_quote, ignored_offsets):
        char = text[index]
        if char not in ("'", "’"):
            return False
        if index in ignored_offsets:
            return True

        previous = text[index - 1] if index else ""
        following = text[index + 1] if index + 1 < len(text) else ""

        # Contractions and possessives normally remain inside a word token.
        if cls._word_char(previous) and cls._word_char(following):
            return True

        # Common elisions at the start of a token, e.g. ’em and ’tis.
        if not previous or previous.isspace():
            suffix = text[index + 1:index + 12].lower()
            if any(re.match(r"^" + re.escape(value) + r"\b", suffix)
                   for value in cls.APOSTROPHE_SUFFIXES):
                return True

        return False

    @staticmethod
    def _paragraph_starts(text):
        starts = {0}
        for match in re.finditer(r"(?:\r?\n[ \t]*){2,}", text):
            cursor = match.end()
            while cursor < len(text) and text[cursor] in " \t\r":
                cursor += 1
            if cursor < len(text):
                starts.add(cursor)
        return starts

    @classmethod
    def _scan_text(cls, text, style, ignored_offsets=None):
        name, opening, closing, symmetric = style
        ignored_offsets = ignored_offsets or set()
        paragraph_starts = cls._paragraph_starts(text)
        in_quote = False
        opened_at = None
        spans = []
        marker_count = 0
        unmatched_closers = 0

        for index, char in enumerate(text):
            if char != opening and char != closing:
                continue
            if name.startswith("single") and cls._text_apostrophe(
                text, index, in_quote, ignored_offsets
            ):
                continue

            marker_count += 1
            at_paragraph_start = index in paragraph_starts

            if symmetric:
                # A repeated opener at a paragraph start continues the same speech.
                if in_quote and at_paragraph_start:
                    continue
                if in_quote:
                    spans.append((opened_at, index))
                    opened_at = None
                    in_quote = False
                else:
                    opened_at = index
                    in_quote = True
            elif char == opening:
                if not in_quote:
                    opened_at = index
                    in_quote = True
                # An opening mark inside an open quotation is not a closing mark.
                # At paragraph start this is the conventional continuation form.
            elif in_quote:
                spans.append((opened_at, index))
                opened_at = None
                in_quote = False
            else:
                unmatched_closers += 1

        return {
            "style": name,
            "opening": opening,
            "closing": closing,
            "symmetric": symmetric,
            "in_quote": in_quote,
            "opened_at": opened_at,
            "spans": spans,
            "marker_count": marker_count,
            "unmatched_closers": unmatched_closers,
        }

    @classmethod
    def _choose_text_style(cls, text, ignored_offsets=None):
        scans = [
            cls._scan_text(text, style, ignored_offsets)
            for style in cls.STYLES
        ]
        chosen_index, chosen = max(
            enumerate(scans),
            key=lambda item: (item[1]["marker_count"], -item[0]),
        )
        return chosen if chosen["marker_count"] else None

    @classmethod
    def _chapter_ranges(cls, text, tokens=None):
        """Split text at detected chapter-heading paragraph starts.

        Token paragraph structure is preferred because a heading and the first
        narrative sentence can belong to the same paragraph. A preceding
        separator paragraph is not inspected by its literal contents: the
        heading is recognised at the start of its own paragraph group.
        """
        starts = []

        if tokens:
            groups = cls._paragraph_groups(tokens)
            for group_number, (_, indices) in enumerate(groups):
                if group_number and cls._is_chapter_heading_group(tokens, indices):
                    # If a standalone separator paragraph immediately precedes
                    # the heading, begin the new chapter at that paragraph.
                    boundary_group = group_number
                    previous_indices = groups[group_number - 1][1]
                    if cls._is_separator_group(tokens, previous_indices):
                        boundary_group -= 1
                    boundary_index = groups[boundary_group][1][0]
                    start = getattr(tokens[boundary_index], "startByte", None)
                    if start is not None:
                        start = int(start)
                        if 0 < start < len(text):
                            starts.append(start)

        # Retain support for callers without token information and for text
        # with conventional standalone headings.
        if not starts:
            offset = 0
            for line in text.splitlines(keepends=True):
                if offset > 0 and cls.CHAPTER_HEADING.fullmatch(line.strip()):
                    starts.append(offset)
                offset += len(line)

        starts = sorted(set(starts))
        if not starts:
            return [(0, len(text))]

        boundaries = [0] + starts + [len(text)]
        return [
            (left, right)
            for left, right in zip(boundaries[:-1], boundaries[1:])
            if left < right
        ]

    @classmethod
    def _apostrophe_offsets(cls, tokens):
        """Use spaCy's token/POS information for apostrophes outside words."""
        ignored = set()
        if not tokens:
            return ignored

        for token_index, token in enumerate(tokens):
            token_text = token.text
            start = getattr(token, "startByte", None)
            if start is None:
                continue

            # Apostrophe internal to a token: contractions, possessives, names.
            for char_index, char in enumerate(token_text):
                if char in ("'", "’"):
                    previous = token_text[char_index - 1] if char_index else ""
                    following = token_text[char_index + 1] if char_index + 1 < len(token_text) else ""
                    if cls._word_char(previous) and cls._word_char(following):
                        ignored.add(start + char_index)

            pos = getattr(token, "pos", "")
            fine_pos = getattr(token, "fine_pos", "")

            # spaCy commonly tags a detached possessive apostrophe as POS.
            if token_text in ("'", "’") and fine_pos == "POS":
                ignored.add(start)

            # Handle tokenizers that split a contraction suffix into its own token.
            if token_text[:1] in ("'", "’") and token_text[1:].lower() in cls.APOSTROPHE_SUFFIXES:
                if token_index > 0:
                    previous = tokens[token_index - 1].text
                    if previous and cls._word_char(previous[-1]):
                        ignored.add(start)

            # Detached plural possessive (dogs' bowls): POS can vary by tokenizer,
            # so use the surrounding nominal tags as a conservative additional cue.
            if token_text in ("'", "’") and not fine_pos and pos in ("PUNCT", ""):
                if 0 < token_index < len(tokens) - 1:
                    previous_pos = getattr(tokens[token_index - 1], "pos", "")
                    next_pos = getattr(tokens[token_index + 1], "pos", "")
                    if previous_pos in cls.NOMINAL_POS and next_pos in cls.NOMINAL_POS:
                        ignored.add(start)

        return ignored

    def repair_text(self, text, tokens=None):
        """Close an unmatched opening delimiter at each explicit chapter/EOF.

        The repaired string is returned to the caller for tokenization. The
        original source text is not edited. Stray closing marks are logged but
        are not 'fixed' by inventing a missing opening mark.
        """
        self.last_repairs = []
        self.last_warnings = []
        if not text:
            return text

        ignored_offsets = self._apostrophe_offsets(tokens)
        output = []

        for chapter_number, (start, end) in enumerate(self._chapter_ranges(text, tokens), 1):
            segment = text[start:end]
            segment_apostrophes = {
                offset - start for offset in ignored_offsets
                if start <= offset < end
            }
            chosen = self._choose_text_style(segment, segment_apostrophes)
            if chosen is None:
                output.append(segment)
                continue

            if chosen["unmatched_closers"]:
                self.last_warnings.append({
                    "chapter": chapter_number,
                    "type": "unmatched_closing_delimiter",
                    "count": chosen["unmatched_closers"],
                    "style": chosen["style"],
                })

            if chosen["in_quote"]:
                close_mark = chosen["closing"]
                content_end = len(segment.rstrip())
                if content_end:
                    segment = segment[:content_end] + close_mark + segment[content_end:]
                    self.last_repairs.append({
                        "chapter": chapter_number,
                        "style": chosen["style"],
                        "closing_mark": close_mark,
                        "inserted_at_character": start + content_end,
                        "inserted_before_trailing_whitespace": True,
                    })

            output.append(segment)

        return "".join(output)

    @classmethod
    def _token_apostrophe(cls, tokens, token_index, char_index, in_quote):
        token_text = tokens[token_index].text
        char = token_text[char_index]
        if char not in ("'", "’"):
            return False

        previous = token_text[char_index - 1] if char_index else ""
        following = token_text[char_index + 1] if char_index + 1 < len(token_text) else ""
        if cls._word_char(previous) and cls._word_char(following):
            return True

        if char_index == 0 and token_text[1:].lower() in cls.APOSTROPHE_SUFFIXES:
            if token_index > 0:
                previous_token = tokens[token_index - 1].text
                if previous_token and cls._word_char(previous_token[-1]):
                    return True

        if token_text in ("'", "’") and not in_quote:
            token = tokens[token_index]
            if getattr(token, "fine_pos", "") == "POS":
                return True
            if 0 < token_index < len(tokens) - 1:
                previous_pos = getattr(tokens[token_index - 1], "pos", "")
                next_pos = getattr(tokens[token_index + 1], "pos", "")
                if previous_pos in cls.NOMINAL_POS and next_pos in cls.NOMINAL_POS:
                    return True

        return False

    @classmethod
    def _paragraph_groups(cls, tokens):
        groups = []
        for index, token in enumerate(tokens):
            paragraph_id = getattr(token, "paragraph_id", 0)
            if not groups or groups[-1][0] != paragraph_id:
                groups.append((paragraph_id, [index]))
            else:
                groups[-1][1].append(index)
        return groups

    @staticmethod
    def _is_separator_group(tokens, indices):
        """Recognise a standalone structural separator without matching its text.

        Separator paragraphs are punctuation/symbol-only groups or one
        all-uppercase marker token. Ordinary prose groups are not separators.
        """
        if not indices:
            return False
        texts = [str(tokens[index].text) for index in indices]
        joined = "".join(texts)
        if not joined:
            return False
        if all(not character.isalnum() for character in joined):
            return True
        return len(indices) == 1 and joined.isupper() and len(joined) >= 5

    @classmethod
    def _is_chapter_heading_group(cls, tokens, indices):
        """Return whether a paragraph group starts with a conventional heading.

        The remainder of the group may contain the first prose sentence. The
        number may be Arabic, Roman, or spelled out; standalone hyphen tokens
        in compound number words (for example, Forty - Two) are accepted.
        """
        if len(indices) < 2 or tokens[indices[0]].text.casefold() != "chapter":
            return False

        first_number = str(tokens[indices[1]].text).strip(".,:;()[]{}")
        if first_number.isdigit() or cls.ROMAN_NUMERAL.fullmatch(first_number):
            return True

        number_count = 0
        expecting_number = False
        for index in indices[1:]:
            word = str(tokens[index].text).casefold().strip(".,:;()[]{}")
            if word in cls.CHAPTER_NUMBER_WORDS:
                number_count += 1
                expecting_number = False
            elif word in {"-", "–", "—", "and"}:
                if number_count == 0 or expecting_number:
                    return False
                expecting_number = True
            else:
                break

        return number_count > 0 and not expecting_number

    @classmethod
    def _token_chapter_segments(cls, tokens):
        groups = cls._paragraph_groups(tokens)
        starts = [0]
        for group_number, (_, indices) in enumerate(groups):
            if group_number and cls._is_chapter_heading_group(tokens, indices):
                # Carry a separator paragraph with the chapter that follows it.
                boundary_group = group_number
                previous_indices = groups[group_number - 1][1]
                if cls._is_separator_group(tokens, previous_indices):
                    boundary_group -= 1
                starts.append(groups[boundary_group][1][0])
        starts = sorted(set(starts))
        boundaries = starts + [len(tokens)]
        return [
            tokens[left:right]
            for left, right in zip(boundaries[:-1], boundaries[1:])
            if left < right
        ]

    @classmethod
    def _scan_tokens(cls, tokens, style):
        name, opening, closing, symmetric = style
        in_quote = False
        opened_at = None
        spans = []
        marker_count = 0
        last_paragraph = object()

        for token_index, token in enumerate(tokens):
            paragraph_id = getattr(token, "paragraph_id", 0)
            at_paragraph_start = paragraph_id != last_paragraph
            last_paragraph = paragraph_id

            for char_index, char in enumerate(token.text):
                if char != opening and char != closing:
                    continue
                if name.startswith("single") and cls._token_apostrophe(
                    tokens, token_index, char_index, in_quote
                ):
                    continue

                marker_count += 1
                at_paragraph_open = at_paragraph_start and char_index == 0

                if symmetric:
                    if in_quote and at_paragraph_open:
                        continue
                    if in_quote:
                        spans.append((opened_at, token.token_id))
                        opened_at = None
                        in_quote = False
                    else:
                        opened_at = token.token_id
                        in_quote = True
                elif char == opening:
                    if not in_quote:
                        opened_at = token.token_id
                        in_quote = True
                elif in_quote:
                    spans.append((opened_at, token.token_id))
                    opened_at = None
                    in_quote = False

            at_paragraph_start = False

        if in_quote and tokens:
            # Defensive fallback for direct callers that skipped repair_text().
            spans.append((opened_at, tokens[-1].token_id))

        return {
            "style": name,
            "marker_count": marker_count,
            "spans": spans,
        }

    @classmethod
    def _choose_token_style(cls, tokens):
        scans = [
            cls._scan_tokens(tokens, style)
            for style in cls.STYLES
        ]
        _, chosen = max(
            enumerate(scans),
            key=lambda item: (item[1]["marker_count"], -item[0]),
        )
        return chosen

    def tag(self, toks):
        for token in toks:
            token.inQuote = False

        predictions = []
        for chapter_tokens in self._token_chapter_segments(toks):
            if not chapter_tokens:
                continue
            chosen = self._choose_token_style(chapter_tokens)
            predictions.extend(chosen["spans"])

        # Token IDs are contiguous and 0-based in BookNLP's pipeline.
        for start, end in predictions:
            for token_id in range(start, end + 1):
                if 0 <= token_id < len(toks):
                    toks[token_id].inQuote = True

        return predictions
