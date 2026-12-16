"""Lightweight opt-in dialogue-context features for ModernBERT speaker ranking.

The features are additive and interpretable. They do not change candidate
generation or trainable model weights. The default ranking mode remains the
model original logits; use dialogue_context only for ablation.
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from typing import Any

SPEECH_VERBS = {
    "say", "ask", "reply", "answer", "tell", "shout", "yell", "whisper",
    "cry", "call", "murmur", "mutter", "snap", "scream", "speak", "add",
    "remark", "insist", "demand", "respond", "retort", "exclaim", "request",
    "announce", "continue", "begin", "interrupt", "protest", "suggest",
    "warn", "wonder", "query", "question", "state", "note", "observe",
}
SUBJECT_DEPS = {"nsubj", "nsubjpass", "csubj", "csubjpass"}


def _get(obj: Any, *names: str, default=None):
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def _in_quote(token: Any) -> bool:
    value = _get(token, "inQuote", "in_quote", default=False)
    if isinstance(value, str):
        return value.strip().casefold() in {"true", "1", "yes"}
    return bool(value)


def _mention_head(start: int, end: int, tokens: list[Any]):
    """Find the mention token whose dependency head lies outside the span."""
    heads = []
    for index in range(start, end + 1):
        token = tokens[index]
        dephead = _get(token, "dephead", "syntactic_head_ID", default=index)
        try:
            dephead = int(dephead)
        except (TypeError, ValueError):
            continue
        if dephead < start or dephead > end:
            dep = str(_get(token, "deprel", "dependency_relation", default="")).casefold()
            heads.append((0 if dep in SUBJECT_DEPS else 1, index, dephead, dep))
    return min(heads) if heads else None


def build_quote_position_index(quotes: list[tuple[int, int]]) -> dict[str, tuple]:
    """Build sorted quote-start/end indexes for repeated local linkage checks."""
    preceding = tuple(sorted(
        (int(end), index) for index, (_start, end) in enumerate(quotes)
    ))
    following = tuple(sorted(
        (int(start), index) for index, (start, _end) in enumerate(quotes)
    ))
    return {"preceding": preceding, "following": following}


def _quote_link_for_reporting_verb(
    quote_index: int,
    verb_index: int,
    quotes: list[tuple[int, int]],
    tokens: list[Any],
    reporting_window: int,
    quote_position_index: dict[str, tuple] | None = None,
):
    """Associate a speech verb with the nearest quote in a plausible direction.

    A post-quote tag attaches to the preceding quote unless a same-sentence
    following quote is even closer, as in: "What do you want?" Corwi said,
    "We'll tell you." A following quote in a new sentence is not eligible,
    which prevents a tag after "X," she said. "Y" from being stolen by Y.
    """
    q_start, q_end = map(int, quotes[quote_index])
    if q_start <= verb_index <= q_end:
        return False

    position_index = quote_position_index or build_quote_position_index(quotes)
    previous_positions = position_index["preceding"]
    next_positions = position_index["following"]
    options = []

    previous_index = bisect_left(previous_positions, (verb_index, -1)) - 1
    if previous_index >= 0:
        nearest_end, nearest_quote_index = previous_positions[previous_index]
        gap = verb_index - nearest_end
        if gap <= reporting_window:
            options.append((gap, nearest_quote_index))

    next_index = bisect_right(next_positions, (verb_index, len(quotes) + 1))
    if next_index < len(next_positions):
        nearest_start, nearest_quote_index = next_positions[next_index]
        gap = nearest_start - verb_index
        if gap <= reporting_window:
            verb_sentence = _get(tokens[verb_index], "sentence_id", "sentence_ID", default=None)
            quote_sentence = _get(tokens[nearest_start], "sentence_id", "sentence_ID", default=None)
            if verb_sentence is not None and verb_sentence == quote_sentence:
                options.append((gap, nearest_quote_index))

    if not options:
        return False
    options.sort()
    if len(options) > 1 and options[0][0] == options[1][0]:
        return False
    return options[0][1] == quote_index


def candidate_dialogue_features(
    quote_index: int,
    entity_index: int,
    quotes: list[tuple[int, int]],
    entities: list[tuple[Any, ...]],
    tokens: list[Any],
    reporting_window: int = 14,
    quote_position_index: dict[str, tuple] | None = None,
    speech_verbs: set[str] | None = None,
) -> dict[str, Any]:
    """Return auditable position/reporting features and an additive logit bias."""
    q_start, q_end = map(int, quotes[quote_index])
    start, end, category, _text = entities[entity_index]
    start, end = int(start), int(end)
    parts = str(category).split("_", 1)
    prop = parts[0] if len(parts) == 2 else ""
    ner_type = parts[-1]
    is_unquoted = (
        0 <= start <= end < len(tokens)
        and not _in_quote(tokens[start])
        and not _in_quote(tokens[end])
    )
    if end < q_start:
        position = "before"
        distance = q_start - end - 1
    elif start > q_end:
        position = "after"
        distance = start - q_end - 1
    else:
        position = "overlap"
        distance = 0

    linked_verb = None
    linked_verb_index = None
    mention_head = None
    head_pos = ""
    if ner_type == "PER" and prop != "PRON" and is_unquoted and 0 <= start <= end < len(tokens):
        mention_head = _mention_head(start, end, tokens)
        if mention_head is not None:
            _rank, head_index, parent_index, dep = mention_head
            head_pos = str(_get(tokens[head_index], "pos", "POS_tag", default="")).upper()
            if dep in SUBJECT_DEPS and head_pos != "PRON" and 0 <= parent_index < len(tokens):
                verb = tokens[parent_index]
                lemma = str(_get(verb, "lemma", default="")).casefold()
                pos = str(_get(verb, "pos", "POS_tag", default="")).upper()
                active_speech_verbs = SPEECH_VERBS if speech_verbs is None else speech_verbs
                if lemma in active_speech_verbs and (pos.startswith("V") or not pos):
                    if _quote_link_for_reporting_verb(
                        quote_index, parent_index, quotes, tokens, reporting_window,
                        quote_position_index,
                    ):
                        linked_verb = lemma
                        linked_verb_index = parent_index

    # NOM_PER can contain a pronominal head ("someone", "neither of us").
    # Such expressions are not stable character mentions to use as speaker ids.
    pronominal_head = head_pos == "PRON"
    is_person_candidate = ner_type == "PER" and prop != "PRON" and not pronominal_head
    prior_unquoted_per = (
        is_person_candidate and position == "before" and is_unquoted
    )
    if not is_person_candidate:
        bias = -4.0
    elif not is_unquoted:
        bias = -4.5
    elif linked_verb is not None:
        bias = 3.0
    elif prior_unquoted_per:
        bias = 0.65 + 0.75 * math.exp(-max(0, distance) / 80.0)
    elif position == "after":
        bias = -1.0
    else:
        bias = -0.75

    return {
        "position": position,
        "distance_tokens": distance,
        "is_unquoted": is_unquoted,
        "is_prior_unquoted_per": prior_unquoted_per,
        "is_pronominal_head": pronominal_head,
        "reporting_verb": linked_verb,
        "reporting_verb_index": linked_verb_index,
        "has_local_reporting_relation": linked_verb is not None,
        "is_potential_speaker": bool(prior_unquoted_per or linked_verb is not None),
        "logit_bias": float(bias),
    }