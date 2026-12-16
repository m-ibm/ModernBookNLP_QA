"""Lightweight opt-in dialogue-context features for ModernBERT speaker ranking.

The features are additive and interpretable. They do not change candidate
generation or trainable model weights. The default ranking mode remains the
model original logits; use dialogue_context only for ablation.
"""
from __future__ import annotations

import math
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


def _quote_link_for_reporting_verb(
    quote_index: int,
    verb_index: int,
    quotes: list[tuple[int, int]],
    tokens: list[Any],
    reporting_window: int,
):
    """Associate a speech verb with the closest quote in the grammatical direction.

    A post-quote tag ("X," the woman said) attaches to the nearest preceding
    quote, never to a following quote that happens to be closer in token count.
    A preposed tag (the woman said, "X") attaches to the next quote, but only
    when verb and quote begin in the same sentence; this avoids stealing a tag
    from the previous utterance in sequences such as "X," she said. "Y".
    """
    q_start, q_end = map(int, quotes[quote_index])
    if q_start <= verb_index <= q_end:
        return False

    if verb_index > q_end:
        preceding = [
            (int(end), qi)
            for qi, (_start, end) in enumerate(quotes)
            if int(end) < verb_index
        ]
        if not preceding:
            return False
        nearest_end, nearest_index = max(preceding)
        return (
            nearest_index == quote_index
            and verb_index - nearest_end <= reporting_window
        )

    following = [
        (int(start), qi)
        for qi, (start, _end) in enumerate(quotes)
        if int(start) > verb_index
    ]
    if not following:
        return False
    nearest_start, nearest_index = min(following)
    if nearest_index != quote_index or nearest_start - verb_index > reporting_window:
        return False

    verb_sentence = _get(tokens[verb_index], "sentence_id", "sentence_ID", default=None)
    quote_sentence = _get(tokens[q_start], "sentence_id", "sentence_ID", default=None)
    return verb_sentence is not None and verb_sentence == quote_sentence


def candidate_dialogue_features(
    quote_index: int,
    entity_index: int,
    quotes: list[tuple[int, int]],
    entities: list[tuple[Any, ...]],
    tokens: list[Any],
    reporting_window: int = 14,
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
    if ner_type == "PER" and prop != "PRON" and is_unquoted and 0 <= start <= end < len(tokens):
        head = _mention_head(start, end, tokens)
        if head is not None:
            _rank, _head_index, parent_index, dep = head
            if dep in SUBJECT_DEPS and 0 <= parent_index < len(tokens):
                verb = tokens[parent_index]
                lemma = str(_get(verb, "lemma", default="")).casefold()
                pos = str(_get(verb, "pos", "POS_tag", default="")).upper()
                if lemma in SPEECH_VERBS and (pos.startswith("V") or not pos):
                    if _quote_link_for_reporting_verb(
                        quote_index, parent_index, quotes, tokens, reporting_window
                    ):
                        linked_verb = lemma
                        linked_verb_index = parent_index

    prior_unquoted_per = (
        ner_type == "PER" and prop != "PRON" and position == "before" and is_unquoted
    )
    if ner_type != "PER" or prop == "PRON":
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
        "reporting_verb": linked_verb,
        "reporting_verb_index": linked_verb_index,
        "has_local_reporting_relation": linked_verb is not None,
        "is_potential_speaker": bool(prior_unquoted_per or linked_verb is not None),
        "logit_bias": float(bias),
    }