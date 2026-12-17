"""Reference-blind candidate retrieval and dialogue-participant features.

This module is dependency-free. It consumes BookNLP-compatible token, entity,
quote records and a per-quote ModernQA top-k audit. Reference labels never
enter these feature builders; they are used only by the evaluation module.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import math
import re
import unicodedata
from typing import Any, Iterable, Mapping, Sequence


SPEECH_VERBS = {
    "say", "ask", "reply", "answer", "tell", "shout", "yell", "whisper",
    "cry", "call", "murmur", "mutter", "snap", "scream", "speak", "add",
    "remark", "insist", "announce", "exclaim", "retort", "continue",
    "demand", "suggest", "observe", "protest", "warn", "enquire", "inquire",
}
COMMUNICATION_VERBS = SPEECH_VERBS | {
    "write", "email", "message", "phone", "radio", "notify", "inform",
    "greet", "address", "invite", "summon",
}
INTERACTION_VERBS = {
    "approach", "arrive", "come", "enter", "join", "return", "appear",
    "leave", "depart", "exit", "follow", "meet", "face", "turn", "look",
    "watch", "stare", "glance", "nod", "wave", "point", "gesture", "hand",
    "give", "take", "pass", "touch", "hold", "grab", "push", "pull",
    "lead", "accompany", "escort", "confront", "embrace", "shake",
    "sit", "stand", "wait", "walk", "run", "step", "move",
}
ROLE_PREFIXES = {
    "mr", "mrs", "ms", "miss", "dr", "doctor", "professor", "prof",
    "inspector", "detective", "senior", "chief", "commissar", "sergeant",
    "officer", "captain", "lieutenant", "major", "colonel", "constable",
    "marshal", "minister", "president", "judge", "sir", "dame", "lord",
    "lady", "father", "mother", "uncle", "aunt",
}
GENERIC_NAMES = {
    "person", "unknown", "anonymous", "unidentified", "speaker", "caller",
    "man", "woman", "boy", "girl", "agent", "officer", "guard", "policeman",
    "policewoman", "detective", "inspector", "soldier", "driver", "narrator",
    "group", "crowd", "people", "they", "sir", "theboss", "boss",
}
SUBJECT_DEPS = {"nsubj", "nsubj:pass", "csubj", "csubj:pass"}
OBJECT_DEPS = {
    "obj", "dobj", "iobj", "pobj", "obl", "dative", "nmod",
    "obj:agent", "obl:arg",
}


def norm(value: Any) -> str:
    value = unicodedata.normalize("NFKD", str(value or "")).casefold()
    value = "".join(c for c in value if not unicodedata.combining(c))
    return "".join(c for c in value if c.isalnum())


def words(value: Any) -> list[str]:
    value = unicodedata.normalize("NFKD", str(value or "")).casefold()
    value = "".join(c for c in value if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", value)


def clean_coref(value: Any) -> str | None:
    value = str(value or "").strip()
    if value.casefold() in {"", "none", "null", "nan", "-1", "n/a"}:
        return None
    return value


def entity_kind(entity: Mapping[str, Any]) -> tuple[str, str]:
    return str(entity.get("prop", "")).upper(), str(entity.get("cat", "")).upper()


def is_person_category(entity: Mapping[str, Any]) -> bool:
    return entity_kind(entity)[1] == "PER"


def is_valid_person(entity: Mapping[str, Any]) -> bool:
    """Stable non-pronominal PER mention, suitable for local candidate retrieval."""
    prop, cat = entity_kind(entity)
    return cat == "PER" and prop != "PRON"


def canonical_name(text: Any) -> str:
    parts = words(text)
    while parts and parts[0] in ROLE_PREFIXES:
        parts.pop(0)
    value = "".join(parts)
    return "" if value in GENERIC_NAMES or len(value) < 3 else value


def build_character_identities(
    entities: Sequence[Mapping[str, Any]],
) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    """Map mentions to conservative name-seeded identities.

    A COREF cluster is used as a character identity only when its unquoted,
    non-pronominal proper-name mentions agree on exactly one role-stripped
    name. Conflicted clusters are split into mention-local identities.
    Generic roles never create global identities by themselves.
    """
    names_by_coref: dict[str, set[str]] = defaultdict(set)
    display_by_coref: dict[str, str] = {}
    for i, entity in enumerate(entities):
        if not is_valid_person(entity):
            continue
        prop, _cat = entity_kind(entity)
        if prop != "PROP" or bool(entity.get("is_quoted")):
            continue
        name = canonical_name(entity.get("text"))
        coref = clean_coref(entity.get("coref"))
        if name and coref is not None:
            names_by_coref[coref].add(name)
            display_by_coref.setdefault(coref, str(entity.get("text") or name))

    safe_corefs = {
        coref: next(iter(names))
        for coref, names in names_by_coref.items()
        if len(names) == 1
    }
    conflicted_corefs = {
        coref for coref, names in names_by_coref.items() if len(names) > 1
    }

    ids: list[str] = []
    labels: dict[str, str] = {}
    for i, entity in enumerate(entities):
        if not is_person_category(entity):
            ids.append("")
            continue
        prop, _cat = entity_kind(entity)
        coref = clean_coref(entity.get("coref"))
        if coref is not None and coref in safe_corefs:
            identity = f"COREF:{coref}"
            label = display_by_coref.get(coref, safe_corefs[coref])
        elif prop == "PRON":
            # Pronouns only resolve to characters through a name-seeded,
            # unambiguous COREF cluster. Unresolved pronouns are never candidates.
            ids.append("")
            continue
        elif coref is None and prop == "PROP":
            # Exact full-name repeats without a COREF ID are grouped only when
            # their surface identity is non-generic; the label remains explicit.
            name = canonical_name(entity.get("text"))
            identity = f"NAME:{name}" if name else f"MENTION:{i}"
            label = str(entity.get("text") or name or identity)
        else:
            # Anonymous nominals and conflicted clusters remain local evidence.
            identity = f"MENTION:{i}"
            label = str(entity.get("text") or identity)
        ids.append(identity)
        labels.setdefault(identity, label)

    diagnostics = {
        "entity_count": len(entities),
        "person_mention_count": sum(is_person_category(e) for e in entities),
        "stable_nonpronominal_person_mention_count": sum(is_valid_person(e) for e in entities),
        "resolved_pronoun_mention_count": sum(
            entity_kind(e)[0] == "PRON" and bool(ids[i])
            for i, e in enumerate(entities)
        ),
        "named_coref_identity_count": len(safe_corefs),
        "conflicted_coref_cluster_count": len(conflicted_corefs),
        "conflicted_coref_ids": sorted(conflicted_corefs),
        "identity_count": len({x for x in ids if x}),
        "identity_policy": (
            "Only unquoted PROP_PER anchors seed a COREF identity; all anchors "
            "within that COREF cluster must agree on one role-stripped name. "
            "Conflicted clusters and unanchored nominal mentions stay mention-local."
        ),
    }
    return ids, labels, diagnostics


def _head_for_entity(
    entity: Mapping[str, Any],
    tokens_by_id: Mapping[int, Mapping[str, Any]],
) -> tuple[int, int, str] | None:
    start, end = int(entity["start"]), int(entity["end"])
    candidates = []
    for token_id in range(start, end + 1):
        token = tokens_by_id.get(token_id)
        if token is None:
            continue
        try:
            parent = int(token.get("dephead", token_id))
        except (TypeError, ValueError):
            continue
        if parent < start or parent > end:
            dep = str(token.get("deprel", "")).casefold()
            candidates.append((0 if dep in SUBJECT_DEPS else 1, token_id, parent, dep))
    if not candidates:
        return None
    _rank, token_id, parent, dep = min(candidates)
    return token_id, parent, dep


def _nearest_quote_for_verb(
    verb_id: int,
    quotes: Sequence[Mapping[str, Any]],
    tokens_by_id: Mapping[int, Mapping[str, Any]],
    window: int,
) -> int | None:
    options: list[tuple[int, int]] = []
    verb = tokens_by_id.get(verb_id, {})
    verb_sentence = verb.get("sentence_id")
    for qi, quote in enumerate(quotes):
        start, end = int(quote["start"]), int(quote["end"])
        if start <= verb_id <= end:
            continue
        if end < verb_id:
            gap = verb_id - end - 1
            if gap <= window:
                options.append((gap, qi))
        elif start > verb_id:
            gap = start - verb_id - 1
            first = tokens_by_id.get(start, {})
            if gap <= window and verb_sentence == first.get("sentence_id"):
                options.append((gap, qi))
    if not options:
        return None
    options.sort()
    if len(options) > 1 and options[0][0] == options[1][0]:
        return None
    return options[0][1]


def _quote_contains(start: int, end: int, quote: Mapping[str, Any]) -> bool:
    return int(start) >= int(quote["start"]) and int(end) <= int(quote["end"])


def _distance_to_quote(start: int, end: int, quote: Mapping[str, Any]) -> int:
    qs, qe = int(quote["start"]), int(quote["end"])
    if end < qs:
        return qs - end - 1
    if start > qe:
        return start - qe - 1
    return 0


def _add_evidence(
    target: dict[str, dict[str, dict[str, Any]]],
    quote_index: int,
    source: str,
    identity: str,
    evidence: Mapping[str, Any],
) -> None:
    if not identity:
        return
    q = target.setdefault(quote_index, {})
    item = q.setdefault(identity, {"identity_id": identity, "sources": [], "evidence": []})
    if source not in item["sources"]:
        item["sources"].append(source)
    item["evidence"].append(dict(evidence))


def extract_quote_evidence(
    tokens: Sequence[Mapping[str, Any]],
    entities: Sequence[Mapping[str, Any]],
    quotes: Sequence[Mapping[str, Any]],
    identity_by_entity: Sequence[str],
    *,
    reporting_window: int = 20,
    local_radius: int = 200,
) -> dict[str, Any]:
    """Extract current-quote reporting, addressee, and narrative evidence."""
    tokens_by_id = {int(t["token_id"]): t for t in tokens}
    reporting: dict[int, dict[str, dict[str, Any]]] = {}
    addressees: dict[int, dict[str, dict[str, Any]]] = {}
    interactions: dict[int, dict[str, dict[str, Any]]] = {}
    local: dict[int, dict[str, dict[str, Any]]] = {}
    verb_arguments: dict[int, list[tuple[int, str, str]]] = defaultdict(list)

    for ei, entity in enumerate(entities):
        identity = identity_by_entity[ei] if ei < len(identity_by_entity) else ""
        if not is_person_category(entity) or not identity:
            continue
        head = _head_for_entity(entity, tokens_by_id)
        if not head:
            continue
        head_id, parent_id, dep = head
        token = tokens_by_id.get(head_id, {})
        predicate_id = parent_id
        parent = tokens_by_id.get(parent_id, {})
        parent_pos = str(parent.get("pos", "")).upper()
        if dep in OBJECT_DEPS and parent_pos in {"ADP", "SCONJ"}:
            # In parses such as "Corwi looked at him", the object mention is
            # attached to the preposition; promote through it to the governing
            # interaction/communication predicate.
            predicate_id = int(parent.get("dephead", parent_id))
        verb = tokens_by_id.get(predicate_id, {})
        lemma = str(verb.get("lemma", "")).casefold()
        if lemma and dep in SUBJECT_DEPS:
            verb_arguments[predicate_id].append((ei, "speaker_subject", dep))
        elif lemma and dep in OBJECT_DEPS:
            verb_arguments[predicate_id].append((ei, "recipient_object", dep))

        if dep in SUBJECT_DEPS and lemma in SPEECH_VERBS:
            qi = _nearest_quote_for_verb(predicate_id, quotes, tokens_by_id, reporting_window)
            if qi is not None:
                _add_evidence(reporting, qi, "reporting_subject", identity, {
                    "entity_index": ei, "mention": entity.get("text", ""),
                    "verb": lemma, "verb_token": predicate_id, "dependency": dep,
                    "distance_tokens": _distance_to_quote(
                        int(entity["start"]), int(entity["end"]), quotes[qi]
                    ),
                })

    # Addressees: (a) explicit vocatives in the current quote; (b) object /
    # recipient arguments of a linked communication verb.
    for qi, quote in enumerate(quotes):
        qs, qe = int(quote["start"]), int(quote["end"])
        for ei, entity in enumerate(entities):
            identity = identity_by_entity[ei] if ei < len(identity_by_entity) else ""
            if not is_person_category(entity) or not identity or not _quote_contains(
                int(entity["start"]), int(entity["end"]), quote
            ):
                continue
            head = _head_for_entity(entity, tokens_by_id)
            dep = head[2] if head else ""
            ent_head_id = head[0] if head else int(entity["start"])
            before = tokens_by_id.get(ent_head_id - 1, {}).get("text", "")
            after = tokens_by_id.get(int(entity["end"]) + 1, {}).get("text", "")
            comma_vocative = str(before) in {",", "—", "–"} or str(after) in {",", "—", "–"}
            is_pronoun = entity_kind(entity)[0] == "PRON"
            if dep in {"vocative", "voc"} or (comma_vocative and not is_pronoun):
                _add_evidence(addressees, qi, "vocative_addressee", identity, {
                    "entity_index": ei, "mention": entity.get("text", ""),
                    "dependency": dep, "comma_vocative_pattern": bool(comma_vocative),
                })

    for verb_id, args in verb_arguments.items():
        verb = tokens_by_id.get(verb_id, {})
        lemma = str(verb.get("lemma", "")).casefold()
        if lemma not in COMMUNICATION_VERBS:
            continue
        speaker_args = [x for x in args if x[1] == "speaker_subject"]
        recipient_args = [x for x in args if x[1] == "recipient_object"]
        if not speaker_args or not recipient_args:
            continue
        quote_index = _nearest_quote_for_verb(verb_id, quotes, tokens_by_id, reporting_window)
        if quote_index is None:
            continue
        for ei, _role, dep in recipient_args:
            identity = identity_by_entity[ei] if ei < len(identity_by_entity) else ""
            _add_evidence(addressees, quote_index, "communication_recipient", identity, {
                "entity_index": ei, "mention": entities[ei].get("text", ""),
                "verb": lemma, "verb_token": verb_id, "dependency": dep,
            })

    # Narrative interactions are deliberately local and carry explicit
    # dependency/verb provenance; they are not treated as reporting tags.
    for verb_id, args in verb_arguments.items():
        verb = tokens_by_id.get(verb_id, {})
        lemma = str(verb.get("lemma", "")).casefold()
        if lemma not in INTERACTION_VERBS:
            continue
        sentence = verb.get("sentence_id")
        related = [x for x in args if x[1] in {"speaker_subject", "recipient_object"}]
        if not related:
            continue
        for qi, quote in enumerate(quotes):
            qstart = int(quote["start"])
            q_sentence = tokens_by_id.get(qstart, {}).get("sentence_id")
            gap = abs(qstart - verb_id)
            if gap > local_radius or (
                sentence is not None and q_sentence is not None
                and abs(int(sentence) - int(q_sentence)) > 1
            ):
                continue
            for ei, role, dep in related:
                entity = entities[ei]
                identity = identity_by_entity[ei] if ei < len(identity_by_entity) else ""
                if not is_person_category(entity) or not identity:
                    continue
                _add_evidence(interactions, qi, "narrative_interaction", identity, {
                    "entity_index": ei, "mention": entity.get("text", ""),
                    "verb": lemma, "verb_token": verb_id, "dependency": dep,
                    "argument_role": role, "distance_tokens": gap,
                    "scene_action": (
                        "leave" if lemma in {"leave", "depart", "exit"}
                        else "enter" if lemma in {"enter", "arrive", "approach", "join"}
                        else "interact"
                    ),
                })

    # Local narrative mentions are weak retrieval candidates, not proof that a
    # person is currently present or speaking.
    for qi, quote in enumerate(quotes):
        for ei, entity in enumerate(entities):
            if not is_valid_person(entity) or bool(entity.get("is_quoted")):
                continue
            start, end = int(entity["start"]), int(entity["end"])
            distance = _distance_to_quote(start, end, quote)
            if distance > local_radius:
                continue
            identity = identity_by_entity[ei] if ei < len(identity_by_entity) else ""
            _add_evidence(local, qi, "local_narrative_mention", identity, {
                "entity_index": ei, "mention": entity.get("text", ""),
                "distance_tokens": distance, "position": (
                    "before" if end < int(quote["start"]) else
                    "after" if start > int(quote["end"]) else "overlap"
                ),
            })

    return {
        "reporting": reporting,
        "addressees": addressees,
        "interactions": interactions,
        "local_mentions": local,
    }


def build_quote_runs(
    tokens: Sequence[Mapping[str, Any]],
    quotes: Sequence[Mapping[str, Any]],
    *,
    max_gap_tokens: int = 250,
    max_paragraph_gap: int = 4,
) -> list[int]:
    """Segment quote order using structure only (no reference speaker labels)."""
    tokens_by_id = {int(t["token_id"]): t for t in tokens}
    runs: list[int] = []
    current = -1
    previous = None
    for quote in quotes:
        start, end = int(quote["start"]), int(quote["end"])
        token = tokens_by_id.get(start, {})
        chapter = int(token.get("chapter", 0))
        paragraph = int(token.get("paragraph_id", 0))
        new_run = previous is None
        if previous is not None:
            gap = start - int(previous["end"]) - 1
            previous_token = tokens_by_id.get(int(previous["start"]), {})
            previous_chapter = int(previous_token.get("chapter", 0))
            previous_paragraph = int(previous_token.get("paragraph_id", 0))
            new_run = (
                chapter != previous_chapter
                or gap > max_gap_tokens
                or abs(paragraph - previous_paragraph) > max_paragraph_gap
            )
        if new_run:
            current += 1
        runs.append(current)
        previous = quote
    return runs


def _evidence_identities(
    evidence_by_quote: Mapping[int, Mapping[str, Mapping[str, Any]]],
    quote_index: int,
) -> set[str]:
    return set(evidence_by_quote.get(quote_index, {}).keys())


def build_participant_states(
    quotes: Sequence[Mapping[str, Any]],
    evidence: Mapping[str, Any],
    baseline_speakers: Sequence[str | None],
    run_ids: Sequence[int],
    *,
    history_quotes: int = 6,
) -> list[dict[str, Any]]:
    """Build prediction-only and text-only participants without gold labels.

    State at quote i includes only earlier predicted speakers/roles plus
    independently extracted evidence for quote i. Current baseline predictions
    are added only after the current quote has been represented.
    """
    result: list[dict[str, Any]] = []
    previous_speakers: deque[str] = deque(maxlen=history_quotes)
    previous_text_speakers: deque[str] = deque(maxlen=history_quotes)
    previous_addressees: deque[str] = deque(maxlen=history_quotes)
    previous_scene: deque[str] = deque(maxlen=history_quotes)
    previous_run = None

    for qi, quote in enumerate(quotes):
        run_id = run_ids[qi] if qi < len(run_ids) else qi
        if previous_run is None or run_id != previous_run:
            previous_speakers.clear()
            previous_text_speakers.clear()
            previous_addressees.clear()
            previous_scene.clear()

        reporting = _evidence_identities(evidence.get("reporting", {}), qi)
        current_addressees = _evidence_identities(evidence.get("addressees", {}), qi)
        current_interactions = _evidence_identities(evidence.get("interactions", {}), qi)
        prior_model = set(previous_speakers)
        prior_text = (
            set(previous_text_speakers)
            | set(previous_addressees)
            | set(previous_scene)
        )
        text_speaker_candidates = prior_text | reporting | current_interactions
        prediction_speaker_candidates = prior_model | text_speaker_candidates
        text_participants = text_speaker_candidates | current_addressees
        prediction_participants = prediction_speaker_candidates | current_addressees
        result.append({
            "quote_index": qi,
            "run_id": run_id,
            "previous_predicted_speakers": sorted(prior_model),
            "previous_text_speakers": sorted(set(previous_text_speakers)),
            "previous_addressees": sorted(set(previous_addressees)),
            "previous_narrative_interaction_participants": sorted(set(previous_scene)),
            "reporting_speakers": sorted(reporting),
            "current_addressees": sorted(current_addressees),
            "narrative_interaction_participants": sorted(current_interactions),
            "text_speaker_candidates": sorted(text_speaker_candidates),
            "prediction_speaker_candidates": sorted(prediction_speaker_candidates),
            "text_participants": sorted(text_participants),
            "prediction_only_participants": sorted(prediction_participants),
        })

        # Update state only after saving the pre-decision state for this quote.
        predicted = baseline_speakers[qi] if qi < len(baseline_speakers) else None
        if predicted:
            previous_speakers.append(predicted)
        for identity in sorted(reporting):
            previous_text_speakers.append(identity)
        for identity in sorted(current_addressees):
            previous_addressees.append(identity)
        for identity in sorted(current_interactions):
            previous_scene.append(identity)
        previous_run = run_id

    return result


def build_candidate_pools(
    quote_count: int,
    evidence: Mapping[str, Any],
    participant_states: Sequence[Mapping[str, Any]],
    qa_candidates: Mapping[int, Sequence[Mapping[str, Any]]],
    identity_by_entity: Sequence[str],
) -> list[dict[str, dict[str, Any]]]:
    """Create source-labelled candidate unions; model candidates stay separate."""
    all_pools: list[dict[str, dict[str, Any]]] = []
    for qi in range(quote_count):
        pool: dict[str, dict[str, Any]] = {}

        def add(identity: str, source: str, details: Mapping[str, Any] | None = None):
            if not identity:
                return
            item = pool.setdefault(identity, {
                "identity_id": identity, "sources": [], "evidence": [],
                "model_logit": None, "model_probability": None,
                "model_rank": None,
            })
            if source not in item["sources"]:
                item["sources"].append(source)
            if details:
                item["evidence"].append(dict(details))

        # Current-quote addressees are deliberately NOT injected as speaker
        # candidates for this same quote. They remain in participant state and
        # become retrieval evidence for subsequent quotes via previous_addressees.
        for key, source in (
            ("reporting", "reporting_subject"),
            ("interactions", "narrative_interaction"),
            ("local_mentions", "local_narrative_mention"),
        ):
            for identity, data in evidence.get(key, {}).get(qi, {}).items():
                for detail in data.get("evidence", []):
                    add(identity, source, detail)

        if qi < len(participant_states):
            state = participant_states[qi]
            prior_text_participants = (
                set(state.get("previous_text_speakers", []))
                | set(state.get("previous_addressees", []))
                | set(state.get("previous_narrative_interaction_participants", []))
            )
            for identity in prior_text_participants:
                add(identity, "text_participant_state")
            for identity in state.get("previous_predicted_speakers", []):
                add(identity, "prediction_only_state")

        for candidate in qa_candidates.get(qi, []):
            ei = candidate.get("entity_index")
            if ei is None:
                continue
            try:
                ei = int(ei)
            except (TypeError, ValueError):
                continue
            if not (0 <= ei < len(identity_by_entity)):
                continue
            identity = identity_by_entity[ei]
            if not identity:
                continue
            add(identity, "modernbert_topk", {
                "entity_index": ei,
                "mention": candidate.get("entity_text", ""),
                "model_rank": candidate.get("rank"),
                "model_logit": candidate.get("model_logit", candidate.get("logit")),
            })
            item = pool[identity]
            score = candidate.get("model_logit", candidate.get("logit"))
            if score is not None:
                try:
                    score = float(score)
                    if item["model_logit"] is None or score > item["model_logit"]:
                        item["model_logit"] = score
                        item["model_probability"] = candidate.get("probability")
                        item["model_rank"] = candidate.get("rank")
                except (TypeError, ValueError):
                    pass

        all_pools.append(pool)
    return all_pools


def rank_by_evidence(pool: Mapping[str, Mapping[str, Any]]) -> list[str]:
    weights = {
        "reporting_subject": 8.0,
        "text_participant_state": 5.0,
        "current_addressee": 4.0,
        "prediction_only_state": 3.5,
        "narrative_interaction": 3.0,
        "local_narrative_mention": 1.0,
        "modernbert_topk": 0.5,
    }

    def score(item: Mapping[str, Any]) -> tuple[float, float, str]:
        sources = item.get("sources", [])
        value = sum(weights.get(source, 0.0) for source in sources)
        model_logit = item.get("model_logit")
        model_value = float(model_logit) if model_logit is not None else -math.inf
        return value, model_value, str(item.get("identity_id", ""))

    return [
        key for key, _value in sorted(
            pool.items(), key=lambda pair: score(pair[1]), reverse=True
        )
    ]


def consolidate_qa_audit(
    audit_rows: Iterable[Mapping[str, Any]],
) -> tuple[dict[int, list[dict[str, Any]]], dict[int, dict[str, Any]]]:
    """Keep the same winning context rule as ModernQA and its top-k candidates."""
    by_quote: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in audit_rows:
        try:
            qi = int(row["quote_index"])
        except (KeyError, TypeError, ValueError):
            continue
        by_quote[qi].append(row)

    candidates_by_quote: dict[int, list[dict[str, Any]]] = {}
    diagnostics: dict[int, dict[str, Any]] = {}
    for qi, rows in by_quote.items():
        usable = []
        for row in rows:
            candidates = row.get("candidates") or []
            try:
                top_probability = float(row.get("top1_probability", 0.0))
            except (TypeError, ValueError):
                top_probability = 0.0
            usable.append((top_probability, row))
        usable.sort(key=lambda item: item[0], reverse=True)
        winning = usable[0][1]
        candidates = []
        seen = set()
        for c in winning.get("candidates", []):
            try:
                ei = int(c.get("entity_index"))
            except (TypeError, ValueError):
                continue
            if ei in seen:
                continue
            seen.add(ei)
            candidates.append(dict(c))
        candidates.sort(key=lambda c: (
            int(c.get("rank", 10**9)),
            -float(c.get("model_logit", c.get("logit", -1e9)) or -1e9),
        ))
        candidates_by_quote[qi] = candidates
        diagnostics[qi] = {
            "context_graph_index": winning.get("context_graph_index"),
            "top1_probability": winning.get("top1_probability"),
            "candidate_count": winning.get("candidate_count"),
            "topk_count": len(candidates),
            "winner_selection": "context with highest top1_probability, matching GraphQuotationAttribution.tag",
        }
    return candidates_by_quote, diagnostics


def viterbi_sequence(
    quote_indices: Sequence[int],
    candidate_scores: Mapping[int, Mapping[str, float]],
    addressee_ids: Mapping[int, set[str]],
    *,
    response_bonus: float = 1.0,
    repeat_bonus: float = 0.15,
    switch_penalty: float = -0.1,
) -> dict[int, str | None]:
    """Choose a sequence over each quote's scored candidate set."""
    if not quote_indices:
        return {}
    paths: dict[str, tuple[float, list[str]]] = {}
    for pos, qi in enumerate(quote_indices):
        emissions = candidate_scores.get(qi, {})
        if not emissions:
            if pos == 0:
                paths = {}
            else:
                # Missing candidates break the chain; later quotes start afresh.
                paths = {}
            continue
        if not paths:
            paths = {candidate: (float(score), [candidate]) for candidate, score in emissions.items()}
            continue
        updated: dict[str, tuple[float, list[str]]] = {}
        expected = addressee_ids.get(quote_indices[pos - 1], set())
        for candidate, emission in emissions.items():
            best = None
            for previous, (previous_score, previous_path) in paths.items():
                transition = (
                    response_bonus if candidate in expected else 0.0
                )
                transition += repeat_bonus if candidate == previous else switch_penalty
                total = previous_score + float(emission) + transition
                if best is None or total > best[0]:
                    best = (total, previous_path + [candidate])
            if best is not None:
                updated[candidate] = best
        paths = updated
    if not paths:
        return {qi: None for qi in quote_indices}
    _score, best_path = max(paths.values(), key=lambda item: item[0])
    # Missing candidate slots can shorten the path; map from the end only when
    # all quotes had candidates. The runner splits segments at missing slots.
    return dict(zip(quote_indices, best_path))


def alternation_predictions(
    quote_indices: Sequence[int],
    participants: Sequence[str],
    first_speaker: str | None,
) -> dict[int, str | None]:
    """Strict two-person turn alternation; callers must report coverage."""
    unique = list(dict.fromkeys(x for x in participants if x))
    if len(unique) != 2 or first_speaker not in unique:
        return {qi: None for qi in quote_indices}
    other = unique[1] if unique[0] == first_speaker else unique[0]
    return {
        qi: (first_speaker if i % 2 == 0 else other)
        for i, qi in enumerate(quote_indices)
    }


def write_jsonl(path, rows: Iterable[Mapping[str, Any]]) -> None:
    import json
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
