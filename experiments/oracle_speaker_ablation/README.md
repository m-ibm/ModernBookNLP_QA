# Oracle-speaker coreference ablation

This experiment uses the delimiter-aware quote parser from PR #14. It runs
entity detection and ModernBERT attribution once, then invokes LitBankCoref
twice with identical source mentions, initial name clusters, gender estimates,
quote spans, model weights and settings.

The second pass replaces only the speaker-mention pointer for a quote when:
- its corrected quote span aligns strongly to one dialogue row in book.csv;
- that reference identity is named rather than anonymous or unknown; and
- BookNLP detected at least one unquoted, non-pronominal PER mention that
  uniquely matches the reference identity.

A single canonical entity mention is reused for all quotes from that identity.
No entity or mention is inserted. All unaligned or unanchorable quotes retain
the normal ModernBERT speaker pointer.

This is an upper-bound diagnostic: the oracle may point to an existing
character mention anywhere in the book. It is not a deployable speaker model.
The project reference is maintained annotation, not independently adjudicated
gold truth.

## Run

From the repository root, checked out at PR #14 or its merged equivalent:

    python experiments/oracle_speaker_ablation/oracle_speaker_ablation.py \
      --source /path/to/Chapter_Book.txt \
      --reference-csv "/path/to/book(5).csv" \
      --output-dir /path/to/oracle_speaker_ablation

Defaults: big BookNLP checkpoints, en_core_web_sm, ModernBookNLP joint QA
(modern_qa=True, direct_qa=False), and pronominalCorefOnly=True. Checkpoints
are expected under ~/booknlp_models; use --model-path to override.

Optional settings:
- `--direct-qa` uses the separate direct-QA checkpoint as a separate ablation.
- `--min-speaker-probability` abstains when the strongest eligible candidate's
  softmax probability is below the supplied value (0–1).
- `--min-speaker-margin` abstains when the top-1 minus top-2 candidate
  probability is below the supplied value (0–1).
- `--speaker-ranking-mode dialogue_context` adds deterministic dialogue features
  to candidate logits; `model` (the default) preserves original ModernBERT ranking.
- `--threshold-grid` evaluates multiple confidence policies after one ModernBERT
  pass; details below.
- `--allow-non-pronominal-coref` changes the coreference setting; do not use it
  when comparing against the default run.

Both confidence thresholds default to `0.0`, preserving the existing
best-candidate behavior. A single-candidate context has a probability margin
of `0.0`: its softmax probability of 1.0 is mechanical and does not establish
that the model distinguished it from a competitor. Configure a positive
minimum margin to abstain on such cases. When a gate rejects a candidate,
the speaker pointer is `None`; this means low-confidence abstention, not a
learned UNKNOWN/absent-speaker prediction.

The probabilities and margins are relative to the candidate set in the winning
context window; they are not calibrated probabilities of true speaker identity.
Use the existing `MODERNBOOKNLP_QA_AUDIT` JSONL export (now including top-2,
margin, candidate count, configured thresholds, final pointer, and abstention
reason) to inspect the score distributions before selecting thresholds. Do not
hard-code thresholds for one novel.

### Evaluate confidence thresholds in one attribution run

Use the following from the repository root (with your usual source/reference
paths). Leave the two individual threshold flags unset when using the grid:

    python experiments/oracle_speaker_ablation/oracle_speaker_ablation.py \
      --source "/path/to/Chapter_Book.txt" \
      --reference-csv "/path/to/book(5).csv" \
      --output-dir Working_files/threshold_grid_model \
      --threshold-grid "0:0,0.20:0.05,0.30:0.10,0.40:0.15,0.50:0.20,0.60:0.25"

This performs ModernBERT attribution once at zero thresholds, then re-runs
LitBankCoref on deep copies of the same mentions for each threshold pair. It
writes `speaker_pointer_threshold_grid.csv`, with pointer coverage/abstention,
quote-speaker B-cubed F1, first-person pronoun B-cubed F1, and changes from the
unthresholded run. The `0:0` row is the no-abstention comparison. The CSV is
specific to the current ranking mode and model outputs.

Start with a modest grid and inspect the precision/coverage trade-off. Do not
assume the largest thresholds are best: abstention may protect precision but
can split coreference chains and reduce recall. Pick thresholds on a held-out
book or held-out chapters, not by optimizing this one book alone.

## Outputs

- Book.entities, Book.quotes, Book.book: ordinary predicted-speaker baseline.
- Book.oracle.entities, Book.oracle.quotes, Book.oracle.book: oracle pass.
- oracle_speaker_alignment.csv: quote-level alignment, anchor and fallback.
- no_anchor_quote_audit.csv: every remaining aligned no-anchor quote, its
  baseline pointer, and nearby non-pronominal PER mentions for manual review.
  Non-PER categories are excluded. Each row marks whether the mention is prior
  and unquoted, appears inside dialogue, or is linked to this quote by a local
  speech-reporting verb. An unrelated future introduction is not marked as a
  potential speaker.
- oracle_speaker_summary.json: machine-readable metrics and configuration.
- oracle_speaker_report.md: concise results.

COREF 0 is treated as a narrator only when it resolves to one clean named identity or a unique explicit `--narrator-name` hint is supplied. Otherwise its unresolved pronouns remain an ineligible narrator/conflicted identity, not a speaker identity guessed from the reference labels.

## Validation and interpretation

Run the oracle experiment's model-independent tests without initializing neural models:

    PYTHONPATH=ModernBookNLP:experiments/oracle_speaker_ablation \
      python -m unittest discover \
      -s experiments/oracle_speaker_ablation -p 'test_*.py' -v

Run the confidence-gate tests without loading PyTorch or ModernBERT:

    PYTHONPATH=ModernBookNLP \
      python -m unittest discover \
      -s tests -p 'test_speaker_pointer_confidence.py' -v

    PYTHONPATH=ModernBookNLP \
      python -m unittest discover \
      -s tests -p 'test_dialogue_context_ranking.py' -v

The end-to-end run needs the regular ModernBookNLP dependencies, local
BookNLP checkpoints, and ModernBERT weights. The runner checks that
QuoteTagger.repair_text exists so it cannot silently run with the old parser.

The report gives coverage separately from accuracy. Reference spans are character offsets into the unmodified source. If PR #14 inserts any delimiter during quote repair, the runner stops rather than silently comparing offsets in different text versions. The supplied The City & The City rerun has an empty repair log. B-cubed scores are
calculated only on reference-aligned quote spans; first-person diagnostics
include I/me/my/mine/myself mentions inside those aligned quotes. Results from
one book are diagnostic and do not establish cross-book generalization.

The oracle alias matcher includes unique individual name components (including
given names) as well as full names and suffixes. An individual component is a
valid anchor only when it maps to exactly one reference identity; shared names
and surnames remain ambiguous. Regression tests cover unique and shared
components.

Every run now creates `no_anchor_quote_audit.csv` after the corrected matcher
has been applied. It contains each remaining aligned quote with no safe anchor,
its reference identity/speaker, baseline attribution pointer, and plausible
non-pronominal PER candidates within 250 tokens by default (configurable via
`--no-anchor-context-tokens`). Each candidate is a separate row. The export
keeps prior unquoted PER mentions and post-quote mentions explicitly linked to
the target quote by a nearby speech-reporting verb. It excludes non-PER
categories, quoted mentions, and unrelated later introductions. Quotes with
no plausible local PER candidate still receive a placeholder row. This is a
review aid, not an automatic speaker decision.

### Dialogue-context ranking ablation

The opt-in `dialogue_context` ranking mode adds an interpretable adjustment to
the ModernBERT candidate logits:
- a small positive prior for previously introduced, unquoted PER mentions;
- a stronger positive score when a mention is syntactically the subject of a
  local speech-reporting verb (for example, a post-quote tag such as
  `“What do you want?” a woman asked`) and that verb is closest to this quote;
- penalties for quoted mentions, pronouns, and unrelated candidates introduced
  after the target quote.

It does not change candidate generation or model weights. Context features and
the original model logit are included in the optional QA JSONL audit. Use a
separate output directory for comparison:

    python experiments/oracle_speaker_ablation/oracle_speaker_ablation.py \
      --source "/path/to/Chapter_Book.txt" \
      --reference-csv "/path/to/book(5).csv" \
      --output-dir Working_files/dialogue_context_ranking \
      --speaker-ranking-mode dialogue_context

For a fair comparison, first run the same command without the ranking flag
(or specify `--speaker-ranking-mode model`). Then compare baseline attribution
and oracle-assisted diagnostics. The confidence threshold grid can also be
combined with either ranking mode, but do not mix results across modes when
choosing confidence thresholds.


## Character-identity candidate ablation (strict/downweighted × Tier A/A+B)

Run all four variants in one ModernBERT inference run:

    python experiments/oracle_speaker_ablation/oracle_speaker_ablation.py \
      --source "/path/to/Chapter_Book.txt" \
      --reference-csv "/path/to/book(5).csv" \
      --output-dir Working_files/character_identity_ablation \
      --character-identity-experiments \
      --narrator-name "Borlú"

Optional controls:

- `--narrator-name "Borlú"` is an optional explicit book-metadata hint. It links the COREF 0 narrator cluster only when exactly one detected name identity matches; it never reads the evaluation CSV and abstains on missing, ambiguous or contradictory evidence.
- `--character-local-radius 200` sets the Tier A locality radius in source tokens.
- `--reporting-verbs say,ask,reply,answer,tell` supplies an alternative reporting-predicate lemma inventory. By default the package's current inventory is used.
- `--speaker-ranking-mode dialogue_context` can be combined with the variants, but then all four variants use those adjusted ModernBERT logits. Keep `model` as the default for a clean comparison against the original scorer.

The identity experiment captures all ModernBERT mention logits and span embeddings once, then performs a separate **speaker-neutral coreference bootstrap** with every quote speaker pointer set to `None` and `pronominalCorefOnly=False`. It also disables LitBankCoref's final `NameCoref.cluster_noms()` pass for this bootstrap and the four variants. That pass merges identical nominal strings across the entire book (for example, every mention of “the boss”) without establishing that they refer to the same person. The identity experiment instead requires the neural coreference assignment to support those links; repeated generic descriptions remain separate/anonymous where the model does not link them. The ordinary baseline and oracle pass retain the existing nominal-merge behaviour. This prevents a repeated surface phrase from silently becoming a character identity in the experiment.

The four variants are:

| Variant dimension | Setting 1 | Setting 2 |
|---|---|---|
| Mention policy | `strict_exclusion`: exclude pronominal and quoted mentions (including mentions within the target quote) from ordinary speaker candidacy | `downweighted`: retain them with explicit logit penalties (pronouns −3, quoted mentions −4; both penalties apply when both conditions hold, including pronouns inside the target quote) |
| Candidate tier | `A`: local candidates within the configured radius | `A+B`: Tier A plus one global canonical anchor for every established character identity |

Tier A candidates are unquoted, non-pronominal PERSON mentions. A nominal description is eligible only when its identity is already supported by the neutral coreference bootstrap or it has a direct local reporting-subject relation to the quote. Tier A groups eligible mention scores by character identity and returns one canonical mention for that identity.

Tier A+B adds one candidate per established character identity, using its canonical anchor wherever that mention occurs in the book. The experiment captures quote and mention span representations from the existing ModernBERT context windows, then feeds the quote representation and each global canonical-anchor representation through the same trained ModernQA scoring head. Thus a character whose canonical mention is far from the quote can still be scored. If an identity has no valid canonical anchor or no captured anchor representation, it is recorded as unavailable; no score is fabricated. The audit identifies the context used to encode the winning anchor representation. This cross-context pairing is itself experimental: the scorer was originally trained on quote/mention pairs from the same context window, so its calibration under cross-context pairing must be judged from the comparison results rather than assumed.

A unique syntactic reporting-subject relation is a direct override in both tiers. It uses the configurable predicate inventory plus a dependency subject relation and quote association; it is not a book-specific name/phrase rule. All matched verb/dependency evidence is logged.

The optional turn-state fallback is deliberately narrower: it fills only an unresolved quote immediately following an attributed question that contains exactly one PERSON vocative linked to a different established identity, with a clean canonical anchor. It never overrides a model-selected speaker. The vocative is treated as an addressee, not as the speaker of the same quote.

### Identity experiment outputs

- `character_identity_registry.json`: speaker-neutral identity clusters, member mentions, names/descriptive labels, and canonical anchors.
- `character_identity_decisions.csv`: one final selected identity and speaker pointer per quote and variant.
- `character_identity_candidate_recall.json`: compact quote-level, overall and per-chapter candidate recall **and selected-identity top-1 accuracy** for each variant. Reference labels are used only for evaluation and never for candidate construction.
- `character_identity_turn_state_audit.jsonl`: every unresolved quote evaluated by the conservative turn-state fallback, with either the applied inference evidence or the reason it abstained.
- `character_identity_variant_summary.csv`, `character_identity_variant_report.md` and `character_identity_per_chapter.csv`: coverage, mean/median/95th-percentile identity-candidate counts, quote-speaker and first-person B-cubed metrics, reference identity detection coverage, conditional and end-to-end candidate recall, named/anonymous identity counts, embedding statistics, reporting overrides, applied turn-state inference counts and chapter-level results.
- `Book.identity_<variant>.entities`, `.quotes`, and `.book`: downstream output for each of the four variants.

The registry is seeded from the initial NameCoref assignments passed into the neutral coreference run, rather than treating each neural coreference cluster as an identity by itself. Unquoted PER proper-name mentions are normalized (case- and diacritic-insensitively); a single-token component is attached to a longer name only when that target is unique. Multi-token name variants (including suffix variants) are not merged merely because one is a subset of another. A NameCoref or neural-coreference cluster containing incompatible named people is split instead of merging those people, and unanchored pronouns/descriptions in such a cluster remain in a separate conflicted identity. Those conflicted leftovers are excluded from both local and global speaker candidate pools. PER and non-PER mentions are never put in the same character identity.

Pronouns and nominal descriptions attach to a named identity only when their neural coreference cluster contains exactly one reconciled named identity. Generic role-only labels such as “sir”, “the boss”, and “Inspector” do not independently establish a character identity. A repeated distinctive nominal description or a proper-noun nominal such as “The Beast” may still form a descriptive identity. Tier B requires a clean, unquoted, non-pronominal canonical named anchor; quoted mentions, pronouns, and generic role mentions cannot become global anchors.

COREF 0 is marked as the narrator, but is no longer categorically excluded from speaker candidacy. When its coreference cluster resolves unambiguously to a named identity with a clean anchor, that same identity can be used for narrator and dialogue references. When the narrator cluster has no named mention, the optional `--narrator-name` hint can link it to one uniquely detected named identity. The hint is explicit book metadata and is never read from the evaluation reference CSV. Missing, ambiguous or contradictory matches are audited and do not force a link.

### Candidate-recall interpretation

For aligned quotes with a named/identifiable reference speaker, the report separates:

- **Identity detection coverage:** the proportion for which the neutral identity registry contains an unambiguous identity match based on a unique reference alias found among detected PER PROP/NOM mentions.
- **Candidate recall (conditional):** among those detected targets, the proportion whose identity appears in the candidate pool of the context actually selected for that quote.
- **End-to-end candidate recall:** candidate hits divided by all aligned named/identifiable reference quotes; this also counts failures to detect or link the character.
- **Selected-identity top-1 accuracy:** whether the identity actually selected by the variant maps uniquely to the reference speaker. This is reported over all named/identifiable aligned quotes, conditionally on identity detection, and conditionally on the target being present in the candidate pool.

A reference alias that maps to multiple speakers, or a neutral coreference cluster that contains aliases for multiple reference identities, is not credited as a match. Anonymous/unknown reference speakers are reported separately and excluded from the named-speaker denominator. Candidate recall and selected top-1 accuracy are distinct: a character can be present in a large candidate pool while the scorer still selects the wrong one. **Identity detection coverage is an alias-backed registry-presence measure, not proof that a clean speaker anchor was detected:** an alias may occur in any PER PROP/NOM member mention, including a quoted or non-canonical mention. The mapping is cluster-level; it does not independently certify that a cluster's canonical anchor mention is a correct surface-form alias.

The run deliberately does **not** write a per-candidate JSONL dump. The previous file expanded every candidate for every quote/context window and variant into an impractically large output. Use the compact quote-level decision CSV and candidate-recall JSON instead.

### Local tests

Run all model-independent tests from the repository root (the oracle suite includes the candidate-recall tests):

    PYTHONPATH=ModernBookNLP:experiments/oracle_speaker_ablation \
      python -m unittest discover -s experiments/oracle_speaker_ablation -p 'test_*.py' -v

    PYTHONPATH=ModernBookNLP \
      python -m unittest discover -s tests -p 'test_character_identity*.py' -v

    PYTHONPATH=ModernBookNLP \
      python -m unittest discover -s tests -p 'test_dialogue_context_ranking.py' -v

    python -m py_compile \
      ModernBookNLP/booknlp/english/character_identity.py \
      experiments/oracle_speaker_ablation/oracle_speaker_ablation.py \
      tests/test_character_identity.py \
      tests/test_character_identity_registry_reconciliation.py

    PYTHONPATH=ModernBookNLP \
      python -m unittest discover -s tests -p 'test_speaker_pointer_confidence.py' -v

To run the four-way experiment after the helper tests pass:

    python experiments/oracle_speaker_ablation/oracle_speaker_ablation.py \
      --source "/path/to/Chapter_Book.txt" \
      --reference-csv "/path/to/book(5).csv" \
      --output-dir "Working_files/character_identity_ablation" \
      --character-identity-experiments \
      --narrator-name "Borlú"

The end-to-end run requires the normal local BookNLP dependencies, spaCy model, and local BookNLP/ModernBERT checkpoints. These experiments remain opt-in and do not alter default attribution.

## Selective oracle, orphan identities, and case replay

The original full-oracle pass remains available. The same runner now also writes
a conservative selective-oracle pass and a separate orphan-reconciliation
variant (`Book.reconciled_orphan.*`) and a combined selective-pointer/
reconciled-identity quote file (`Book.selective_reconciled_orphan.quotes`). It
tries to merge every PERSON cluster without a `PROP_PER` anchor into an
existing named cluster first; every unresolved orphan gets its own
`UNKNOWN_1`, `UNKNOWN_2`, … identity and fresh COREF ID. It also captures
complete per-case ModernQA candidate/embedding diagnostics for selected quote
indices.

See [CASE_REPLAY.md](CASE_REPLAY.md) for the methodology, output files,
commands and limitations. The reviewed case-adjudication fixture is
[case_manual_adjudications.example.json](case_manual_adjudications.example.json).

For the exact baseline archive used in the recent inquiry, run:

```bash
python experiments/oracle_speaker_ablation/oracle_speaker_ablation.py \
  --source "/path/to/Chapter_Book.txt" \
  --reference-csv "/path/to/book.csv" \
  --output-dir Working_files/selective_oracle_case_audit \
  --manual-orphan-cluster-links "0:228,574:229" \
  --manual-case-adjudications experiments/oracle_speaker_ablation/case_manual_adjudications.example.json
```

Then replay future-candidate horizons from the saved case bundle:

```bash
PYTHONPATH=ModernBookNLP python experiments/oracle_speaker_ablation/replay_case_speakers.py \
  --bundle Working_files/selective_oracle_case_audit/Book.case_replay.pt \
  --output Working_files/selective_oracle_case_audit/case_future_window_replay.json \
  --future-windows "0,1,2,5,10,20,50,100,200,500,unbounded" \
  --critical-breakpoints
```

The replay re-scores saved ModernBERT quote/mention representations with the
trained ModernQA projection head and reports the reconstruction error against
the original candidate logits. `--critical-breakpoints` additionally tests
every exact future-mention entry distance to find the smallest horizon that
makes the correct speaker top-1. It varies candidate eligibility, not the
actual `N=2000`, `S=512` encoder windows. It does not require another transformer
inference run when only the candidate horizon or saved ranking bias is changed.

The manual mention and coreference indices in the example are specific to the
uploaded run archive; re-check them if entity extraction, preprocessing, or
the model changes. These are reference-informed diagnostics, not production
changes. Run the model-independent tests locally before interpreting results.