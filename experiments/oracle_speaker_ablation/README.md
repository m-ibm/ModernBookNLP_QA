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

COREF 0 is treated as a valid narrator identity, never as UNKNOWN.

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
