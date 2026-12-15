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
- --direct-qa uses the separate direct-QA checkpoint as a separate ablation.
- --allow-non-pronominal-coref changes the coreference setting; do not use it
  when comparing against the default run.

## Outputs

- Book.entities, Book.quotes, Book.book: ordinary predicted-speaker baseline.
- Book.oracle.entities, Book.oracle.quotes, Book.oracle.book: oracle pass.
- oracle_speaker_alignment.csv: quote-level alignment, anchor and fallback.
- oracle_speaker_summary.json: machine-readable metrics and configuration.
- oracle_speaker_report.md: concise results.

COREF 0 is treated as a valid narrator identity, never as UNKNOWN.

## Validation and interpretation

Run helper tests without initializing neural models:

    PYTHONPATH=experiments/oracle_speaker_ablation \
      python -m unittest discover \
      -s experiments/oracle_speaker_ablation -p 'test_*.py' -v

The end-to-end run needs the regular ModernBookNLP dependencies, local
BookNLP checkpoints, and ModernBERT weights. The runner checks that
QuoteTagger.repair_text exists so it cannot silently run with the old parser.

The report gives coverage separately from accuracy. Reference spans are character offsets into the unmodified source. If PR #14 inserts any delimiter during quote repair, the runner stops rather than silently comparing offsets in different text versions. The supplied The City & The City rerun has an empty repair log. B-cubed scores are
calculated only on reference-aligned quote spans; first-person diagnostics
include I/me/my/mine/myself mentions inside those aligned quotes. Results from
one book are diagnostic and do not establish cross-book generalization.
