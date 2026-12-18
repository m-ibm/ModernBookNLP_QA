# Active dialogue attribution experiments (A/B/C)

This is a standalone, offline experiment for ModernBookNLP_QA issue #22. It does not change production defaults.

## What it tests

- **A — Candidate retrieval:** create a conservative, provenance-carrying candidate set from name-seeded identities, local reporting subjects, local narrative mentions, interaction evidence, prediction-derived dialogue state, and (as a separate fallback source) saved ModernQA candidates. Report speaker-in-pool recall and evidence-ranked recall@K.
- **B — Active participants:** distinguish current speakers, current addressees, prior speakers, prior addressees, and narrative interaction participants. Compare text-derived state with prediction-seeded state. A reference-derived participant set is reported only as an oracle ceiling.
- **C — Speaker selection:** compare saved ModernBERT top-1, ModernBERT restricted to text-retrieved identities, ModernBERT restricted to inferred active participants, prediction-seeded alternation, oracle-first alternation, oracle-participants-and-first alternation, and a transition-aware Viterbi ranker tuned leave-one-chapter-out.

A vocative or recipient of the current quote is an **addressee**, not the speaker of that same quote. It becomes available as a prior addressee for the next turn.

## Inputs

Use the exact baseline output directory from one ModernBookNLP run. Required files:

- \`Book.tokens\`
- \`Book.entities\`
- \`Book.quotes\`

Also provide:

- The maintained \`book.csv\` used for evaluation only.
- Optionally, the ModernQA \`qa_audit.jsonl\` produced with \`MODERNBOOKNLP_QA_AUDIT\`. This is required for meaningful C model-score comparisons. The runner consumes only the top-k candidates stored in that audit. It does not rerun ModernBERT.

The runner reads BookNLP TSV files with CSV quote interpretation disabled, because literal ASCII quote-mark tokens are valid field values and must not cause rows to be merged. It requires \`Book.tokens\` IDs to be unique and contiguous. A contiguous range with a nonzero starting ID is normalized to zero-based coordinates, applying the same offset to dependency heads, entity spans, quote spans, and quote speaker-mention spans. Duplicate or sparse IDs fail with a diagnostic rather than silently misaligning evidence. It supports the current TSV headers emitted by BookNLP and the oracle-speaker experiment.

## Run

From the repository root:

\`\`\`bash
PYTHONPATH="experiments/active_dialogue_attribution:experiments/oracle_speaker_ablation" \\
python experiments/active_dialogue_attribution/run_experiment.py \\
  --book-dir "Working_files/Book" \\
  --reference-csv "Working_files/Book/book.csv" \\
  --qa-audit "experiments/threshold_grid_model/qa_audit.jsonl" \\
  --output-dir "Working_files/active_dialogue_attribution" \\
  --top-k 10
\`\`\`

The QA audit can contain repeated quote rows from overlapping contexts. The runner selects the context with the highest saved \`top1_probability\`, matching the winner rule used by \`GraphQuotationAttribution.tag()\`, and then uses only the candidates from that winning context.

To increase the available ranking pool, set \`MODERNBOOKNLP_QA_AUDIT_TOP_K\` to a larger value (e.g. 25) before creating a fresh audit. This requires another attribution pass, but not a new training run. A candidate outside the saved top-k can be retrieved and counted by A, but cannot be scored by the saved ModernBERT logits in C; no missing score is fabricated.

## Outputs

- \`active_dialogue_quote_audit.jsonl\`: compact per-quote candidates, provenance, participant roles/state, model rank/score and predictions. At most 20 evidence-ranked candidates are included per quote.
- \`active_dialogue_summary.json\`: machine-readable A/B/C results and limitations.
- \`active_dialogue_report.md\`: human-readable summary.
- \`active_dialogue_metrics_by_chapter.csv\`: per-method chapter metrics.
- \`active_dialogue_method_errors.csv\`: up to 500 quote-level errors for inspection.

## Methodology and safeguards

### Identity construction

Only an unquoted \`PROP_PER\` anchor can seed a book-level coreference identity, and all such name anchors in that COREF cluster must agree on one role-stripped name. A conflicted COREF cluster is split to mention-local identities. Unanchored nominal mentions and generic labels such as "sir" or "the boss" do not become global characters on their own. This is intentionally conservative after the failed broad registry experiment.

### Candidate retrieval

Candidate sources remain independently recorded: reporting subject, local narrative PER, narrative interaction, text-derived participant state, prediction-only state, and ModernBERT top-k. The QA audit is retained as a separately identifiable fallback. Candidate counts and recall are reported separately; recall@K uses a transparent evidence-source ranking, not a claim about a learned ranking model.

### Active participants

Speaker subjects (including pronouns only when their COREF ID resolves to a safe name-seeded identity) of linked speech-reporting verbs, vocative addressees, communication recipients and narrative interaction participants are represented separately. Prepositional arguments such as "looked at him" are linked through the preposition to the governing predicate. Participant state is reset at structure-only run boundaries (chapter change, large token gap or large paragraph gap). The run segmentation does not consult reference labels.

The reference-derived "oracle run participant set" is an upper bound: it is the set of named reference speakers appearing anywhere in the structure-only run. It cannot certify actual addressees because \`book.csv\` contains no independent addressee labels.

### Speaker selection

All score-based C variants use the same saved winning-context ModernBERT candidate scores. The restricted ranker can score only candidates which both appear in its retrieval set and have a saved ModernBERT score. The transition-aware Viterbi ranker uses current quote emissions and prior quote addressee evidence; its transition weights are chosen leave-one-chapter-out using other chapters only.

Alternation is a baseline, not a rule. Prediction-seeded alternation starts with ModernBERT's top-1 prediction for the first quote in a structure-only run. Oracle-first alternation uses the reference label for the first quote only. Oracle-participants-and-first uses reference-derived participants and first speaker and is clearly marked as an upper bound.

## Limitations

- The maintained \`book.csv\` is a project-maintained reference, not independently adjudicated gold. All metrics are within-book diagnostics, not cross-book accuracy claims.
- Candidate and participant features are constructed before the reference CSV is loaded. Reference labels enter only quote alignment/evaluation and chapter-held-out transition-weight selection; the held-out chapter labels do not enter its predictions.
- The current QA audit stores top-k candidates, not the full ModernBERT candidate matrix. A can retrieve beyond that matrix, but C cannot score those candidates without a new audit with a larger top-k.
- Structural quote runs are approximations, not manually annotated scenes. The oracle run-participant set can overinclude characters in a broad run.
- Addressee extraction has no independent gold labels in this reference, so its quality is assessed through provenance and role separation, not standalone addressee accuracy.

## Tests

Run the pure helper tests without initializing ModernBERT:

\`\`\`bash
PYTHONPATH="experiments/active_dialogue_attribution:experiments/oracle_speaker_ablation" \\
python -m unittest discover \\
  -s experiments/active_dialogue_attribution -p 'test_*.py' -v
\`\`\`

No GitHub Actions are required. The full-book run should use the local model outputs and reference on the owner's machine.
