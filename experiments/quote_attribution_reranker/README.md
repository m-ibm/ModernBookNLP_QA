# Joint quotation attribution reranker experiment

This experiment adds an opt-in, dependency-free postprocessor for ModernBookNLP's joint quotation attribution. The existing model and output remain unchanged unless the new setting is explicitly enabled.

## Findings on the annotated VoxNovel book

The run used the exported top-10 candidate audit, the matching Book.entities file, prepared Chapter_Book.txt, and the project-maintained book(5).csv reference.

- 3,196 predicted quotes; 2,979 located in the prepared source; 2,635 aligned to one reference identity covering at least 80% of the located predicted span, across 29 chapters.
- Baseline B-cubed F1: 44.13%.
- Sum mention probabilities by first-pass COREF identity: 44.74% (+0.61 percentage points). It changed 144/2,635 assignments; chapter F1 improved in 17 chapters, declined in 8, tied in 4. The chapter-bootstrap 95% interval for macro chapter-F1 gain was +0.17 to +1.30 points.
- Dialogue-neighbour reranking, with weight selected leave-one-chapter-out: 45.00% (+0.88 points). The chapter-bootstrap interval for macro chapter-F1 gain was -0.49 to +1.22 points, which includes zero. This remains exploratory.
- Abstention at a book-specific threshold retained 60.42% of aligned quotes and achieved 55.95% B-cubed F1 on that subset. Every retained attribution was identical to baseline. This is selective review, not a correction method. Counting abstentions as quote-specific singleton clusters over all aligned quotes gives 37.91% F1.

Identity sum is the only tested variant with a positive within-book chapter-bootstrap interval. That is sufficient to justify an opt-in experiment on this book, not a default change or cross-book accuracy claim.

## COREF semantics

ModernBookNLP reserves COREF 0 for the first-person narrator. In this book the narrator is Inspector Borlú. The reranker aggregates COREF 0 like every other stable character ID. Only a returned None means abstention.

## Integration

The implementation changes three source files:

- ModernBookNLP/booknlp/english/modern_qa.py retains the top-K candidate probabilities from the exact context window selected by the original highest-top-1 rule. Candidate capture is enabled only when reranking is enabled.
- ModernBookNLP/booknlp/english/modernbooknlp_candidate_reranker.py aggregates mention probabilities by first-pass COREF ID, optionally applies a local dialogue-neighbour bonus, and optionally abstains on a small identity-score margin.
- ModernBookNLP/booknlp/english/english_booknlp.py invokes the helper after the first LitBankCoref pass. If assignments change, it runs LitBankCoref a second time so the final .entities, .quotes and .book are generated from the new quotation assignments. Gender evidence is refreshed after that second pass.

The setting is off by default. The original code path is used unchanged when modern_qa_reranker is absent or enabled is false. It is currently supported only with modern_qa=True and direct_qa=False.

## Enable identity aggregation in the existing Python environment

Keep the same Python environment and ModernBookNLP checkout that you already use. Keep your baseline pronominalCorefOnly setting unchanged when comparing outputs.

Add this key to your existing model_params:

~~~python
"modern_qa_reranker": {
    "enabled": True,
    "identity_aggregation": "sum",
    "candidate_top_k": 10,
    "dialogue_weight": 0.0,
    "dialogue_max_gap_tokens": 100,
    "abstain_margin": None,
}
~~~

The tested identity-sum configuration is the recommended first run. Write the result to a new output directory; do not overwrite the baseline outputs.

### Optional variants

Dialogue prior (exploratory, not statistically conclusive): set dialogue_weight to 0.5. The prior uses the original attribution of immediately adjacent quotes, is limited by dialogue_max_gap_tokens, and does not cross chapter groups identified by NEWCHAPTERABC.

Abstention (selective-review mode): set dialogue_weight to 0.0 and abstain_margin to 0.64. This threshold was selected on one novel and is not calibrated for other books. It leaves some quotes unattributed; it does not repair the assignments it retains.

## Tests

From the repository root, run:

~~~bash
python -m unittest discover -s tests -v
~~~

The nine dependency-free tests cover identity sum/max, narrator COREF 0, dialogue-neighbour scoring, chapter boundaries, abstention, missing candidate fallback, and chapter-marker parsing. They do not run ModernBERT or LitBankCoref.

## Reproduce the reference evaluation

The large candidate CSV, full source text and reference annotations are input data and are not committed. Place your local copies in accessible paths and run:

~~~bash
PYTHONPATH=ModernBookNLP/booknlp/english python experiments/quote_attribution_reranker/evaluate_modernbooknlp_reranker.py \
  --candidate-csv /path/to/candidate_rankings.csv \
  --entities /path/to/Book.entities \
  --source-text /path/to/Chapter_Book.txt \
  --reference-csv /path/to/book.csv \
  --output-dir /path/to/reranker_results
~~~

The evaluator uses only the Python standard library plus the dependency-free helper. It emits summary.json, chapter_metrics.csv, and report.md. It does not export the source quote text.

## Important evaluation limitations

- This is a project-maintained reference, not independently audited gold truth.
- Quote/source alignment uses normalized quote strings; repeated occurrences are disambiguated by interpolation over unique-position anchors. This is approximate, not a direct offset join.
- Scores cover only aligned quote spans with at least 80% overlap from one reference identity; 561 predictions are excluded from the 2,635-quote scoring subset.
- Candidate probabilities are available for the retained top 10 mentions, not the complete candidate graph. The inclusion list below top 10 has no associated probabilities in the audit.
- The offline metrics evaluate reranking decisions using first-pass COREF IDs. The integration does run a second LitBankCoref pass, but that full ModernBERT + second-pass inference has not yet been run against this book.
- Chapter bootstrap is a within-book stability check, not cross-book validation. A second annotated novel is required before proposing a default change.
- Identity aggregation inherits first-pass coreference errors. It cannot fix characters split across COREF IDs or different people merged into one ID. No automatic name-based identity merges are performed.
