# ModernBookNLP reranker evaluation

## Evaluation scope

- Predicted quotes: 3,196
- Quote strings located in prepared source: 2,979
- Unique-position anchors: 2,340
- Quotes aligned to one reference speaker over at least 80% of the predicted span: 2,635
- Ambiguous / below-threshold: 10; no dialogue overlap: 334; not found in source: 217
- Chapters represented: 29

Source matching is approximate, using normalized text and token-position interpolation for repeated strings. The reference book.csv is a project-maintained annotation set, not independently audited gold truth.

## Results

| Method | B-cubed precision | Recall | F1 |
|---|---:|---:|---:|
| Existing attribution | 56.74% | 36.10% | 44.13% |
| Identity-level sum | 56.76% | 36.92% | 44.74% |
| Dialogue-neighbour (leave-one-chapter-out) | 56.11% | 37.57% | 45.00% |
| Abstention (assigned quotes only; coverage 60.42%) | 63.22% | 50.17% | 55.95% |
| Abstention (all quotes; abstentions as singleton) | 77.78% | 25.06% | 37.91% |

Chapter-macro F1: existing 56.47%; identity sum 57.17%; dialogue OOF 56.84%.

Paired chapter-bootstrap 95% intervals for macro chapter F1 difference (percentage points): identity sum minus baseline [+0.17, +1.30]; dialogue OOF minus baseline [-0.49, +1.22].

## Interpretation

Identity-level sum changed 144 of 2,635 predictions. It improved chapter F1 in 17 chapters, declined in 8, and tied in 4. Its within-book bootstrap interval is positive, but this is not evidence of cross-book generalization.

Dialogue-neighbour reranking changed 173 predictions. Its bootstrap interval includes zero, so it remains exploratory and should be disabled by default.

Abstention retained 1,592 of 2,635 aligned quotes (60.42%). Every retained assignment is identical to baseline; the higher assigned-only F1 comes from declining to label uncertain quotes, not correcting attributions. Treat it as selective review, not an all-quote accuracy improvement.

## Limitations

- Evaluation is restricted to automatically source-aligned quote spans with a dominant reference identity covering at least 80% of the located span; it does not score every predicted quote.
- Repeated quote strings are disambiguated by interpolation between unique-position anchors. Alignment is approximate, not a direct token-offset join.
- The book.csv reference is project-maintained and not independently audited.
- Candidate probabilities are available only for the top 10 mentions, not the complete candidate graph.
- Candidate scores are aggregated using first-pass COREF IDs. The second LitBankCoref pass after reranking has not been run end-to-end against this novel.
- ModernBookNLP COREF 0 is the narrator identity, not an unknown marker. Only None represents abstention.
- Chapter bootstrap is a within-book stability check. A second annotated book is required before considering any default change.
