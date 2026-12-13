# Task 1 — BookNLP audit: entity/coreference and quote boundaries

**Scope:** The City & The City, 29 chapters.  
**Purpose:** Record the evidence-led audit of the supplied ModernBookNLP outputs.  
**Caution:** The maintained project annotation CSV is a useful comparison reference, not an independently adjudicated gold standard. These results should not be presented as unbiased benchmark accuracy.

## Executive conclusion

The entity/coreference output is **not close to near-perfect**. High-confidence false merges, false splits and entity-type errors recur across all 29 chapters. The most consequential pattern is first-person dialogue pronouns from different speakers being placed into one character cluster, frequently contaminating Borlú's narrator identity or the named character being addressed. Characters are also split despite explicit name/alias continuity. Places, languages, organisations and ordinary words are sometimes assigned PERSON labels or merged with people.

The newly supplied `Book.quotes` and `Book.tokens` outputs also reveal a separate quote-boundary problem. The quote parser is almost perfect in several chapters but fails badly in a smaller set of chapters, usually by spanning the narration between consecutive utterances.

## 1. Entity and coreference audit

### Integrity and scope

- 29 chapters reviewed.
- `Book.entities`: 21,321 rows; one row has an empty/null text field.
- 21,320 non-empty entity mentions match their token spans in `Chapter_Book.txt`.
- Project reference annotation: 5,561 rows, of which 3,151 are marked as dialogue/quote.
- Five entity rows fall outside the 29 chapter slices (front matter / chapter-heading boundaries).

The span check confirms that the model output is anchored to the expected text in the processed source. It does **not** establish that the detected entity type or coreference identity is correct.

### Recurring high-confidence failure categories

1. **Cross-speaker pronoun merges:** Borlú, Dhatt, Corwi, Ashil, Bowden, callers, guards and interviewees have first-person pronouns incorrectly grouped in other characters' clusters. The failures are visible in ordinary conversations, telephone calls and interrogations.
2. **Narrator contamination:** Borlú's first-person narrator references are frequently assigned to another speaker's cluster. COREF 0 is the narrator identity (Inspector Tyador Borlú), not UNKNOWN.
3. **False splits:** Mahalia, Corwi, Bowden, Dhatt, Khurusch and other characters appear in several IDs despite explicit names, aliases, titles or continuous coreferential descriptions.
4. **Person/place/organisation confusion:** Besźel, Ul Qoma, Orciny, Breach and language names are repeatedly mislabelled as PERSON or mixed into person clusters.
5. **Granularity errors:** Breach is used for an authority/organisation, the interstitial space, and people serving as Breach avatars. Those meanings should not share one person identity.
6. **Group/individual confusion:** some clusters combine one character with plural groups, institutions or collectives.

### Chapter-by-chapter summary

| Chapter | High-confidence findings |
|---:|---|
| 1 | Borlú is merged with Chief Inspector Marcoberg; Corwi is mixed with the victim and Borlú; the victim and Corwi are also split across IDs; Shushkil is contaminated by plural references and the press; false PERSONs include Wolves, an exclamation, and a place-name fragment. |
| 2 | The victim cluster contains references to other women and Corwi; Borlú/Corwi and Hamzinic/Shukman are merged; Avid Avid/Sergev are merged; Besźel is PERSON. |
| 3 | Borlú's first-person narration contaminates several other characters' clusters; Khurusch is split; Fulana/the victim is split. |
| 4 | A telephone caller's first-person references are mixed with Borlú's; the caller is fragmented; a Sariska cluster contains Borlú's “me”; Marya/Fulana pronouns are fragmented. |
| 5 | Drodin's speech is mixed with Borlú; the “Boss” cluster absorbs Drodin and Corwi; the victim and Corwi are mixed; Drodin is split; languages and Breach are misclassified. |
| 6 | Mahalia is split; Corwi/Borlú and Yavid Nyisemu/Borlú are merged; Syedr/Buric pronouns are confused; Borlú is split; Breach is PERSON. |
| 7 | Mahalia is split into at least three IDs; Corwi/Borlú and Syedr/Borlú pronouns are mixed; Breach is PERSON. |
| 8 | Borlú and Professor Nancy's first-person references are mixed in a telephone conversation; Nancy, Mrs Geary and Mr Geary are split; Borlú/Besźel is merged. |
| 9 | Gosz is merged with Borlú and split; multiple distinct men are merged; Haircut/Muscles are confused; Besźel/Borlú is merged. |
| 10 | Gadlem/Borlú and Borlú/Besźel/Ul Qoma are merged; “El jefe”/Corwi are merged; “What’s bullshit” and exclamations are PERSON. |
| 11 | Khurusch is split between explicit name forms; some pronoun assignments remain ambiguous without quote-level review; Breach is PERSON. |
| 12 | Dhatt/Borlú is merged and Dhatt is split; Yolanda Rodriguez is split between name and description/pronoun chain; Borlú/Besźel is merged. |
| 13 | Dhatt/Borlú and Professor Rochambeaux/Borlú are merged; David Bowden is split; Ilitan is PERSON. |
| 14 | Dhatt/Borlú is merged; language references are PERSON; a Mahalia mention is typed GPE; Breach is PERSON. |
| 15 | Dhatt, David Bowden and Borlú are all merged in one cluster; Bowden is split across three IDs; Mahalia/Yolanda and an unnamed guard/Borlú are mixed; non-person concepts are PERSON. |
| 16 | COREF 0 absorbs Jaris's first-person telephone speech; Mrs Geary/Borlú is merged; Mahalia is split across name/alias/pronoun IDs; Mr Geary is mixed with another man; Breach/Orciny/Ul Qoma types are wrong. |
| 17 | Dhatt's cluster contains Borlú and Bowden references; Buidze is mixed with Dhatt and split; Tairo/Borlú is merged; Professor Isabele Nancy and Dhatt are split; places/languages are PERSON. |
| 18 | Dhatt/Borlú first-person references are cross-assigned; Mahalia/Yalya are merged; Jaris and Yalya are split; an old woman and her references are split; a narrator first-person cluster is fragmented and contaminated by a clerk. |
| 19 | Yolanda and Aikam clusters each absorb Borlú's first-person references; Aikam is split across three IDs; Mahalia/Yolanda are merged; Orciny/Ul Qoma/Breach types are wrong. |
| 20 | Phone calls merge Dhatt/Borlú and Corwi/Borlú; Yolanda's first-person references are assigned to narrator COREF 0. |
| 21 | Dhatt's cluster contains Borlú's “I”; Bowden/Borlú and taxi-driver/Borlú are merged; Bowden is split across three IDs; Mai/Corwi are merged. |
| 22 | One attacker/shooter is split across at least five IDs; the shooter is merged with Dhatt; false PERSON detections include ordinary words and police forces. |
| 23 | Interrogators' clusters absorb Borlú's first-person references; Yorjavic is split from the shooter; ordinary words are PERSON. |
| 24 | Ashil/Borlú and Ashil/library-guard are merged; an interviewee and Yorjavic pronouns are confused; Breach is PERSON. |
| 25 | Ashil/Borlú and Ashil/Buidze are merged; Buidze is split; a woman is split and a cluster contains Borlú's “me”; Breach and language names are PERSON. |
| 26 | Ashil/Borlú are merged; another cluster combines addressee references to Ashil, “he” for Syedr and “I” for Borlú; Breach is PERSON. |
| 27 | Besźel/Borlú is merged; a woman cluster absorbs pronouns for Borlú and Ashil; Breach is PERSON. |
| 28 | Bowden/Borlú, Borlú/Dhatt and Corwi/Borlú are merged; a woman cluster also absorbs Borlú and Dhatt references; Besźel/Borlú and Orciny/Breach typing errors recur. |
| 29 | Ashil's cluster contains Borlú's first-person speech/narration and Bowden's pronouns; Breach conflates authority, space and avatar senses; Orciny is inconsistently typed. |

These are concrete passage-level counterexamples, not a statistically representative error-rate estimate across every mention or cluster.

## 2. Quote-boundary audit (newly supplied output bundle)

### Method

- Resolved all `Book.quotes.quote_start` / `quote_end` token IDs through `Book.tokens` to source offsets in `Chapter_Book.txt`.
- Compared each prediction with the 3,151 maintained `Is Quote=True` intervals from `book(5).csv`.
- The reference text sometimes contains editorial/transcription corrections compared with the source (for example correcting a source typo); therefore the stored reference start/end offsets were used for interval comparison.
- These are reference-assisted metrics, not independent gold. Individual reference rows may need adjudication.

### Book-level result

| Measure | Result |
|---|---:|
| Predicted quote spans | 3,196 |
| Reference dialogue spans | 3,151 |
| Exact start/end matches | 2,584 |
| Exact-boundary recall | 82.0% |
| Exact-boundary precision | 80.9% |
| Character-level precision | 75.7% |
| Character-level recall | 82.0% |
| Character-level F1 | 78.7% |
| Malformed reverse spans (`” … “`) | 524 (16.4% of predictions) |
| Predicted quote text equals its token sequence | 3,196 / 3,196 |

The 524 reverse spans start with a closing curly quote and end with an opening curly quote. They enclose the text *between* two quoted utterances—often narration—instead of the speech. This is a deterministic boundary extraction defect, not a ModernBERT scoring error.

### Chapter-level variation

The chapter-level character F1 scores are in the companion CSV. The main pattern is strongly bimodal:
- Near-perfect chapters include 1, 2, 7, 9–15, 19–22, 24 and 27.
- Severe boundary collapses occur in Chapters 3, 4, 5, 6, 16 and 18.
- Chapters 23, 25, 26, 28 and 29 also need focused review.

Chapter 3 has only 14 exact boundary matches out of 72 reference spans and 59 reverse spans. Chapter 18 has 34 exact matches out of 155 reference spans and 121 reverse spans.

## 3. Code-level root cause: quote parser

The current `ModernBookNLP/booknlp/english/litbank_quote.py` uses a deterministic `QuoteTagger`; this is not ModernBERT. It:
- chooses one globally most-common delimiter family for the entire book;
- normalizes opening and closing curly double quotes into the same generic symbol, then toggles quote state without knowing whether a symbol opens or closes;
- resets quote state at every paragraph boundary and flushes the current span;
- does not show a final flush for an open quote at end of document.

This implementation is consistent with the observed `” … “` reverse spans and the severe chapter-specific failures. A repeated opening quote at the start of a new paragraph in a multi-paragraph utterance is particularly problematic when paragraph state is reset and delimiter direction is ignored.

There is also a direct downstream connection: `litbank_coref.py` marks entity mentions as inside a quote from the quote-span flags and assigns each in-quote mention a `quote_mention` speaker. `bert_coref_quote_pronouns.py` has an explicit rule that force-links first-person pronouns inside quotes (`I/me/my/myself`) to the quote speaker assignment. A bad quote boundary or a wrong quote-speaker decision can therefore directly create wrong coreference links.

Other coreference limitations visible in source:
- With `pronominalCorefOnly=True`, the learned coreference model skips non-pronominal mentions; many non-pronoun references are assigned singleton IDs and later name/identical-nominal heuristics attempt to reconcile them.
- The BERT coreference model searches a limited antecedent set (up to 20 preceding mentions, with a small forward allowance for in-quote mentions); it does not use an unrestricted global character memory.
- First-person-in-quote handling is explicit, but the implementation does not provide a comparable hard addressee constraint for second-person `you` mentions.
- Name/nominal clustering includes heuristic alias/recency and exact-nominal matching logic; this is vulnerable to ambiguous surnames, titles, group references and polysemous labels.

Source files:
- `litbank_quote.py`: https://github.com/m-ibm/ModernBookNLP_QA/blob/main/ModernBookNLP/booknlp/english/litbank_quote.py
- `litbank_coref.py`: https://github.com/m-ibm/ModernBookNLP_QA/blob/main/ModernBookNLP/booknlp/english/litbank_coref.py
- `bert_coref_quote_pronouns.py`: https://github.com/m-ibm/ModernBookNLP_QA/blob/main/ModernBookNLP/booknlp/english/bert_coref_quote_pronouns.py
- `name_coref.py`: https://github.com/m-ibm/ModernBookNLP_QA/blob/main/ModernBookNLP/booknlp/english/name_coref.py

## 4. Recommended remediation order

1. **Repair quote-boundary parsing first.** Replace the global-family toggle with a delimiter-aware state machine; distinguish opening/closing curly quotes, support nested single quotes and apostrophes, retain state across paragraph continuations, support mixed styles, recover unmatched delimiters, and flush at EOF. Add regression cases from Chapters 3, 4, 5, 6, 16 and 18. Re-run full-book boundary metrics before changing quote attribution.
2. **Re-run the existing pipeline after quote repair.** Because quote flags are consumed by coreference and first-person pronouns are explicitly linked to the attributed quote speaker, this one deterministic fix may remove a substantial part of the cross-speaker contamination. Measure the coreference delta separately from boundary gains.
3. **Add a book-level entity inventory and type constraints.** Create canonical character IDs, unambiguous full-name/alias/title variants, and a separate typed registry for places, organisations, languages, collectives and named concepts. Represent Breach authority, Breach space and individual avatars as distinct typed senses. Never allow a PER candidate to resolve to a GPE/ORG/non-person identity.
4. **Replace mention-local pronoun resolution with speaker-aware dialogue resolution.** Add explicit speaker and addressee variables for each quote; first person should refer to the speaker, second person to the addressee when supported, and narrator pronouns outside quotes to Borlú. Use turn order, reporting clauses and dialogue adjacency. Keep uncertain or anonymous references unresolved rather than forcing a character merge.
5. **Use character-level memory, not only the nearest 20 mentions.** Score candidate character identities built from all reliable mentions, names, aliases, role descriptions and prior dialogue. Retain local mention-level evidence but aggregate at identity level. Add dialogue-state features/sequence decoding for turn-taking; preserve book-level narrative context.
6. **Jointly/iteratively train coreference and quote attribution with safeguards.** A practical first step is a two-pass experiment: reliable entity/alias anchors → quote attribution → speaker-conditioned coreference update → re-score quotes. Track confidence and do not let low-confidence predictions reinforce each other. A later multi-task model can share quote/character representations.
7. **Add a trained null/UNKNOWN speaker candidate.** Keep UNKNOWN separate from COREF 0 (narrator), anonymous-but-identifiable people, and low-confidence abstention. Train on genuine no-candidate/absent-speaker cases and hard negatives; do not rely only on a post-hoc threshold.
8. **Retrain/evaluate on book-held-out data.** Curate corrections from this book but do not train and evaluate on the same chapters. Combine literary corpora (including PDNC where licensing/data permits), character identity labels and explicitly absent-speaker examples. Split by whole novel, calibrate probabilities and report coverage, candidate recall, per-chapter metrics and error types.
9. **Only then test new encoders, CEQA or larger windows.** The current boundary and identity inputs are noisy. ModernBERT context-size experiments performed before fixing them would conflate input quality with model capacity. Llama 3 8B was already tested locally without improvement; do not repeat the same prompting experiment. Consider LLMs as annotation/adjudication helpers or teachers, not as the first fix to deterministic spans and identity links.

### What can be fixed deterministically vs. what needs learning

- **Deterministic/high-confidence fixes:** quote delimiter handling, apostrophe handling, paragraph continuation, EOF closure, type constraints for known entities, validated alias lists, exact same-name nominal linking, and preserving group vs. individual types.
- **Learned/uncertainty-aware fixes:** ambiguous pronouns, second-person addressees, indirect speakers, unnamed speakers, role changes, and cases where the speaker is never explicitly mentioned.
- **Not realistically eliminable by one pass:** every literary coreference ambiguity. A high-precision system should retain UNKNOWN/abstain when the text does not support a safe identity decision.

## 5. Companion artifacts

The full chapter packages contain chapter entity rows, cluster summaries, source-context excerpts, reference rows and structured manual findings. The quote-boundary bundle contains per-reference overlap matches and all predicted quote spans/offsets.

The Task 1 package is provided with the conversation as `task1_book_level_audit_v2.zip`; the quote-only package is `quote_boundary_audit.zip`. The chapter-level quote metrics are in `quote_boundary_chapter_metrics.csv`.
