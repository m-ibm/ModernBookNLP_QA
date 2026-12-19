# Oracle speaker diagnostics and per-case replay

These experiments are implemented on `experiment/oracle-speaker-coref-ablation`.
They retain the original baseline and full-oracle outputs and add a third,
selective-oracle pass plus a case-level replay bundle.

## 1. Three speaker/coreference passes

The original outputs remain unchanged:

- `Book.*`: baseline ModernQA speaker pointers followed by ordinary LitBankCoref.
- `Book.oracle.*`: the original full oracle, which replaces every aligned quote
  pointer for which a safe reference anchor exists.

The new `Book.selective_oracle.*` pass starts from the baseline pointers. It
preserves a pointer when the selected mention itself has a manually adjudicated
identity matching the reference, or when its baseline COREF cluster maps
uniquely to that same identity through an unambiguous member name/role alias
or very high-purity reference-linked speaker history. It corrects a pointer
only when there is positive evidence that the selected mention/cluster maps
to a different identity, when the baseline abstained but a safe anchor exists,
or when a quote is explicitly marked for manual correction. Ambiguous or
unmapped baseline clusters are **preserved**, not automatically overwritten:
uncertainty alone does not prove a speaker assignment is wrong.

The default cluster-history purity threshold is deliberately conservative
(`0.95`, minimum two aligned observations). Mention-level adjudications are
available for cases where one surface form (such as `sir`) refers to different
addressees in different occurrences and a global coref ID is contaminated.
This is a reference-informed diagnostic, not an inference-time feature or an
autonomous model improvement.

Files:

- `Book.selective_oracle.entities`, `.quotes`, `.book`
- `selective_oracle_speaker_alignment.csv`
- `Book.reconciled_orphan.entities`, `.quotes`, `.book` (baseline pointers with repaired identities);
- `Book.selective_reconciled_orphan.quotes` (the same repaired identities with
  selective-oracle speaker pointers).
- `oracle_speaker_summary.json` and `oracle_speaker_report.md` contain the
  separate selective metrics, override counts and preservation counts.

The thresholds can be varied with
`--selective-oracle-min-cluster-purity` (default `0.95`) and
`--selective-oracle-min-cluster-observations` (default `2`).

## 2. Orphan cluster reconciliation and UNKNOWN identities

`orphan_cluster_reconciliation.json` audits every baseline PERSON coreference
cluster that contains no `PROP_PER` mention.

The resolution order is:

1. Honor an explicit, manually reviewed orphan-to-named-cluster link when
   supplied with `--manual-orphan-cluster-links`. For this baseline run the
   reviewed links are `0:228,574:229`: narrator pronouns to Borlú, and the
   `your`/boy chain to Vilyem.
2. Otherwise, link through a unique member-name or uniquely identifying
   professional-role alias to a cluster that contains a `PROP_PER` anchor.
3. If no unique alias exists, link through repeated, high-purity
   reference-linked speaker history (at least two observations and default
   purity `0.95`). This is oracle-only evidence.
4. Only when no named target can be identified, assign a distinct `UNKNOWN_n`
   label to that orphan cluster. `UNKNOWN_1`, `UNKNOWN_2`, etc. are individual
   identities, never one shared catch-all. Conflicted clusters are
   `AMBIGUOUS_n`; a weak reference-history hint remains a distinct
   `UNKNOWN_n` with its suggested reference identity retained in the audit;
   a name known from a nominal mention without a proper-name cluster is
   `named:<reference identity>`.

The report is also applied to a **separate** reconciled output variant:
`Book.reconciled_orphan.entities`, `.quotes`, and `.book`. A linked orphan
cluster receives its named target's numeric COREF ID; each non-linked orphan
receives its own fresh numeric COREF ID. The sidecar records the identity label
for every changed cluster, including separate `UNKNOWN_n` values. Original
baseline, full-oracle and selective-oracle outputs are left untouched. The
additional `Book.selective_reconciled_orphan.quotes` combines the repaired
identity assignments with selective-oracle quote pointers, while
`Book.reconciled_orphan.quotes` retains baseline pointers. This makes it
possible to compare speaker correction and character-cluster repair separately
and together.

A manual mapping is recorded with its source and target IDs so it is reviewable.
The `0:228,574:229` example is specific to the uploaded baseline run; check the
cluster IDs before reusing it after any model or preprocessing change.

## 3. Per-case forensic capture

By default, complete case evidence is captured for these zero-based quote
indices from the current inquiry:

`1,3,7,9,11,13,23,27,54,79,80,81,82,83,84,95,96,1000`

Change the list with `--case-quotes "7,23,27,83,95,96,1000"`, or disable it
with `--case-quotes ""`. Capture is restricted to those quote IDs unless
`--character-identity-experiments` is also enabled (that existing experiment
requires all candidate scores and embeddings).

For every selected quote and every context graph containing it, the run stores:

- all candidate entity indices, phrases, categories and token spans;
- the model logits and post-ranking logits for every candidate, plus candidate
  context features (position, distance, quoted/unquoted status, reporting
  relation and context bias);
- the complete context token sequence and its absolute token boundaries;
- quote and candidate mention contextual embeddings from ModernBERT;
- the trained ModernQA projection-head state;
- baseline and selective-oracle selections, COREF assignments, reference
  alignment and source tokens/entities;
- manually reviewed mention-level identity mappings and orphan-cluster links,
  so known fragmented or contaminated clusters can be evaluated using the
  adjudicated referent rather than their raw global COREF label.

Output files:

- `case_candidate_audit.jsonl`: human-readable, full candidate audit per
  quote/context, including all context tokens.
- `Book.case_replay.pt`: machine-readable replay bundle with tensors and model
  state.
- `case_replay_metadata.json`: capture counts and replay limitations.

The binary replay bundle contains PyTorch tensors and should be loaded only
from a trusted experiment run.

For manually reviewed cases in the current uploaded baseline run, the example
file `case_manual_adjudications.example.json` records:
- selected mention 727 (`sir`) refers to Inspector Borlú: preserve it for q95,
  but correct q96 because Corwi is speaking there;
- selected mention 725 (`sir`) refers to Commissar Gadlem: preserve q1000;
- q7 and q83 are the manually verified Borlú turn-taking errors; force their
  safe Borlú anchors;
- q23's selected description explicitly identifies a different boy, so force
  the quote's safe Vilyem anchor.

These are mention-specific/quote-specific adjudications, not a global
`sir`→character rule. Combine them with the reviewed orphan links
`0:228,574:229`: the first links the narrator's pronoun cluster to Borlú; the
second links the `your`/boy chain to Vilyem. The reconciliation splits the
reviewed `sir` occurrences (727 and 725) from their mixed global cluster and
attaches them to the respective named Prop clusters. Other `sir` occurrences
in that mixed cluster remain an explicit ambiguous identity. Entity and COREF
indices are specific to the exact baseline run. Re-check them after any
pipeline or preprocessing change.

## 4. Future-candidate window replay

Run the oracle experiment first. Then, from the repository root:

~~~bash
PYTHONPATH=ModernBookNLP python experiments/oracle_speaker_ablation/replay_case_speakers.py \
  --bundle "/path/to/output/Book.case_replay.pt" \
  --output "/path/to/output/case_future_window_replay.json" \
  --future-windows "0,1,2,5,10,20,50,100,200,500,unbounded" \
  --critical-breakpoints
~~~

For a focused set of cases, rerun the capture with e.g.
`--case-quotes "23,27,83,95,96,1000"`.

The horizon means *future candidate eligibility*: all mentions at or before
the quote end remain eligible; a future mention is eligible only when its
start is within the specified number of tokens after the quote end. `0`
therefore tests a prior-only candidate set. `unbounded` reconstructs the
original candidate eligibility for the captured context.

For every horizon the replay:

1. re-evaluates the trained ModernQA quote/mention projection head using the
   saved contextual embeddings;
2. masks candidates outside the future horizon;
3. recomputes the softmax independently in each context graph;
4. applies the original cross-context selection rule (the context with the
   highest top-1 probability wins);
5. reports whether the reference speaker was present in any candidate pool,
   its rank in the winning context, and whether it became top-1.

The replay isolates candidate future eligibility. It does **not** re-run the
ModernBERT encoder or change the underlying `N=2000`, `S=512` context windows.
Thus it cannot prove how the encoder would behave if the actual transformer
context boundaries changed. The optional `--critical-breakpoints` evaluates
every unique future-mention start distance in each selected quote's candidate
pools, in addition to the requested grid. Its compact
`critical_breakpoint_results` identify the exact smallest candidate horizon
at which the reference speaker becomes top-1. The output separately reports
whether the target candidate is present at each horizon, its rank in the
winning context, and the maximum absolute reconstruction error between
replayed and original ModernQA logits.

`--logit-bias-scale` varies stored dialogue-context bias when the original run
used `--speaker-ranking-mode dialogue_context`; it has no effect in ordinary
`model` mode.

## 5. Running the experiment

The main experiment's new arguments are:

- `--case-quotes`: zero-based quote IDs to audit and replay (default is the
  current inquiry's case list).
- `--selective-oracle-min-cluster-purity`: minimum reference-history purity.
- `--selective-oracle-min-cluster-observations`: minimum history count.
- `--manual-orphan-cluster-links`: optional manually reviewed
  `orphan_coref_id:named_coref_id` links.
- `--manual-case-adjudications`: optional JSON with
  `entity_identity_by_index` and `force_oracle_quote_indices`; see the
  checked-in example for q7, q23, q83, q95/q96 and q1000.
- `--critical-breakpoints` on the replay runner: evaluate every exact future
  candidate entry distance to find the minimum successful horizon.

For the reviewed baseline run, the selective case is:

~~~bash
python experiments/oracle_speaker_ablation/oracle_speaker_ablation.py \
  --source "/path/to/Chapter_Book.txt" \
  --reference-csv "/path/to/book.csv" \
  --output-dir Working_files/selective_oracle_case_audit \
  --manual-orphan-cluster-links "0:228,574:229" \
  --manual-case-adjudications experiments/oracle_speaker_ablation/case_manual_adjudications.example.json
~~~

Run the focused helper tests and syntax check locally:

~~~bash
python -m unittest discover -s experiments/oracle_speaker_ablation -p 'test_*.py' -v
python -m py_compile \
  ModernBookNLP/booknlp/english/modern_qa.py \
  ModernBookNLP/booknlp/english/inp_to_graph.py \
  ModernBookNLP/booknlp/english/english_booknlp.py \
  experiments/oracle_speaker_ablation/oracle_speaker_ablation.py \
  experiments/oracle_speaker_ablation/replay_case_speakers.py
~~~

The manual example should be treated as an adjudication fixture for this exact
archive, not as reusable indices for another book or regenerated entity list.

The original full-oracle results, threshold sweep and optional character
identity experiment remain available. Candidate auditing is selective by
default; it does not write an all-book candidate-logit dump unless the
existing `--character-identity-experiments` mode requests it.

## 6. Interpretation cautions

The reference CSV is maintained project data, not independently adjudicated
gold. Both oracle variants are reference-informed upper-bound diagnostics.
The selective oracle is not evidence that the baseline speaker model already
knows an unmapped character. It preserves ambiguous pointers unless a manual
case adjudication or positive wrong-identity mapping justifies correction.
Candidate-window replay is a controlled
re-scoring experiment over fixed ModernBERT representations, not retraining and
not a different encoder context window.
