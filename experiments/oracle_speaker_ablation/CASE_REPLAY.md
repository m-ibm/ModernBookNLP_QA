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
preserves a pointer when the baseline COREF cluster maps uniquely to the
reference speaker through either (a) a unique member name/role alias or (b) a
reference-informed speaker-history mode meeting the configured minimum
observation count and purity. A conflicting, unmapped or differently mapped
cluster is replaced by the safe canonical oracle anchor, when one exists.
Quotes without a safe anchor retain their baseline pointer.

This is intentionally a *reference-informed diagnostic*. It measures what the
oracle could gain by not rewriting already-correct character assignments; the
reference-history fallback is not an inference-time feature and must not be
described as an autonomous model improvement.

Files:

- `Book.selective_oracle.entities`, `.quotes`, `.book`
- `selective_oracle_speaker_alignment.csv`
- `oracle_speaker_summary.json` and `oracle_speaker_report.md` contain the
  separate selective metrics, override counts and preservation counts.

The thresholds can be varied with
`--selective-oracle-min-cluster-purity` (default `0.70`) and
`--selective-oracle-min-cluster-observations` (default `2`).

## 2. Orphan cluster reconciliation and UNKNOWN identities

`orphan_cluster_reconciliation.json` audits every baseline PERSON coreference
cluster that contains no `PROP_PER` mention.

The resolution order is:

1. Link through a unique member-name or uniquely identifying professional-role
   alias to a cluster that contains a `PROP_PER` anchor.
2. Link through repeated, high-purity reference-linked speaker history.
   This is oracle-only evidence and is deliberately stricter than a single
   speaker-pointer observation.
3. Apply an explicit, manually reviewed orphan-to-named-cluster link when
   supplied with `--manual-orphan-cluster-links`, for example
   `--manual-orphan-cluster-links "574:229"` for the reviewed Vilyem chain in
   the current baseline archive.
4. Only when no named target can be identified, assign a distinct `UNKNOWN_n`
   label to that orphan cluster. `UNKNOWN_1`, `UNKNOWN_2`, etc. are individual
   identities, never one shared catch-all. Conflicted clusters are
   `AMBIGUOUS_n`; weakly supported possible name links are
   `UNRESOLVED_n`; a name known from a nominal mention without a proper-name
   cluster is `named:<reference identity>`.

This is a sidecar mapping for identity reconciliation. It does not mutate the
numeric COREF IDs in the baseline BookNLP files. A manual mapping is recorded
with its source and target IDs so it is reviewable. The `574:229` example is
specific to the uploaded baseline run; check the cluster IDs before reusing it
after any model or preprocessing change.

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
  alignment and source tokens/entities.

Output files:

- `case_candidate_audit.jsonl`: human-readable, full candidate audit per
  quote/context, including all context tokens.
- `Book.case_replay.pt`: machine-readable replay bundle with tensors and model
  state.
- `case_replay_metadata.json`: capture counts and replay limitations.

The binary replay bundle contains PyTorch tensors and should be loaded only
from a trusted experiment run.

## 4. Future-candidate window replay

Run the oracle experiment first. Then, from the repository root:

~~~bash
PYTHONPATH=ModernBookNLP python experiments/oracle_speaker_ablation/replay_case_speakers.py \
  --bundle "/path/to/output/Book.case_replay.pt" \
  --output "/path/to/output/case_future_window_replay.json" \
  --future-windows "0,1,2,5,10,20,50,100,200,500,unbounded"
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
Thus it can identify the smallest tested future horizon that admits the
correct candidate or makes that candidate rank first, but it cannot prove how
the encoder would behave if the actual transformer context boundaries changed.
`minimum_future_distance_to_target_candidate` in the output gives the exact
mention-distance breakpoint at which a target-mapped candidate first enters;
the requested horizon grid determines which model selections are evaluated.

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

The original full-oracle results, threshold sweep and optional character
identity experiment remain available. Candidate auditing is selective by
default; it does not write an all-book candidate-logit dump unless the
existing `--character-identity-experiments` mode requests it.

## 6. Interpretation cautions

The reference CSV is maintained project data, not independently adjudicated
gold. Both oracle variants are reference-informed upper-bound diagnostics.
The selective oracle is not evidence that the baseline speaker model already
knows an unmapped character; an unresolvable cluster is replaced only because
the reference supplies a safe anchor. Candidate-window replay is a controlled
re-scoring experiment over fixed ModernBERT representations, not retraining and
not a different encoder context window.
